"""Translate shared-policy decisions into parking assignments."""

import math

from environment.vehicle import VehicleStatus


class ActionManager:
    """Shared actor observes every candidate parking area."""

    def __init__(self, area_count):
        self.area_count = area_count
        self.action_dim = area_count + 1  # Final action means wait.
        self.observation_dim = 3 + 4 * area_count
        self.state_dim = self.observation_dim + 3

    def _scale(self, env):
        width = max(
            1.0, (env.config.grid_columns - 1) * env.config.road_spacing
        )
        height = max(
            1.0, (env.config.grid_rows - 1) * env.config.road_spacing
        )
        return width, height

    def observation(self, env, vehicle, area=None):
        """Encode vehicle position/mileage and features for every area.

        The optional area argument is retained for compatibility; all areas
        are always represented in a consistent order.
        """
        width, height = self._scale(env)
        diagonal = max(1.0, math.hypot(width, height))

        features = [
            vehicle.position[0] / width,
            vehicle.position[1] / height,
            min(vehicle.distance_travelled / diagonal, 1.0),
        ]

        for candidate in env.parking_areas:
            dx = candidate.position[0] - vehicle.position[0]
            dy = candidate.position[1] - vehicle.position[1]
            capacity = max(1, candidate.capacity)

            features.extend([
                dx / width,
                dy / height,
                candidate.available_slots / capacity,
                candidate.occupied_slots / capacity,
            ])

        return features

    def global_state(self, env, vehicle):
        """Centralized critic state: all area features plus traffic totals."""
        state = self.observation(env, vehicle)

        # Use configured demand so dynamic arrivals do not change
        # the denominator as vehicles enter the simulation.
        total = max(1, env.config.autonomous_vehicle_count)
        parked = sum(v.is_parked for v in env.vehicles)
        waiting = sum(v.status == VehicleStatus.WAITING for v in env.vehicles)
        navigating = sum(
            v.status == VehicleStatus.NAVIGATING for v in env.vehicles
        )

        state.extend([
            parked / total,
            waiting / total,
            navigating / total,
        ])
        return state

    def action_mask(self, env):
        return [
            area.available_slots > 0
            for area in env.parking_areas
        ] + [True]

    def collect_decisions(
        self,
        env,
        agent,
        deterministic=False,
        vehicle_ids=None,
    ):
        """Choose allocation actions for all eligible vehicles or selected IDs."""
        records = []
        selected_ids = None if vehicle_ids is None else set(vehicle_ids)

        for vehicle in env.vehicles:
            if (
                selected_ids is not None
                and vehicle.vehicle_id not in selected_ids
            ):
                continue
            if vehicle.status not in (
                VehicleStatus.IDLE, VehicleStatus.WAITING
            ):
                continue

            if vehicle.target_slot_id is not None:
                continue

            mask = self.action_mask(env)
            state = self.global_state(env, vehicle)
            observation = self.observation(env, vehicle)

            action, log_prob, value = agent.select_action(
                observation, state, mask, deterministic
            )

            if action == self.area_count:
                vehicle.status = VehicleStatus.WAITING
            else:
                selected_area = env.parking_areas[action]
                success = env.assign_parking_target(
                    vehicle.vehicle_id, selected_area.area_id
                )
                if not success:
                    vehicle.status = VehicleStatus.WAITING

            records.append({
                "vehicle_id": vehicle.vehicle_id,
                "observation": observation,
                "global_state": state,
                "action_mask": list(mask),
                "action": action,
                "log_probability": log_prob,
                "value": value,
            })

        return records

    @staticmethod
    def calculate_reward(env, vehicle_id, max_steps_reached=False):
        vehicle = env.get_vehicle(vehicle_id)

        if vehicle.is_parked:
            reward = 10.0
        elif vehicle.status == VehicleStatus.WAITING:
            reward = -2.0
        else:
            reward = -4.0 if max_steps_reached else -3.0

        reward -= min(vehicle.distance_travelled / 1000.0, 2.0)
        reward -= min(vehicle.blocked_steps * 0.10, 3.0)

        # Terrain collisions are recorded once per vehicle/region by the
        # environment. Apply their severe penalty to the final PPO reward.
        terrain_penalties = getattr(
            env, "terrain_collision_penalties", {}
        )
        reward += terrain_penalties.get(vehicle_id, 0.0)

        return float(reward)
