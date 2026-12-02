"""PPO action adapter for SUMO-native parking-lot allocation."""

from collections import Counter, defaultdict


class SUMOActionManager:
    """Maps feasible parking lots to a fixed PPO action space.

    Actions 0..N-1 select a parking lot. Action N means wait.
    """

    def __init__(self, scenario, max_ticks):
        self.lot_ids = tuple(sorted(item.lot_id for item in scenario.parking_lots))
        self.gates = tuple(sorted(scenario.gates, key=lambda item: item.gate_id))
        self.action_dim = len(self.lot_ids) + 1
        self.max_ticks = max(1, int(max_ticks))
        self.max_arrival_tick = max(
            1, max((item.arrival_tick for item in
                    scenario.get_demand_profile("normal").arrivals), default=1)
        )
        min_x, min_y, max_x, max_y = scenario.bounds
        self.min_x = min_x
        self.min_y = min_y
        self.width = max(1.0, max_x - min_x)
        self.height = max(1.0, max_y - min_y)
        self.max_route_distance = max(
            1.0, 2.0 * (self.width ** 2 + self.height ** 2) ** 0.5
        )
        self.observation_dim = 8 + 5 * len(self.lot_ids)
        self.state_dim = self.observation_dim
        self.records = []

    def _observation(self, env, arrival, candidates):
        candidate_by_lot = {item["lot_id"]: item for item in candidates}

        total = max(1, len(env.vehicles) + len(env.arrivals) - env._arrival_cursor)
        inbound = sum(v.status.value == "inbound" for v in env.vehicles.values())
        outbound = sum(v.status.value == "outbound" for v in env.vehicles.values())
        parked = sum(v.status.value == "parked" for v in env.vehicles.values())

        gate = next(
            (g for g in self.gates if g.node_id == arrival.gate_node), None
        )
        if gate is None:
            raise ValueError(
                f"Arrival {arrival.vehicle_id} references unknown gate node "
                f"{arrival.gate_node!r} in scenario metadata"
            )

        gate_x = (gate.position[0] - self.min_x) / self.width
        gate_y = (gate.position[1] - self.min_y) / self.height

        features = [
            min(1.0, arrival.arrival_tick / self.max_arrival_tick),
            max(0.0, min(1.0, gate_x)),
            max(0.0, min(1.0, gate_y)),
            min(1.0, len(env.queue) / total),
            min(1.0, inbound / total),
            min(1.0, outbound / total),
            min(1.0, parked / total),
            min(1.0, env.tick / self.max_ticks),
        ]

        mask = [False] * self.action_dim
        for index, lot_id in enumerate(self.lot_ids):
            lot = env.lots[lot_id]
            capacity = max(1, lot.capacity)
            candidate = candidate_by_lot.get(lot_id)

            features.extend([
                lot.available_slots / capacity,
                lot.reserved_slots / capacity,
                lot.occupied_slots / capacity,
                min(
                    1.0,
                    candidate["route_distance"] / self.max_route_distance
                ) if candidate else 1.0,
                1.0 if candidate else 0.0,
            ])
            mask[index] = candidate is not None

        # Waiting is always a legal action.
        mask[-1] = True
        return features, list(features), mask

    def choose_candidate(
        self, env, arrival, candidates, agent, deterministic=False
    ):
        observation, state, mask = self._observation(
            env, arrival, candidates
        )
        action, log_probability, value = agent.select_action(
            observation, state, mask, deterministic=deterministic
        )

        self.records.append({
            "vehicle_id": arrival.vehicle_id,
            "observation": observation,
            "global_state": state,
            "action_mask": mask,
            "action": action,
            "log_probability": log_probability,
            "value": value,
            "wait_action": action == len(self.lot_ids),
        })

        if action == len(self.lot_ids):
            return None
        return self.lot_ids[action]

    def episode_accounting(self, env):
        """Audit every vehicle while rewarding only real PPO decisions.

        Vehicles without policy decisions remain in the lifecycle ledger,
        but are never fabricated into PPO rollout samples.
        """
        decisions = defaultdict(list)
        for record in self.records:
            decisions[record["vehicle_id"]].append(record)

        ledger = {}
        component_totals = defaultdict(float)

        for vehicle_id, vehicle in env.vehicles.items():
            status = vehicle.status.value

            # A lifecycle is complete only after outbound movement finishes
            # and the vehicle is marked departed.
            if status == "departed":
                completion = 15.0
            elif status == "rejected":
                # Rejection is recorded separately. It is not automatically
                # attributed to the allocation policy.
                completion = 0.0
            elif status == "parked":
                completion = -4.0
            else:
                # Queued, inbound, and outbound vehicles are unfinished.
                completion = -6.0

            # Do not charge movement penalties to rejected vehicles:
            # their physical journey did not take place.
            if status == "rejected":
                safety = 0.0
                congestion = 0.0
                elapsed_cost = 0.0
                distance_cost = 0.0
            else:
                safety = -min(5.0, 0.01 * vehicle.blocked_ticks)
                congestion = -min(3.0, 0.002 * vehicle.waiting_ticks)

                elapsed = max(
                    0, env.tick - vehicle.arrival.arrival_tick
                )
                elapsed_cost = -min(2.0, elapsed * 0.001)
                distance_cost = -min(
                    1.0, vehicle.distance_travelled / 5000.0
                )

            components = {
                "completion": completion,
                "safety": safety,
                "congestion": congestion,
                "elapsed": elapsed_cost,
                "distance": distance_cost,
            }
            total = sum(components.values())

            for name, value in components.items():
                component_totals[name] += value

            decision_count = len(decisions[vehicle_id])
            ledger[vehicle_id] = {
                "status": status,
                "completed": status == "departed",
                "decision_count": decision_count,
                "has_policy_decision": decision_count > 0,
                "reward_components": components,
                "total_reward": total,
            }

        # Keep one reward per actual policy record, in exactly the same
        # order as self.records. Never add a synthetic action to the buffer.
        rewards = []
        for record in self.records:
            outcome = ledger[record["vehicle_id"]]["total_reward"]
            count = max(
                1, ledger[record["vehicle_id"]]["decision_count"]
            )
            reward = outcome / count

            if record["wait_action"]:
                reward -= 0.05

            rewards.append(reward)

        vehicle_count = len(ledger)
        completed = sum(
            item["completed"] for item in ledger.values()
        )
        rejected = sum(
            item["status"] == "rejected" for item in ledger.values()
        )
        incomplete = sum(
            item["status"] in {
                "queued", "inbound", "parked", "outbound"
            }
            for item in ledger.values()
        )
        without_decisions = sum(
            not item["has_policy_decision"] for item in ledger.values()
        )

        summary = {
            "vehicles": vehicle_count,
            "completed": completed,
            "incomplete": incomplete,
            "rejected": rejected,
            "without_decisions": without_decisions,
            "completion_rate": (
                completed / vehicle_count if vehicle_count else 0.0
            ),
            "total_lifecycle_reward": sum(
                item["total_reward"] for item in ledger.values()
            ),
            "mean_lifecycle_reward": (
                sum(item["total_reward"] for item in ledger.values())
                / vehicle_count if vehicle_count else 0.0
            ),
            "reward_component_totals": dict(component_totals),
        }

        return {
            "decision_rewards": rewards,
            "vehicles": ledger,
            "summary": summary,
        }

    def episode_rewards(self, env):
        """Compatibility wrapper returning rewards for PPO records only."""
        return self.episode_accounting(env)["decision_rewards"]
