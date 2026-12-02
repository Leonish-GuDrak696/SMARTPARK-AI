"""Coordinate dynamic arrivals, allocation, roaming and simulation completion."""

from typing import Dict, Optional

from environment.parking_env import ParkingEnvironment
from environment.vehicle import VehicleStatus


class DynamicSimulationRunner:
    """Run a complete simulation with vehicles arriving in random batches."""

    MIN_BATCH_SIZE = 1
    MAX_BATCH_SIZE = 3
    MIN_ARRIVAL_DELAY = 3
    MAX_ARRIVAL_DELAY = 6

    def __init__(
        self,
        env: ParkingEnvironment,
        action_manager=None,
        agent=None,
        deterministic: bool = False,
    ):
        if not env.dynamic_arrivals:
            raise ValueError(
                "DynamicSimulationRunner requires dynamic_arrivals=True."
            )

        if agent is not None and action_manager is None:
            raise ValueError(
                "An action_manager is required when an agent is supplied."
            )

        self.env = env
        self.action_manager = action_manager
        self.agent = agent
        self.deterministic = deterministic

        # Use the environment RNG so the complete simulation is reproducible.
        self.random = env.random

    def _allocate_new_vehicles(self, vehicle_ids) -> None:
        """Allocate only the vehicles that arrived in the latest batch."""

        if self.agent is not None:
            self.action_manager.collect_decisions(
                self.env,
                self.agent,
                deterministic=self.deterministic,
                vehicle_ids=vehicle_ids,
            )
        else:
            # Nearest-available-slot baseline.
            for vehicle_id in vehicle_ids:
                self.env.assign_parking_target(vehicle_id)

        # Vehicles that did not receive a reservation must roam.
        for vehicle_id in vehicle_ids:
            vehicle = self.env.get_vehicle(vehicle_id)

            if (
                vehicle.status in (
                    VehicleStatus.IDLE,
                    VehicleStatus.WAITING,
                )
                and vehicle.target_slot_id is None
            ):
                self.env._start_roaming(vehicle)

    def _start_unallocated_vehicles(self) -> None:
        """Recover any unresolved unallocated vehicle without reprocessing assignments."""

        for vehicle in self.env.vehicles:
            if (
                vehicle.status in (
                    VehicleStatus.IDLE,
                    VehicleStatus.WAITING,
                )
                and vehicle.target_slot_id is None
                and not vehicle.roaming
                and not vehicle.is_exited
            ):
                self.env._start_roaming(vehicle)

    def _is_complete(self) -> bool:
        """Completion requires every requested vehicle to have arrived and resolved."""

        if (
            self.env.arrived_vehicle_count
            < self.env.total_requested_vehicles
        ):
            return False

        return all(
            vehicle.status in (
                VehicleStatus.PARKED,
                VehicleStatus.EXITED,
            )
            for vehicle in self.env.vehicles
        )

    def _build_result(self, termination_reason: str) -> Dict:
        vehicles = self.env.vehicles

        parked = sum(vehicle.is_parked for vehicle in vehicles)
        exited = sum(vehicle.is_exited for vehicle in vehicles)
        waiting = sum(
            vehicle.status == VehicleStatus.WAITING
            for vehicle in vehicles
        )
        navigating = sum(
            vehicle.status == VehicleStatus.NAVIGATING
            for vehicle in vehicles
        )
        roaming = sum(vehicle.roaming for vehicle in vehicles)
        idle = sum(
            vehicle.status == VehicleStatus.IDLE
            for vehicle in vehicles
        )

        capacity = self.env.total_parking_capacity
        occupied = self.env.total_occupied_slots

        utilization = (
            occupied / capacity
            if capacity > 0
            else 0.0
        )

        return {
            "termination_reason": termination_reason,
            "steps_executed": self.env.simulation_step,
            "total_requested": self.env.total_requested_vehicles,
            "arrived": self.env.arrived_vehicle_count,
            "not_yet_arrived": (
                self.env.total_requested_vehicles
                - self.env.arrived_vehicle_count
            ),
            "parked": parked,
            "exited": exited,
            "unaccommodated": (
                self.env.arrived_vehicle_count - parked
            ),
            "still_navigating": navigating,
            "waiting": waiting,
            "idle": idle,
            "roaming": roaming,
            "parking_capacity": capacity,
            "occupied_slots": occupied,
            "available_slots": self.env.total_available_slots,
            "parking_full": self.env.total_available_slots == 0,
            "parking_utilization": utilization,
        }

    def run(self, max_steps: int = 10000) -> Dict:
        """Execute arrivals and movement until completion or the step limit."""

        if max_steps < 0:
            raise ValueError("max_steps cannot be negative.")

        pending_batch = 0
        next_arrival_step = self.env.simulation_step

        for _ in range(max_steps):
            # Start a new arrival batch when its scheduled time is reached.
            if (
                self.env.arrived_vehicle_count
                < self.env.total_requested_vehicles
                and self.env.simulation_step >= next_arrival_step
            ):
                if pending_batch == 0:
                    remaining = (
                        self.env.total_requested_vehicles
                        - self.env.arrived_vehicle_count
                    )
                    pending_batch = min(
                        remaining,
                        self.random.randint(
                            self.MIN_BATCH_SIZE,
                            self.MAX_BATCH_SIZE,
                        ),
                    )

                spawned_ids = self.env.spawn_vehicle_batch(
                    pending_batch
                )

                if spawned_ids:
                    self._allocate_new_vehicles(spawned_ids)
                    pending_batch -= len(spawned_ids)

                # If spawning was partial, retry the remainder next tick.
                # Do not schedule another batch until this one is complete.
                if pending_batch == 0:
                    next_arrival_step = (
                        self.env.simulation_step
                        + self.random.randint(
                            self.MIN_ARRIVAL_DELAY,
                            self.MAX_ARRIVAL_DELAY,
                        )
                    )

            self._start_unallocated_vehicles()

            if self._is_complete():
                return self._build_result("completed")

            self.env.step()

        reason = (
            "completed"
            if self._is_complete()
            else "max_steps_reached"
        )
        return self._build_result(reason)
