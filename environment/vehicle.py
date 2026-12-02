"""Autonomous vehicle state and low-level movement mechanics."""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple
from math import hypot


Position = Tuple[float, float]


class VehicleStatus(str, Enum):
    IDLE = "idle"
    NAVIGATING = "navigating"
    WAITING = "waiting"
    PARKED = "parked"
    EXITED = "exited"


@dataclass
class Vehicle:
    vehicle_id: str
    position: Position = (0.0, 0.0)
    current_intersection: Optional[Tuple[int, int]] = None

    target_area_id: Optional[str] = None
    target_slot_id: Optional[str] = None

    status: VehicleStatus = VehicleStatus.IDLE
    speed: float = 8.0
    radius: float = 3.0

    route: List[Position] = field(default_factory=list)
    waypoint_index: int = 0

    distance_travelled: float = 0.0
    blocked_steps: int = 0  # Consecutive blocked steps
    total_blocked_steps: int = 0  # Cumulative blocked steps

    # Dynamic-arrival lifecycle. These fields do not affect static runs.
    roaming: bool = False
    roaming_steps: int = 0
    exit_requested: bool = False
    exiting: bool = False

    @property
    def is_parked(self) -> bool:
        return self.status == VehicleStatus.PARKED

    @property
    def has_route(self) -> bool:
        return self.waypoint_index < len(self.route)

    @property
    def is_exited(self) -> bool:
        return self.status == VehicleStatus.EXITED

    def set_route(self, waypoints: List[Position]) -> None:
        self.route = list(waypoints)
        self.waypoint_index = 0
        self.status = (
            VehicleStatus.NAVIGATING
            if self.route
            else VehicleStatus.IDLE
        )
        self.blocked_steps = 0

    def clear_route(self) -> None:
        self.route.clear()
        self.waypoint_index = 0

    def next_position(self, movement_distance: Optional[float] = None) -> Position:
        """Calculate a proposed position without changing vehicle state."""

        if not self.has_route:
            return self.position

        distance_limit = (
            self.speed
            if movement_distance is None
            else movement_distance
        )

        if distance_limit < 0:
            raise ValueError("Movement distance cannot be negative.")

        target = self.route[self.waypoint_index]

        dx = target[0] - self.position[0]
        dy = target[1] - self.position[1]
        distance = hypot(dx, dy)

        if distance == 0:
            return self.position

        travel = min(distance_limit, distance)

        return (
            self.position[0] + (dx / distance) * travel,
            self.position[1] + (dy / distance) * travel,
        )

    def commit_position(self, new_position: Position) -> None:
        """Apply a movement that has passed collision checking."""

        old_position = self.position

        self.distance_travelled += hypot(
            new_position[0] - old_position[0],
            new_position[1] - old_position[1],
        )

        self.position = new_position
        self.blocked_steps = 0

        # Advance through every waypoint reached by this movement.
        while self.has_route:
            target = self.route[self.waypoint_index]
            remaining = hypot(
                target[0] - self.position[0],
                target[1] - self.position[1],
            )

            if remaining > 1e-6:
                break

            self.position = target
            self.waypoint_index += 1

    def mark_blocked(self) -> None:
        self.blocked_steps += 1
        self.total_blocked_steps += 1

    def finish_route(self) -> None:
        self.clear_route()