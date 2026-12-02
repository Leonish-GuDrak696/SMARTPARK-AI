"""Deterministic rule-based traffic reservations.

This module is deliberately independent of vehicle movement. It decides
which requested movements may reserve shared conflict zones. The simulation
must still validate every physical movement using its collision engine.
"""

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple


DIRECTION_PRIORITY = {
    "N": 0,
    "E": 1,
    "S": 2,
    "W": 3,
}


@dataclass(frozen=True)
class TrafficRequest:
    vehicle_id: str
    intersection: Tuple[int, int]
    approach: str
    arrival_tick: int
    conflict_zones: FrozenSet[str]
    movement: str = "unknown"

    def __post_init__(self):
        if not self.vehicle_id:
            raise ValueError("vehicle_id cannot be empty")
        if self.approach not in DIRECTION_PRIORITY:
            raise ValueError("approach must be N, E, S, or W")
        if self.arrival_tick < 0:
            raise ValueError("arrival_tick cannot be negative")
        if not self.conflict_zones:
            raise ValueError("At least one conflict zone is required")


@dataclass(frozen=True)
class TrafficReservation:
    vehicle_id: str
    intersection: Tuple[int, int]
    approach: str
    movement: str
    conflict_zones: FrozenSet[str]
    granted_tick: int
    expires_tick: int

    def is_overdue(self, current_tick: int) -> bool:
        """Report expiry without implying that an occupied zone is released."""
        if current_tick < 0:
            raise ValueError("current_tick cannot be negative")
        return current_tick >= self.expires_tick


class RuleBasedTrafficController:
    """First-arrival, conflict-zone traffic reservation scheduler."""

    def __init__(
        self,
        reservation_ticks: int = 8,
        directional_idle_ticks: int = 10,
        directional_max_ticks: int = 100,
    ):
        if reservation_ticks < 1:
            raise ValueError("reservation_ticks must be at least 1")
        if directional_idle_ticks < 1 or directional_max_ticks < 1:
            raise ValueError("Directional phase durations must be at least 1")

        self.reservation_ticks = reservation_ticks
        self.directional_idle_ticks = directional_idle_ticks
        self.directional_max_ticks = directional_max_ticks
        self._requests: Dict[str, TrafficRequest] = {}
        self._reservations: Dict[str, TrafficReservation] = {}
        self._phases = {}

    @staticmethod
    def _priority(request: TrafficRequest):
        return (
            request.arrival_tick,
            DIRECTION_PRIORITY[request.approach],
            request.vehicle_id,
        )

    @staticmethod
    def _conflicts(
        first: TrafficRequest,
        second: TrafficReservation,
    ) -> bool:
        return (
            first.intersection == second.intersection
            and bool(first.conflict_zones & second.conflict_zones)
        )

    def submit_request(self, request: TrafficRequest) -> None:
        """Register a movement request without resetting its arrival time."""

        if request.vehicle_id in self._reservations:
            return

        existing = self._requests.get(request.vehicle_id)

        if existing is not None:
            if (
                existing.intersection != request.intersection
                or existing.approach != request.approach
            ):
                raise ValueError(
                    "A pending vehicle request cannot change its approach"
                )

            # Preserve the original arrival tick to prevent priority gaming.
            request = TrafficRequest(
                vehicle_id=request.vehicle_id,
                intersection=request.intersection,
                approach=request.approach,
                arrival_tick=existing.arrival_tick,
                conflict_zones=request.conflict_zones,
                movement=request.movement,
            )

        self._requests[request.vehicle_id] = request

    def cancel_request(self, vehicle_id: str) -> bool:
        """Cancel a waiting request. Does not release an active reservation."""
        return self._requests.pop(vehicle_id, None) is not None

    def _directions_at(self, intersection):
        directions = {
            request.approach for request in self._requests.values()
            if request.intersection == intersection
        }
        directions.update(
            reservation.approach for reservation in self._reservations.values()
            if reservation.intersection == intersection
        )

        # Keep the active direction in contention until its phase is
        # legitimately handed over. Its last vehicle may have cleared,
        # but the opposing queue must still respect the phase timer.
        phase = self._phases.get(intersection)
        if phase is not None:
            directions.add(phase["approach"])

        return directions

    def _approach_priority(self, intersection, approach):
        candidates = [
            self._priority(request)
            for request in self._requests.values()
            if request.intersection == intersection and request.approach == approach
        ]
        candidates.extend(
            (item.granted_tick, DIRECTION_PRIORITY[item.approach], item.vehicle_id)
            for item in self._reservations.values()
            if item.intersection == intersection and item.approach == approach
        )
        return min(candidates)

    def _select_phase(self, intersection, current_tick, directions):
        winner = min(
            directions,
            key=lambda direction: self._approach_priority(intersection, direction),
        )
        self._phases[intersection] = {
            "approach": winner,
            "started_tick": current_tick,
            "last_passage_tick": current_tick,
        }

    def _has_phase_reservations(self, intersection, approach):
        return any(
            item.intersection == intersection and item.approach == approach
            for item in self._reservations.values()
        )

    def _phase_allows(self, request, current_tick):
        intersection = request.intersection
        directions = self._directions_at(intersection)
        phase = self._phases.get(intersection)

        if len(directions) <= 1:
            self._phases.pop(intersection, None)
            return True

        if phase is None:
            self._select_phase(intersection, current_tick, directions)
            phase = self._phases[intersection]

        active = phase["approach"]
        idle_expired = (
            current_tick - phase["last_passage_tick"]
            >= self.directional_idle_ticks
        )
        maximum_expired = (
            current_tick - phase["started_tick"]
            >= self.directional_max_ticks
        )

        if idle_expired or maximum_expired:
            if not self._has_phase_reservations(intersection, active):
                remaining = directions - {active}
                if remaining:
                    self._select_phase(intersection, current_tick, remaining)
                    phase = self._phases[intersection]
                    active = phase["approach"]
                else:
                    self._phases.pop(intersection, None)
                    return True

        return request.approach == active

    def record_passage(self, intersection, approach, current_tick):
        """Record physical clearance into the outgoing road."""
        if current_tick < 0:
            raise ValueError("current_tick cannot be negative")
        phase = self._phases.get(intersection)
        if phase is not None and phase["approach"] == approach:
            phase["last_passage_tick"] = current_tick

    def schedule(self, current_tick: int) -> List[TrafficReservation]:
        """Schedule one directional phase per contested intersection."""
        if current_tick < 0:
            raise ValueError("current_tick cannot be negative")

        granted = []
        pending = sorted(self._requests.values(), key=self._priority)

        for request in pending:
            if request.vehicle_id in self._reservations:
                self._requests.pop(request.vehicle_id, None)
                continue

            if not self._phase_allows(request, current_tick):
                continue

            blocked = any(
                self._conflicts(request, reservation)
                for reservation in self._reservations.values()
            )
            if blocked:
                continue

            reservation = TrafficReservation(
                vehicle_id=request.vehicle_id,
                intersection=request.intersection,
                approach=request.approach,
                movement=request.movement,
                conflict_zones=request.conflict_zones,
                granted_tick=current_tick,
                expires_tick=current_tick + self.reservation_ticks,
            )
            self._reservations[request.vehicle_id] = reservation
            self._requests.pop(request.vehicle_id, None)
            granted.append(reservation)

        return granted

    def release(self, vehicle_id: str) -> bool:
        """Release a reservation only after the caller confirms clearance."""
        return self._reservations.pop(vehicle_id, None) is not None

    def extend(self, vehicle_id: str, current_tick: int) -> bool:
        """Extend a reservation for a vehicle still occupying its conflict zone."""

        reservation = self._reservations.get(vehicle_id)
        if reservation is None:
            return False

        if current_tick < 0:
            raise ValueError("current_tick cannot be negative")

        self._reservations[vehicle_id] = TrafficReservation(
            vehicle_id=reservation.vehicle_id,
            intersection=reservation.intersection,
            approach=reservation.approach,
            movement=reservation.movement,
            conflict_zones=reservation.conflict_zones,
            granted_tick=reservation.granted_tick,
            expires_tick=current_tick + self.reservation_ticks,
        )
        return True

    def reservation_for(
        self,
        vehicle_id: str,
    ) -> Optional[TrafficReservation]:
        return self._reservations.get(vehicle_id)

    def waiting_requests(self) -> Tuple[TrafficRequest, ...]:
        return tuple(sorted(self._requests.values(), key=self._priority))

    def active_reservations(self) -> Tuple[TrafficReservation, ...]:
        return tuple(self._reservations.values())

    def is_waiting(self, vehicle_id: str) -> bool:
        return vehicle_id in self._requests

    def is_reserved(self, vehicle_id: str) -> bool:
        return vehicle_id in self._reservations

    def reset(self) -> None:
        self._requests.clear()
        self._reservations.clear()
        self._phases.clear()
