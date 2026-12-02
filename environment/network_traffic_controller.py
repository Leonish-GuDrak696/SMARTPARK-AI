"""Conflict-zone traffic controller for SUMO-native junction movements."""

from __future__ import annotations

from dataclasses import dataclass

from environment.network_junction_conflicts import NetworkJunctionMovement


DIRECTION_PRIORITY = {"N": 0, "E": 1, "S": 2, "W": 3}


@dataclass(frozen=True)
class NetworkTrafficRequest:
    vehicle_id: str
    junction_id: str
    movement_id: str
    approach: str
    arrival_tick: int
    conflict_zones: frozenset[str]


@dataclass(frozen=True)
class NetworkTrafficReservation:
    vehicle_id: str
    junction_id: str
    movement_id: str
    approach: str
    conflict_zones: frozenset[str]
    granted_tick: int
    expires_tick: int

    def is_overdue(self, current_tick: int) -> bool:
        return current_tick >= self.expires_tick


class NetworkTrafficController:
    """Grant compatible movements; never silently expire physical reservations."""

    def __init__(self, reservation_ticks: int = 8):
        if reservation_ticks < 1:
            raise ValueError("reservation_ticks must be positive")

        self.reservation_ticks = reservation_ticks
        self._waiting: dict[str, NetworkTrafficRequest] = {}
        self._reservations: dict[str, NetworkTrafficReservation] = {}

    @staticmethod
    def _priority(request: NetworkTrafficRequest):
        return (
            request.arrival_tick,
            DIRECTION_PRIORITY.get(request.approach, 99),
            request.vehicle_id,
        )

    def submit_request(
        self,
        vehicle_id: str,
        movement: NetworkJunctionMovement,
        arrival_tick: int,
    ) -> None:
        if not vehicle_id:
            raise ValueError("vehicle_id cannot be empty")
        if arrival_tick < 0:
            raise ValueError("arrival_tick cannot be negative")
        if not movement.conflict_zones:
            raise ValueError("movement must have conflict zones")

        if vehicle_id in self._reservations:
            return

        existing = self._waiting.get(vehicle_id)
        if existing is not None:
            if (
                existing.junction_id != movement.junction_id
                or existing.movement_id != movement.movement_id
            ):
                raise ValueError(
                    f"Waiting vehicle {vehicle_id} cannot change movement"
                )
            return

        self._waiting[vehicle_id] = NetworkTrafficRequest(
            vehicle_id=vehicle_id,
            junction_id=movement.junction_id,
            movement_id=movement.movement_id,
            approach=movement.approach,
            arrival_tick=arrival_tick,
            conflict_zones=movement.conflict_zones,
        )

    def cancel_request(self, vehicle_id: str) -> bool:
        return self._waiting.pop(vehicle_id, None) is not None

    def schedule(self, current_tick: int) -> list[NetworkTrafficReservation]:
        if current_tick < 0:
            raise ValueError("current_tick cannot be negative")

        granted = []

        for request in sorted(
            self._waiting.values(),
            key=self._priority,
        ):
            blocked = any(
                reservation.junction_id == request.junction_id
                and bool(
                    reservation.conflict_zones & request.conflict_zones
                )
                for reservation in self._reservations.values()
            )

            if blocked:
                continue

            reservation = NetworkTrafficReservation(
                vehicle_id=request.vehicle_id,
                junction_id=request.junction_id,
                movement_id=request.movement_id,
                approach=request.approach,
                conflict_zones=request.conflict_zones,
                granted_tick=current_tick,
                expires_tick=current_tick + self.reservation_ticks,
            )

            self._reservations[request.vehicle_id] = reservation
            self._waiting.pop(request.vehicle_id, None)
            granted.append(reservation)

        return granted

    def release(self, vehicle_id: str) -> bool:
        """Release only after the vehicle has physically cleared the junction."""
        return self._reservations.pop(vehicle_id, None) is not None

    def extend(
        self,
        vehicle_id: str,
        current_tick: int,
    ) -> NetworkTrafficReservation:
        reservation = self._reservations.get(vehicle_id)
        if reservation is None:
            raise KeyError(f"No reservation for vehicle {vehicle_id}")

        updated = NetworkTrafficReservation(
            vehicle_id=reservation.vehicle_id,
            junction_id=reservation.junction_id,
            movement_id=reservation.movement_id,
            approach=reservation.approach,
            conflict_zones=reservation.conflict_zones,
            granted_tick=reservation.granted_tick,
            expires_tick=max(
                reservation.expires_tick,
                current_tick + self.reservation_ticks,
            ),
        )

        self._reservations[vehicle_id] = updated
        return updated

    def reservation_for(
        self,
        vehicle_id: str,
    ) -> NetworkTrafficReservation | None:
        return self._reservations.get(vehicle_id)

    def waiting_requests(self) -> tuple[NetworkTrafficRequest, ...]:
        return tuple(sorted(self._waiting.values(), key=self._priority))

    def active_reservations(self) -> tuple[NetworkTrafficReservation, ...]:
        return tuple(self._reservations.values())

    def is_waiting(self, vehicle_id: str) -> bool:
        return vehicle_id in self._waiting

    def is_reserved(self, vehicle_id: str) -> bool:
        return vehicle_id in self._reservations

    def reset(self) -> None:
        self._waiting.clear()
        self._reservations.clear()
