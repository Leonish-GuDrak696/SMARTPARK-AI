"""FIFO parking-access control with deterministic stone-paper-scissors ties."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ParkingAccessRequest:
    area_id: str
    vehicle_id: str
    arrival_tick: int


@dataclass(frozen=True)
class ParkingAccessReservation:
    area_id: str
    vehicle_id: str
    granted_tick: int


class ParkingAccessController:
    """Allow one vehicle at a time into each shared parking-access zone.

    Earlier arrival ticks always win. Vehicles arriving on the same tick
    play a deterministic, seeded stone-paper-scissors-style tie-break.
    Reservations are released explicitly after physical clearance.
    """

    MOVES = ("stone", "paper", "scissors")
    # Each move defeats the next move in this cycle.
    BEATS = {
        "stone": "scissors",
        "scissors": "paper",
        "paper": "stone",
    }

    def __init__(self, random_seed: int = 42):
        self.random_seed = int(random_seed)
        self._pending: Dict[str, Dict[str, ParkingAccessRequest]] = {}
        self._active: Dict[str, ParkingAccessReservation] = {}

    def request_access(
        self, area_id: str, vehicle_id: str, arrival_tick: int
    ) -> bool:
        """Register a vehicle once; repeated requests preserve first arrival."""
        if not area_id or not vehicle_id:
            raise ValueError("area_id and vehicle_id must be non-empty")
        if arrival_tick < 0:
            raise ValueError("arrival_tick cannot be negative")

        active = self._active.get(area_id)
        if active and active.vehicle_id == vehicle_id:
            return True

        queue = self._pending.setdefault(area_id, {})
        if vehicle_id in queue:
            return True

        # A vehicle already queued or active elsewhere cannot duplicate itself.
        if any(vehicle_id in requests for requests in self._pending.values()):
            return False
        if any(r.vehicle_id == vehicle_id for r in self._active.values()):
            return False

        queue[vehicle_id] = ParkingAccessRequest(
            area_id=area_id,
            vehicle_id=vehicle_id,
            arrival_tick=int(arrival_tick),
        )
        return True

    def _digest(self, area_id: str, arrival_tick: int, vehicle_id: str) -> bytes:
        payload = (
            f"{self.random_seed}|{area_id}|{arrival_tick}|{vehicle_id}"
        ).encode("utf-8")
        return sha256(payload).digest()

    def _choose_tie_winner(
        self, area_id: str, arrival_tick: int, tied: List[str]
    ) -> str:
        """Play one reproducible round; resolve a drawn round by seeded draw."""
        moves = {
            vehicle_id: self.MOVES[
                self._digest(area_id, arrival_tick, vehicle_id)[0] % 3
            ]
            for vehicle_id in tied
        }

        wins = {vehicle_id: 0 for vehicle_id in tied}
        for index, first in enumerate(tied):
            for second in tied[index + 1:]:
                first_move = moves[first]
                second_move = moves[second]
                if first_move == second_move:
                    continue
                if self.BEATS[first_move] == second_move:
                    wins[first] += 1
                else:
                    wins[second] += 1

        highest = max(wins.values())
        finalists = [
            vehicle_id for vehicle_id, score in wins.items()
            if score == highest
        ]

        # A draw is settled by a deterministic seeded draw, not by
        # repeatedly changing priority on subsequent simulation ticks.
        return min(
            finalists,
            key=lambda vehicle_id: self._digest(
                area_id, arrival_tick, vehicle_id
            )[1:],
        )

    def schedule(self, current_tick: int) -> List[ParkingAccessReservation]:
        """Grant one queued vehicle per currently free parking area."""
        if current_tick < 0:
            raise ValueError("current_tick cannot be negative")

        granted = []
        for area_id in sorted(self._pending):
            if area_id in self._active:
                continue

            queue = self._pending[area_id]
            if not queue:
                continue

            first_tick = min(
                request.arrival_tick for request in queue.values()
            )
            tied = sorted(
                request.vehicle_id
                for request in queue.values()
                if request.arrival_tick == first_tick
            )

            winner = (
                tied[0]
                if len(tied) == 1
                else self._choose_tie_winner(area_id, first_tick, tied)
            )

            del queue[winner]
            reservation = ParkingAccessReservation(
                area_id=area_id,
                vehicle_id=winner,
                granted_tick=current_tick,
            )
            self._active[area_id] = reservation
            granted.append(reservation)

        return granted

    def release(self, area_id: str, vehicle_id: str) -> bool:
        """Release only the matching active vehicle's reservation."""
        reservation = self._active.get(area_id)
        if reservation is None or reservation.vehicle_id != vehicle_id:
            return False

        del self._active[area_id]
        return True

    def cancel_request(self, area_id: str, vehicle_id: str) -> bool:
        """Cancel a pending request without disturbing an active reservation."""
        queue = self._pending.get(area_id)
        if not queue or vehicle_id not in queue:
            return False
        del queue[vehicle_id]
        if not queue:
            self._pending.pop(area_id, None)
        return True

    def is_waiting(self, area_id: str, vehicle_id: str) -> bool:
        """Return whether a vehicle is queued for this parking area."""
        return vehicle_id in self._pending.get(area_id, {})

    def reservation_for(
        self, area_id: str
    ) -> Optional[ParkingAccessReservation]:
        return self._active.get(area_id)

    def is_authorized(self, area_id: str, vehicle_id: str) -> bool:
        reservation = self._active.get(area_id)
        return reservation is not None and reservation.vehicle_id == vehicle_id

    def waiting_requests(self, area_id: Optional[str] = None):
        if area_id is not None:
            return tuple(sorted(
                self._pending.get(area_id, {}).values(),
                key=lambda request: (request.arrival_tick, request.vehicle_id),
            ))

        return tuple(
            request
            for key in sorted(self._pending)
            for request in sorted(
                self._pending[key].values(),
                key=lambda item: (item.arrival_tick, item.vehicle_id),
            )
        )

    def active_reservations(self):
        return tuple(self._active[key] for key in sorted(self._active))

    def reset(self) -> None:
        self._pending.clear()
        self._active.clear()
