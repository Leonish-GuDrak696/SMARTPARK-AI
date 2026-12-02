"""Direction-controlled reservations for shared parking driveways."""

from __future__ import annotations


class NetworkDrivewayController:
    """Allow one travel direction at a time on each shared driveway.

    Multiple vehicles may hold a driveway in the same direction. Once an
    opposing request arrives, the current direction drains and no additional
    vehicles are admitted until its active vehicles have cleared.
    """

    def __init__(self):
        self._requests: dict[str, tuple[str, str, int]] = {}
        self._active: dict[str, dict] = {}
        self._vehicle_resources: dict[str, str] = {}

    def submit_request(
        self,
        vehicle_id: str,
        resource_id: str,
        direction: str,
        tick: int,
    ) -> None:
        if not vehicle_id or not resource_id:
            raise ValueError("Vehicle and driveway IDs must be non-empty")
        if direction not in {"inbound", "outbound"}:
            raise ValueError("Driveway direction must be inbound or outbound")
        if vehicle_id in self._vehicle_resources:
            return

        request = (resource_id, direction, int(tick))
        existing = self._requests.get(vehicle_id)
        if existing is not None:
            if existing[:2] != request[:2]:
                raise RuntimeError("Vehicle changed driveway request while waiting")
            # Preserve the original queue timestamp. Repeated per-tick
            # requests must not reset priority or become a new request.
            return
        self._requests[vehicle_id] = request

    def schedule(self, tick: int) -> tuple[str, ...]:
        del tick
        granted: list[str] = []
        resources = {
            request[0] for request in self._requests.values()
        }

        for resource_id in sorted(resources):
            waiting = [
                (vehicle_id, request)
                for vehicle_id, request in self._requests.items()
                if request[0] == resource_id
            ]
            state = self._active.get(resource_id)

            if state is not None:
                direction = state["direction"]
                opposing_waiters = any(
                    request[1] != direction for _, request in waiting
                )
                if opposing_waiters:
                    # Drain this direction; do not extend its convoy.
                    continue
            else:
                if not waiting:
                    continue
                first_vehicle, first_request = min(
                    waiting,
                    key=lambda item: (item[1][2], item[0]),
                )
                direction = first_request[1]
                state = {
                    "direction": direction,
                    "vehicles": set(),
                }
                self._active[resource_id] = state

            eligible = [
                vehicle_id
                for vehicle_id, request in waiting
                if request[1] == direction
            ]
            for vehicle_id in eligible:
                self._requests.pop(vehicle_id, None)
                state["vehicles"].add(vehicle_id)
                self._vehicle_resources[vehicle_id] = resource_id
                granted.append(vehicle_id)

        return tuple(granted)

    def is_reserved(self, vehicle_id: str) -> bool:
        return vehicle_id in self._vehicle_resources

    def direction_for(self, vehicle_id: str) -> str | None:
        resource_id = self._vehicle_resources.get(vehicle_id)
        if resource_id is None:
            return None
        state = self._active.get(resource_id)
        return state["direction"] if state else None

    def release(self, vehicle_id: str) -> bool:
        resource_id = self._vehicle_resources.pop(vehicle_id, None)
        if resource_id is None:
            return False

        state = self._active[resource_id]
        state["vehicles"].discard(vehicle_id)
        if not state["vehicles"]:
            del self._active[resource_id]
        return True

    def cancel_request(self, vehicle_id: str) -> bool:
        return self._requests.pop(vehicle_id, None) is not None

    def validate(self) -> None:
        seen = set()
        for resource_id, state in self._active.items():
            if state["direction"] not in {"inbound", "outbound"}:
                raise AssertionError("Invalid active driveway direction")
            if not state["vehicles"]:
                raise AssertionError("Empty driveway reservation state")
            for vehicle_id in state["vehicles"]:
                if vehicle_id in seen:
                    raise AssertionError("Vehicle holds multiple driveways")
                seen.add(vehicle_id)
                if self._vehicle_resources.get(vehicle_id) != resource_id:
                    raise AssertionError("Driveway reservation index mismatch")

        if seen != set(self._vehicle_resources):
            raise AssertionError("Driveway reservation reverse index mismatch")
