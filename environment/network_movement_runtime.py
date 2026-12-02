"""Physical vehicle movement over SUMO-native lane routes.

This runtime is deliberately separate from the legacy grid environment. Junction
reservations are released only after the vehicle's rear clears the mapped path.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import atan2, cos, hypot, sin

from shapely.geometry import LineString, Polygon

from environment.network_movement import (
    NetworkMovementIndex,
    NetworkMovementInterval,
    movement_intervals_for_route,
)
from environment.network_navigation import NetworkRoute
from environment.network_traffic_controller import NetworkTrafficController
from environment.network_driveway_controller import NetworkDrivewayController
from environment.terrain import TerrainMap


class NetworkVehicleStatus(str, Enum):
    MOVING = "moving"
    WAITING_FOR_JUNCTION = "waiting_for_junction"
    WAITING_FOR_DRIVEWAY = "waiting_for_driveway"
    BLOCKED_BY_VEHICLE = "blocked_by_vehicle"
    BLOCKED_BY_TERRAIN = "blocked_by_terrain"
    RECOVERING = "recovering"
    RECOVERY_YIELD = "recovery_yield"
    FINISHED = "finished"


@dataclass
class NetworkVehicle:
    vehicle_id: str
    route: NetworkRoute
    intervals: tuple[NetworkMovementInterval, ...]
    length: float = 4.5
    width: float = 1.9
    max_speed: float = 10.0
    progress: float = 0.0
    speed: float = 0.0
    status: NetworkVehicleStatus = NetworkVehicleStatus.MOVING
    next_interval_index: int = 0
    position: tuple[float, float] = (0.0, 0.0)
    heading: float = 0.0
    travelled_distance: float = 0.0
    blocked_reason: str | None = None
    blocked_ticks: int = 0
    recovering: bool = False
    recovery_remaining: float = 0.0
    recovery_min_progress: float = 0.0
    recovery_attempted: bool = False
    recovery_yield_remaining: int = 0

    @property
    def finished(self) -> bool:
        return self.status == NetworkVehicleStatus.FINISHED


@dataclass(frozen=True)
class NetworkMovementStep:
    tick: int
    moved: tuple[str, ...]
    waiting: tuple[str, ...]
    blocked: tuple[str, ...]
    finished: tuple[str, ...]


class NetworkMovementRuntime:
    """Advance physical vehicles along lane geometry with junction control.

    Positions are measured in the route's map coordinate system. The runtime
    uses deterministic vehicle-id ordering and conservative substeps for
    terrain and inter-vehicle collision checks.
    """

    def __init__(
        self,
        movement_index: NetworkMovementIndex,
        traffic_controller: NetworkTrafficController | None = None,
        terrain: TerrainMap | None = None,
        *,
        request_distance: float = 20.0,
        safety_gap: float = 1.0,
        substep_distance: float = 1.0,
        collision_clearance: float = 0.05,
        driveway_controller: NetworkDrivewayController | None = None,
        driveway_request_distance: float = 10.0,
        recovery_after_ticks: int = 20,
        recovery_distance: float = 8.0,
        recovery_yield_ticks: int = 5,
    ):
        if request_distance <= 0 or safety_gap < 0 or substep_distance <= 0:
            raise ValueError("Movement distances must be positive (gap may be zero)")
        if driveway_request_distance <= 0:
            raise ValueError("driveway_request_distance must be positive")
        if collision_clearance < 0:
            raise ValueError("collision_clearance cannot be negative")
        if (
            recovery_after_ticks < 1
            or recovery_distance <= 0
            or recovery_yield_ticks < 1
        ):
            raise ValueError("Recovery threshold, distance, and yield duration must be positive")

        self.recovery_after_ticks = int(recovery_after_ticks)
        self.recovery_distance = float(recovery_distance)
        self.recovery_yield_ticks = int(recovery_yield_ticks)

        self.movement_index = movement_index
        self.network = movement_index.network
        self.controller = traffic_controller or NetworkTrafficController()
        self.driveway_controller = (
            driveway_controller or NetworkDrivewayController()
        )
        self.terrain = terrain
        self.request_distance = float(request_distance)
        self.driveway_request_distance = float(driveway_request_distance)
        self.safety_gap = float(safety_gap)
        self.substep_distance = float(substep_distance)
        self.collision_clearance = float(collision_clearance)
        self.vehicles: dict[str, NetworkVehicle] = {}
        self.tick = 0
        self._line_cache: dict[str, LineString] = {}
        self._movement_lookup = {
            movement.movement_id: movement
            for movement in movement_index.mapper.all_movements()
        }
    def can_add_vehicle(
        self,
        vehicle_id: str,
        route: NetworkRoute,
        *,
        length: float = 4.5,
        width: float = 1.9,
        initial_progress: float = 0.0,
    ) -> bool:
        """Check whether a vehicle can be spawned without overlapping traffic."""
        if not vehicle_id or vehicle_id in self.vehicles:
            return False
        if min(length, width) <= 0:
            raise ValueError("Vehicle dimensions must be positive")
        if not 0.0 <= initial_progress <= route.distance:
            return False
        if route.distance <= 1e-8:
            return True
        if len(route.points) < 2:
            return False

        from math import atan2

        line = LineString(route.points)
        point = line.interpolate(initial_progress)
        probe_distance = min(route.distance, initial_progress + 0.1)

        if probe_distance <= initial_progress + 1e-9:
            probe = line.interpolate(max(0.0, initial_progress - 0.1))
            heading = atan2(point.y - probe.y, point.x - probe.x)
        else:
            probe = line.interpolate(probe_distance)
            heading = atan2(probe.y - point.y, probe.x - point.x)

        position = (point.x, point.y)
        candidate = self._footprint(position, heading, length, width)

        for other in self.vehicles.values():
            if other.finished:
                continue
            occupied = self._footprint(
                other.position, other.heading, other.length, other.width
            )
            if candidate.distance(occupied) < self.collision_clearance:
                return False

        return True

    def add_vehicle(
        self,
        vehicle_id: str,
        route: NetworkRoute,
        *,
        length: float = 4.5,
        width: float = 1.9,
        max_speed: float = 10.0,
        initial_progress: float = 0.0,
    ) -> NetworkVehicle:
        if not vehicle_id or vehicle_id in self.vehicles:
            raise ValueError(f"Vehicle id must be unique and non-empty: {vehicle_id!r}")
        if min(length, width, max_speed) <= 0:
            raise ValueError("Vehicle dimensions and max_speed must be positive")
        if not 0.0 <= initial_progress <= route.distance:
            raise ValueError("initial_progress must be within the route")
        if len(route.points) < 2 and route.distance > 1e-8:
            raise ValueError("A non-zero route requires at least two points")
        if not self.can_add_vehicle(
            vehicle_id,
            route,
            length=length,
            width=width,
            initial_progress=initial_progress,
        ):
            raise ValueError(
                f"Initial vehicle footprint overlaps an active vehicle: {vehicle_id}"
            )

        # A vehicle ID may be reused for a later journey (for example,
        # inbound followed by outbound). Never reuse geometry from its
        # previous route.
        self._line_cache.pop(vehicle_id, None)

        intervals = movement_intervals_for_route(route, self.movement_index)
        vehicle = NetworkVehicle(
            vehicle_id=vehicle_id,
            route=route,
            intervals=intervals,
            length=float(length),
            width=float(width),
            max_speed=float(max_speed),
            progress=float(initial_progress),
        )
        if route.distance <= 1e-8:
            vehicle.status = NetworkVehicleStatus.FINISHED
        else:
            vehicle.position, vehicle.heading = self._pose(vehicle, vehicle.progress)
            if self.terrain and not self._terrain_clear(vehicle, vehicle.position, vehicle.position):
                raise ValueError(f"Initial vehicle footprint intersects restricted terrain: {vehicle_id}")
        self.vehicles[vehicle_id] = vehicle
        return vehicle

    def remove_vehicle(self, vehicle_id: str) -> bool:
        vehicle = self.vehicles.get(vehicle_id)
        if vehicle is None:
            return False
        if self.controller.is_reserved(vehicle_id):
            raise RuntimeError("Cannot remove a vehicle while it holds a junction reservation")
        if self.driveway_controller.is_reserved(vehicle_id):
            raise RuntimeError("Cannot remove a vehicle while it holds a driveway reservation")
        self.controller.cancel_request(vehicle_id)
        self.driveway_controller.cancel_request(vehicle_id)
        del self.vehicles[vehicle_id]
        self._line_cache.pop(vehicle_id, None)
        return True

    def _line(self, vehicle: NetworkVehicle) -> LineString:
        line = self._line_cache.get(vehicle.vehicle_id)
        if line is None:
            line = LineString(vehicle.route.points)
            self._line_cache[vehicle.vehicle_id] = line
        return line

    def _pose(self, vehicle: NetworkVehicle, distance: float) -> tuple[tuple[float, float], float]:
        line = self._line(vehicle)
        point = line.interpolate(max(0.0, min(float(distance), vehicle.route.distance)))
        epsilon = min(0.5, max(0.05, vehicle.route.distance * 1e-4))
        before = line.interpolate(max(0.0, distance - epsilon))
        after = line.interpolate(min(vehicle.route.distance, distance + epsilon))
        dx, dy = after.x - before.x, after.y - before.y
        heading = atan2(dy, dx) if hypot(dx, dy) > 1e-9 else vehicle.heading
        return (float(point.x), float(point.y)), heading

    @staticmethod
    def _footprint(position: tuple[float, float], heading: float, length: float, width: float) -> Polygon:
        cx, cy = position
        forward = (cos(heading), sin(heading))
        lateral = (-sin(heading), cos(heading))
        half_l, half_w = length / 2.0, width / 2.0
        corners = []
        for along, across in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            corners.append((
                cx + along * half_l * forward[0] + across * half_w * lateral[0],
                cy + along * half_l * forward[1] + across * half_w * lateral[1],
            ))
        return Polygon(corners)

    def _terrain_clear(
        self,
        vehicle: NetworkVehicle,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> bool:
        if self.terrain is None:
            return True
        # Half-diagonal clearance conservatively covers the whole rectangular body.
        clearance = hypot(vehicle.length / 2.0, vehicle.width / 2.0)
        return self.terrain.segment_is_clear(start, end, clearance=clearance)

    def _request_upcoming_movement(self, vehicle: NetworkVehicle) -> None:
        if vehicle.finished or self.controller.is_reserved(vehicle.vehicle_id) or self.controller.is_waiting(vehicle.vehicle_id):
            return
        if vehicle.next_interval_index >= len(vehicle.intervals):
            return
        interval = vehicle.intervals[vehicle.next_interval_index]
        front_progress = vehicle.progress + vehicle.length / 2.0
        if front_progress < interval.entry_distance - self.request_distance:
            return
        movement = self._movement_lookup.get(interval.movement_id)
        if movement is None:
            raise RuntimeError(f"Movement disappeared from index: {interval.movement_id}")
        self.controller.submit_request(vehicle.vehicle_id, movement, self.tick)

    def _active_interval(self, vehicle: NetworkVehicle) -> NetworkMovementInterval | None:
        if vehicle.next_interval_index >= len(vehicle.intervals):
            return None
        return vehicle.intervals[vehicle.next_interval_index]

    def _request_upcoming_driveway(self, vehicle: NetworkVehicle) -> None:
        route = vehicle.route
        resource_id = route.driveway_resource_id
        direction = route.driveway_direction
        entry = route.driveway_entry_distance
        exit_distance = route.driveway_exit_distance
        rear_progress = vehicle.progress - vehicle.length / 2.0

        if (
            resource_id is None
            or direction is None
            or entry is None
            or self.driveway_controller.is_reserved(vehicle.vehicle_id)
            or (
                exit_distance is not None
                and rear_progress > exit_distance + 1e-8
            )
        ):
            return

        front_progress = vehicle.progress + vehicle.length / 2.0
        if front_progress < entry - self.driveway_request_distance:
            return

        self.driveway_controller.submit_request(
            vehicle.vehicle_id,
            resource_id,
            direction,
            self.tick,
        )

    def _release_cleared_driveway(self, vehicle: NetworkVehicle) -> None:
        exit_distance = vehicle.route.driveway_exit_distance
        if exit_distance is None:
            return
        rear_progress = vehicle.progress - vehicle.length / 2.0
        if rear_progress > exit_distance + 1e-8:
            self.driveway_controller.release(vehicle.vehicle_id)

    def _driveway_denies(
        self,
        vehicle: NetworkVehicle,
        proposed: float,
    ) -> bool:
        route = vehicle.route
        entry = route.driveway_entry_distance
        exit_distance = route.driveway_exit_distance
        rear_progress = vehicle.progress - vehicle.length / 2.0

        if (
            route.driveway_resource_id is None
            or entry is None
            or self.driveway_controller.is_reserved(vehicle.vehicle_id)
            or (
                exit_distance is not None
                and rear_progress > exit_distance + 1e-8
            )
        ):
            return False

        # Keep an opposing vehicle well clear of the entrance. The extra
        # vehicle-length allowance prevents it obstructing the exit vehicle.
        stop_at = max(
            0.0,
            entry
            - vehicle.length / 2.0
            - self.safety_gap
            - vehicle.length,
        )
        return proposed > stop_at + 1e-9

    def _allowed_progress(self, vehicle: NetworkVehicle, proposed: float) -> tuple[float, bool]:
        allowed = proposed

        interval = self._active_interval(vehicle)
        if interval is not None and not self.controller.is_reserved(vehicle.vehicle_id):
            stop_at = max(
                0.0,
                interval.entry_distance
                - vehicle.length / 2.0
                - self.safety_gap,
            )
            allowed = min(allowed, stop_at)

        route = vehicle.route
        entry = route.driveway_entry_distance
        exit_distance = route.driveway_exit_distance
        rear_progress = vehicle.progress - vehicle.length / 2.0
        driveway_cleared = (
            exit_distance is not None
            and rear_progress > exit_distance + 1e-8
        )

        if (
            route.driveway_resource_id is not None
            and entry is not None
            and not driveway_cleared
            and not self.driveway_controller.is_reserved(vehicle.vehicle_id)
        ):
            stop_at = max(
                0.0,
                entry
                - vehicle.length / 2.0
                - self.safety_gap
                - vehicle.length,
            )
            allowed = min(allowed, stop_at)

        denied = allowed <= vehicle.progress + 1e-9 and proposed > vehicle.progress + 1e-9
        return allowed, denied

    def _other_vehicle_collision(
        self,
        vehicle: NetworkVehicle,
        position: tuple[float, float],
        heading: float,
    ) -> bool:
        candidate = self._footprint(position, heading, vehicle.length, vehicle.width)
        for other in self.vehicles.values():
            if other.vehicle_id == vehicle.vehicle_id or other.finished:
                continue
            other_shape = self._footprint(other.position, other.heading, other.length, other.width)
            if candidate.distance(other_shape) < self.collision_clearance:
                return True

        return False

    def _begin_recovery(self, vehicle: NetworkVehicle) -> bool:
        """Start one bounded reverse manoeuvre inside a reserved lot corridor."""
        route = vehicle.route
        entry = route.driveway_entry_distance
        exit_distance = route.driveway_exit_distance

        if (
            vehicle.recovery_attempted
            or vehicle.blocked_ticks < self.recovery_after_ticks
            or vehicle.status != NetworkVehicleStatus.BLOCKED_BY_VEHICLE
            or route.driveway_resource_id is None
            or route.driveway_direction not in {"inbound", "outbound"}
            or entry is None
            or exit_distance is None
            or not self.driveway_controller.is_reserved(vehicle.vehicle_id)
            or self.controller.is_reserved(vehicle.vehicle_id)
        ):
            return False

        # Never back beyond the access corridor onto a public road.
        if route.driveway_direction == "inbound":
            minimum = max(
                0.0,
                entry - vehicle.length / 2.0 - self.safety_gap,
            )
        else:
            # An outbound route starts inside the lot's reserved corridor.
            minimum = max(0.0, entry + vehicle.length / 2.0)

        maximum = exit_distance + vehicle.length / 2.0
        if vehicle.progress <= minimum + 0.05 or vehicle.progress > maximum + 1e-6:
            return False

        distance = min(self.recovery_distance, vehicle.progress - minimum)
        if distance <= 0.05:
            return False

        vehicle.recovery_min_progress = minimum
        vehicle.recovery_remaining = distance
        vehicle.recovering = True
        vehicle.recovery_attempted = True
        return True

    def _advance_recovery(self, vehicle: NetworkVehicle, dt: float) -> bool:
        """Advance a reverse manoeuvre with the normal footprint safety checks."""
        if not vehicle.recovering:
            return False

        amount = min(
            vehicle.max_speed * dt,
            vehicle.recovery_remaining,
            vehicle.progress - vehicle.recovery_min_progress,
        )
        candidate_progress = max(
            vehicle.recovery_min_progress,
            vehicle.progress - amount,
        )
        distance = vehicle.progress - candidate_progress

        if distance <= 1e-8:
            vehicle.recovering = False
            vehicle.speed = 0.0
            return True

        candidate_position, route_heading = self._pose(
            vehicle, candidate_progress
        )
        reverse_heading = route_heading + 3.141592653589793

        safe = (
            self._terrain_clear(
                vehicle, vehicle.position, candidate_position
            )
            and not self._other_vehicle_collision(
                vehicle, candidate_position, reverse_heading
            )
        )

        if not safe:
            vehicle.recovering = False
            vehicle.speed = 0.0
            vehicle.status = NetworkVehicleStatus.BLOCKED_BY_VEHICLE
            vehicle.blocked_reason = "reverse recovery path is obstructed"
            return True

        vehicle.progress = candidate_progress
        vehicle.position = candidate_position
        vehicle.heading = reverse_heading
        vehicle.travelled_distance += distance
        vehicle.recovery_remaining = max(
            0.0, vehicle.recovery_remaining - distance
        )
        vehicle.speed = -distance / dt
        vehicle.status = NetworkVehicleStatus.RECOVERING
        vehicle.blocked_reason = "reversing within reserved lot access corridor"

        # An inbound vehicle releases the corridor only after its front has
        # physically retreated clear of the entrance.
        entry = vehicle.route.driveway_entry_distance
        if (
            vehicle.route.driveway_direction == "inbound"
            and entry is not None
            and vehicle.progress + vehicle.length / 2.0
            <= entry - self.safety_gap + 1e-8
        ):
            self.driveway_controller.release(vehicle.vehicle_id)

        if (
            vehicle.recovery_remaining <= 1e-8
            or vehicle.progress <= vehicle.recovery_min_progress + 1e-8
        ):
            vehicle.recovering = False
            vehicle.speed = 0.0
            vehicle.status = NetworkVehicleStatus.RECOVERY_YIELD
            vehicle.recovery_yield_remaining = self.recovery_yield_ticks
            vehicle.blocked_reason = "yielding after reverse recovery; waiting for obstruction to clear"
            vehicle.blocked_ticks = 0

        return True

    def _release_cleared_reservations(self, vehicle: NetworkVehicle) -> None:
        while vehicle.next_interval_index < len(vehicle.intervals):
            interval = vehicle.intervals[vehicle.next_interval_index]
            rear_progress = vehicle.progress - vehicle.length / 2.0
            if rear_progress <= interval.exit_distance + 1e-8:
                break
            if self.controller.is_reserved(vehicle.vehicle_id):
                reservation = self.controller.reservation_for(vehicle.vehicle_id)
                if reservation and reservation.movement_id != interval.movement_id:
                    raise RuntimeError("Vehicle reservation does not match its active route movement")
                self.controller.release(vehicle.vehicle_id)
            vehicle.next_interval_index += 1

    def step(self, dt: float = 1.0) -> NetworkMovementStep:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.tick += 1
        moved: list[str] = []
        waiting: list[str] = []
        blocked: list[str] = []
        finished: list[str] = []

        active = [v for v in self.vehicles.values() if not v.finished]
        for vehicle in active:
            self._release_cleared_reservations(vehicle)
            self._release_cleared_driveway(vehicle)
            self._request_upcoming_movement(vehicle)
            self._request_upcoming_driveway(vehicle)
        self.controller.schedule(self.tick)
        self.driveway_controller.schedule(self.tick)

        # Rotate priority each tick: deterministic, but no vehicle permanently
        # receives first movement opportunity just because of its identifier.
        ordered = sorted(active, key=lambda item: item.vehicle_id)
        if ordered:
            offset = (self.tick - 1) % len(ordered)
            ordered = ordered[offset:] + ordered[:offset]

        for vehicle in ordered:
            self._release_cleared_reservations(vehicle)
            self._release_cleared_driveway(vehicle)
            if vehicle.progress >= vehicle.route.distance - 1e-8:
                vehicle.status = NetworkVehicleStatus.FINISHED
                vehicle.speed = 0.0
                finished.append(vehicle.vehicle_id)
                continue

            if vehicle.status == NetworkVehicleStatus.RECOVERY_YIELD:
                if vehicle.recovery_yield_remaining > 0:
                    vehicle.recovery_yield_remaining -= 1
                    vehicle.speed = 0.0
                    waiting.append(vehicle.vehicle_id)
                    continue

                # Resume only through the ordinary movement path, which
                # rechecks junction access, driveway access, terrain and
                # every other vehicle's physical footprint.
                vehicle.status = NetworkVehicleStatus.MOVING
                vehicle.blocked_reason = None
                vehicle.blocked_ticks = 0

            if self._advance_recovery(vehicle, dt):
                moved.append(vehicle.vehicle_id)
                continue

            desired = min(vehicle.route.distance, vehicle.progress + vehicle.max_speed * dt)
            allowed, denied = self._allowed_progress(vehicle, desired)
            if denied:
                vehicle.status = (
                    NetworkVehicleStatus.WAITING_FOR_DRIVEWAY
                    if self._driveway_denies(vehicle, desired)
                    else NetworkVehicleStatus.WAITING_FOR_JUNCTION
                )
                vehicle.speed = 0.0
                vehicle.blocked_reason = (
                    "driveway direction reservation not granted"
                    if vehicle.status == NetworkVehicleStatus.WAITING_FOR_DRIVEWAY
                    else "junction reservation not granted"
                )
                waiting.append(vehicle.vehicle_id)
                continue

            distance_to_move = max(0.0, allowed - vehicle.progress)
            substeps = max(1, int(distance_to_move / self.substep_distance) + 1)
            start_progress = vehicle.progress
            previous_position = vehicle.position
            previous_heading = vehicle.heading
            failed = None

            for step_index in range(1, substeps + 1):
                candidate_progress = start_progress + distance_to_move * step_index / substeps
                candidate_position, candidate_heading = self._pose(vehicle, candidate_progress)
                if not self._terrain_clear(vehicle, previous_position, candidate_position):
                    failed = NetworkVehicleStatus.BLOCKED_BY_TERRAIN
                    break
                if self._other_vehicle_collision(vehicle, candidate_position, candidate_heading):
                    failed = NetworkVehicleStatus.BLOCKED_BY_VEHICLE
                    break
                previous_position, previous_heading = candidate_position, candidate_heading

            if failed is not None:
                vehicle.status = failed
                vehicle.speed = 0.0
                vehicle.blocked_reason = failed.value
                if failed == NetworkVehicleStatus.BLOCKED_BY_VEHICLE:
                    vehicle.blocked_ticks += 1
                    self._begin_recovery(vehicle)
                else:
                    vehicle.blocked_ticks = 0
                blocked.append(vehicle.vehicle_id)
                continue

            vehicle.progress = allowed
            vehicle.position, vehicle.heading = self._pose(vehicle, vehicle.progress)
            vehicle.travelled_distance += distance_to_move
            vehicle.speed = distance_to_move / dt
            vehicle.status = NetworkVehicleStatus.MOVING
            vehicle.blocked_reason = None
            vehicle.blocked_ticks = 0
            self._release_cleared_reservations(vehicle)
            self._release_cleared_driveway(vehicle)
            moved.append(vehicle.vehicle_id)

            if vehicle.progress >= vehicle.route.distance - 1e-8:
                vehicle.status = NetworkVehicleStatus.FINISHED
                vehicle.speed = 0.0
                # A route must not finish while a physical junction reservation remains.
                if self.controller.is_reserved(vehicle.vehicle_id):
                    raise RuntimeError("Route ended before the vehicle cleared its junction reservation")
                finished.append(vehicle.vehicle_id)

        return NetworkMovementStep(
            tick=self.tick,
            moved=tuple(moved),
            waiting=tuple(waiting),
            blocked=tuple(blocked),
            finished=tuple(finished),
        )

    def run(self, max_ticks: int, dt: float = 1.0) -> tuple[NetworkMovementStep, ...]:
        if max_ticks < 0:
            raise ValueError("max_ticks cannot be negative")
        history = []
        for _ in range(max_ticks):
            if all(vehicle.finished for vehicle in self.vehicles.values()):
                break
            history.append(self.step(dt=dt))
        return tuple(history)

    def validate(self) -> None:
        self.driveway_controller.validate()
        for vehicle in self.vehicles.values():
            if not 0.0 <= vehicle.progress <= vehicle.route.distance + 1e-6:
                raise AssertionError(f"Vehicle progress outside route: {vehicle.vehicle_id}")
            if vehicle.next_interval_index > len(vehicle.intervals):
                raise AssertionError(f"Invalid movement index: {vehicle.vehicle_id}")
            reservation = self.controller.reservation_for(vehicle.vehicle_id)
            if reservation is not None:
                if vehicle.next_interval_index >= len(vehicle.intervals):
                    raise AssertionError("Reservation exists without a pending route movement")
                interval = vehicle.intervals[vehicle.next_interval_index]
                if reservation.movement_id != interval.movement_id:
                    raise AssertionError("Reservation does not match the next route movement")
