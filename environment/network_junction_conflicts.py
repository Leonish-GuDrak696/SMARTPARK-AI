"""Exact geometry-based junction conflict mapping for SUMO networks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot

from shapely.geometry import LineString

from environment.sumo_network import (
    Point,
    SUMOConnection,
    SUMORoadNetwork,
)


@dataclass(frozen=True)
class NetworkJunctionMovement:
    junction_id: str
    incoming_edge: str
    outgoing_edge: str
    incoming_lane: int
    outgoing_lane: int
    approach: str
    departure: str
    movement_id: str
    path: tuple[Point, ...]
    conflict_zones: frozenset[str]
    connection: SUMOConnection


class NetworkJunctionConflictMapper:
    """Build movement conflict resources from lanes and exact path geometry."""

    def __init__(
        self,
        network: SUMORoadNetwork,
        vehicle_radius: float = 1.0,
        cell_size: float = 0.75,
        junction_radius: float = 35.0,
        approach_length: float = 8.0,
    ):
        if min(
            vehicle_radius,
            cell_size,
            junction_radius,
            approach_length,
        ) <= 0:
            raise ValueError("Geometry dimensions must be positive")

        self.network = network
        self.vehicle_radius = float(vehicle_radius)
        self.cell_size = float(cell_size)
        self.junction_radius = float(junction_radius)
        self.approach_length = float(approach_length)

        self._movements: dict[str, list[NetworkJunctionMovement]] = {}
        self._build()

    @staticmethod
    def _distance(first: Point, second: Point) -> float:
        return hypot(
            second[0] - first[0],
            second[1] - first[1],
        )

    @staticmethod
    def _append(points: list[Point], additions) -> None:
        for point in additions:
            point = (float(point[0]), float(point[1]))
            if not points or hypot(
                point[0] - points[-1][0],
                point[1] - points[-1][1],
            ) > 1e-6:
                points.append(point)

    @classmethod
    def _tail(cls, points, distance: float) -> tuple[Point, ...]:
        """Return the final distance metres of a directed polyline."""
        points = tuple(points)
        if len(points) < 2:
            return points

        remaining = distance
        result = [points[-1]]

        for index in range(len(points) - 2, -1, -1):
            first = points[index]
            second = points[index + 1]
            segment = cls._distance(first, second)

            if segment <= 1e-9:
                continue

            if segment >= remaining:
                fraction = remaining / segment
                cut = (
                    second[0] + (first[0] - second[0]) * fraction,
                    second[1] + (first[1] - second[1]) * fraction,
                )
                result.append(cut)
                result.reverse()
                return tuple(result)

            result.append(first)
            remaining -= segment

        result.reverse()
        return tuple(result)

    @classmethod
    def _head(cls, points, distance: float) -> tuple[Point, ...]:
        """Return the first distance metres of a directed polyline."""
        points = tuple(points)
        if len(points) < 2:
            return points

        remaining = distance
        result = [points[0]]

        for index in range(len(points) - 1):
            first = points[index]
            second = points[index + 1]
            segment = cls._distance(first, second)

            if segment <= 1e-9:
                continue

            if segment >= remaining:
                fraction = remaining / segment
                cut = (
                    first[0] + (second[0] - first[0]) * fraction,
                    first[1] + (second[1] - first[1]) * fraction,
                )
                result.append(cut)
                return tuple(result)

            result.append(second)
            remaining -= segment

        return tuple(result)

    @staticmethod
    def _lane(road, lane_index: int):
        for lane in road.lanes:
            if lane.index == lane_index:
                return lane

        raise ValueError(
            f"Road {road.edge_id} has no lane with index {lane_index}"
        )

    @staticmethod
    def _direction(center: Point, other: Point) -> str:
        dx = other[0] - center[0]
        dy = other[1] - center[1]

        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return "N"

        if abs(dx) > abs(dy):
            return "E" if dx > 0 else "W"

        return "N" if dy > 0 else "S"

    @staticmethod
    def _lane_resources(
        junction_id: str,
        incoming_edge: str,
        incoming_lane: int,
        outgoing_edge: str,
        outgoing_lane: int,
    ) -> frozenset[str]:
        """Resources that prevent simultaneous use of the same lane."""
        return frozenset({
            f"{junction_id}:in:{incoming_edge}[{incoming_lane}]",
            f"{junction_id}:out:{outgoing_edge}[{outgoing_lane}]",
        })

    def _build(self) -> None:
        # First construct every legal movement and its lane resources.
        for connection in self.network.connections:
            incoming = self.network.roads.get(connection.from_edge)
            outgoing = self.network.roads.get(connection.to_edge)

            if incoming is None or outgoing is None:
                continue

            junction_id = incoming.to_node

            if outgoing.from_node != junction_id:
                continue

            junction = self.network.nodes.get(junction_id)
            if junction is None:
                continue

            incoming_lane = self._lane(incoming, connection.from_lane)
            outgoing_lane = self._lane(outgoing, connection.to_lane)

            if len(incoming_lane.shape) < 2 or len(outgoing_lane.shape) < 2:
                continue

            incoming_corridor = self._tail(
                incoming_lane.shape,
                self.approach_length,
            )
            outgoing_corridor = self._head(
                outgoing_lane.shape,
                self.approach_length,
            )

            path: list[Point] = []
            self._append(path, incoming_corridor)
            self._append(path, connection.via_shape)
            self._append(path, outgoing_corridor)

            if len(path) < 2:
                continue

            path_tuple = tuple(path)

            approach = self._direction(
                junction.position,
                incoming_lane.shape[0],
            )
            departure = self._direction(
                junction.position,
                outgoing_lane.shape[-1],
            )

            movement_id = (
                f"{incoming.edge_id}[{connection.from_lane}]"
                f"->{outgoing.edge_id}[{connection.to_lane}]"
            )

            movement = NetworkJunctionMovement(
                junction_id=junction_id,
                incoming_edge=incoming.edge_id,
                outgoing_edge=outgoing.edge_id,
                incoming_lane=connection.from_lane,
                outgoing_lane=connection.to_lane,
                approach=approach,
                departure=departure,
                movement_id=movement_id,
                path=path_tuple,
                conflict_zones=self._lane_resources(
                    junction_id,
                    incoming.edge_id,
                    connection.from_lane,
                    outgoing.edge_id,
                    connection.to_lane,
                ),
                connection=connection,
            )

            self._movements.setdefault(junction_id, []).append(movement)

        # Then add one shared resource for each exact geometric conflict.
        for junction_id, movements in self._movements.items():
            movements.sort(key=lambda movement: movement.movement_id)

            geometries = {
                movement.movement_id: LineString(movement.path).buffer(
                    self.vehicle_radius,
                    cap_style="flat",
                    join_style="round",
                )
                for movement in movements
            }

            resources = {
                movement.movement_id: set(movement.conflict_zones)
                for movement in movements
            }

            for index, first in enumerate(movements):
                first_geometry = geometries[first.movement_id]

                for second in movements[index + 1:]:
                    second_geometry = geometries[second.movement_id]

                    if not first_geometry.intersects(second_geometry):
                        continue

                    first_id, second_id = sorted((
                        first.movement_id,
                        second.movement_id,
                    ))

                    token = (
                        f"{junction_id}:geometry:"
                        f"{first_id}|{second_id}"
                    )

                    resources[first_id].add(token)
                    resources[second_id].add(token)

            self._movements[junction_id] = [
                replace(
                    movement,
                    conflict_zones=frozenset(
                        resources[movement.movement_id]
                    ),
                )
                for movement in movements
            ]

    def movements_at(
        self,
        junction_id: str,
    ) -> tuple[NetworkJunctionMovement, ...]:
        return tuple(self._movements.get(junction_id, ()))

    def all_movements(self) -> tuple[NetworkJunctionMovement, ...]:
        return tuple(
            movement
            for junction_id in sorted(self._movements)
            for movement in self._movements[junction_id]
        )

    @staticmethod
    def movements_conflict(
        first: NetworkJunctionMovement,
        second: NetworkJunctionMovement,
    ) -> bool:
        if first.junction_id != second.junction_id:
            return False

        return bool(first.conflict_zones & second.conflict_zones)

    @property
    def junction_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._movements))
