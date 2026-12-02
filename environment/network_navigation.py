"""Lane-geometry navigation over imported SUMO road networks."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from environment.sumo_network import Point, SUMOConnection, SUMORoadNetwork


@dataclass(frozen=True)
class NetworkRoute:
    origin: str
    destination: str
    edge_ids: tuple[str, ...]
    points: tuple[Point, ...]
    connections: tuple[SUMOConnection, ...]
    distance: float
    driveway_resource_id: str | None = None
    driveway_direction: str | None = None
    driveway_entry_distance: float | None = None
    driveway_exit_distance: float | None = None
    driveway_width: float | None = None

    @property
    def waypoint_count(self) -> int:
        return len(self.points)


class NetworkNavigationPlanner:
    """Build continuous lane-level waypoints from legal SUMO road routes."""

    def __init__(self, network: SUMORoadNetwork):
        self.network = network
        self._connection_lookup: dict[tuple[str, str], list[SUMOConnection]] = {}

        for connection in network.connections:
            self._connection_lookup.setdefault(
                (connection.from_edge, connection.to_edge), []
            ).append(connection)

    @staticmethod
    def _append(points: list[Point], additions) -> None:
        for point in additions:
            point = (float(point[0]), float(point[1]))
            if not points or hypot(
                point[0] - points[-1][0],
                point[1] - points[-1][1],
            ) > 1e-6:
                points.append(point)

    @staticmethod
    def _lane(road, lane_index: int):
        for lane in road.lanes:
            if lane.index == lane_index:
                return lane
        raise ValueError(
            f"Road {road.edge_id} has no lane with index {lane_index}"
        )

    def _connection(self, first: str, second: str) -> SUMOConnection:
        candidates = self._connection_lookup.get((first, second), ())
        if not candidates:
            raise ValueError(
                f"No legal SUMO connection from road {first} to {second}"
            )

        # Prefer a connection with retained internal geometry. If multiple
        # lane connections exist, choose deterministically.
        return sorted(
            candidates,
            key=lambda item: (
                not bool(item.via_shape),
                item.from_lane,
                item.to_lane,
                item.via or "",
            ),
        )[0]

    def route(self, origin: str, destination: str) -> NetworkRoute | None:
        """Route between junction nodes; return None when no legal route exists."""

        edge_ids = self.network.route_edges(origin, destination)
        if origin == destination:
            return NetworkRoute(origin, destination, (), (), (), 0.0)
        if not edge_ids:
            return None

        connections = tuple(
            self._connection(first, second)
            for first, second in zip(edge_ids, edge_ids[1:])
        )

        points: list[Point] = []

        first_road = self.network.roads[edge_ids[0]]
        first_lane_index = connections[0].from_lane if connections else 0
        first_lane = self._lane(first_road, first_lane_index)

        if not first_lane.shape:
            raise ValueError(f"Road {first_road.edge_id} has no lane geometry")

        self._append(points, first_lane.shape)

        for index, connection in enumerate(connections):
            if connection.via_shape:
                self._append(points, connection.via_shape)

            next_road = self.network.roads[edge_ids[index + 1]]
            next_lane = self._lane(next_road, connection.to_lane)

            if not next_lane.shape:
                raise ValueError(f"Road {next_road.edge_id} has no lane geometry")

            self._append(points, next_lane.shape)

        distance = sum(
            hypot(second[0] - first[0], second[1] - first[1])
            for first, second in zip(points, points[1:])
        )

        return NetworkRoute(
            origin=origin,
            destination=destination,
            edge_ids=tuple(edge_ids),
            points=tuple(points),
            connections=connections,
            distance=distance,
        )

    def route_to_edge(self, origin: str, edge_id: str) -> NetworkRoute | None:
        """Route from a junction to the start of a specified road."""

        if edge_id not in self.network.roads:
            raise KeyError(f"Unknown road: {edge_id}")

        road = self.network.roads[edge_id]
        prefix = self.route(origin, road.from_node)

        if prefix is None:
            return None

        # The target road must be reachable by an actual legal connection
        # from the final road of the prefix.
        if not prefix.edge_ids:
            lane = self._lane(road, 0)
            points = tuple(lane.shape)
            distance = sum(
                hypot(b[0] - a[0], b[1] - a[1])
                for a, b in zip(points, points[1:])
            )
            return NetworkRoute(
                origin, road.to_node, (edge_id,), points, (), distance
            )

        connection = self._connection(prefix.edge_ids[-1], edge_id)
        lane = self._lane(road, connection.to_lane)

        points = list(prefix.points)
        self._append(points, connection.via_shape)
        self._append(points, lane.shape)

        distance = sum(
            hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(points, points[1:])
        )

        return NetworkRoute(
            origin=origin,
            destination=road.to_node,
            edge_ids=prefix.edge_ids + (edge_id,),
            points=tuple(points),
            connections=prefix.connections + (connection,),
            distance=distance,
        )
