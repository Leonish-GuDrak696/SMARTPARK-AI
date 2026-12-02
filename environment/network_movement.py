"""Resolve planned road routes to their exact SUMO junction movements."""

from __future__ import annotations

from dataclasses import dataclass

from environment.network_junction_conflicts import (
    NetworkJunctionConflictMapper,
    NetworkJunctionMovement,
)
from environment.network_navigation import NetworkRoute
from environment.sumo_network import SUMOConnection, SUMORoadNetwork


@dataclass(frozen=True)
class NetworkRouteMovement:
    """A junction movement at a specific position in a planned route."""

    connection_index: int
    junction_id: str
    movement_id: str
    connection: SUMOConnection
    movement: NetworkJunctionMovement


class NetworkMovementIndex:
    """Match route connections to the mapper's exact legal movements."""

    def __init__(
        self,
        network: SUMORoadNetwork,
        mapper: NetworkJunctionConflictMapper,
    ):
        if mapper.network is not network:
            raise ValueError("Mapper and movement index must share a network")

        self.network = network
        self.mapper = mapper
        self._lookup: dict[
            tuple[str, str, str, int, int],
            NetworkJunctionMovement,
        ] = {}

        for movement in mapper.all_movements():
            key = (
                movement.junction_id,
                movement.incoming_edge,
                movement.outgoing_edge,
                movement.incoming_lane,
                movement.outgoing_lane,
            )

            if key in self._lookup:
                raise ValueError(f"Duplicate junction movement: {key}")

            self._lookup[key] = movement

    def movement_for_connection(
        self,
        connection: SUMOConnection,
    ) -> NetworkJunctionMovement:
        incoming = self.network.roads.get(connection.from_edge)
        outgoing = self.network.roads.get(connection.to_edge)

        if incoming is None or outgoing is None:
            raise ValueError(
                "Route connection references an unknown road: "
                f"{connection.from_edge} -> {connection.to_edge}"
            )

        if incoming.to_node != outgoing.from_node:
            raise ValueError(
                "Route connection does not join at one junction: "
                f"{connection.from_edge} -> {connection.to_edge}"
            )

        key = (
            incoming.to_node,
            connection.from_edge,
            connection.to_edge,
            connection.from_lane,
            connection.to_lane,
        )

        movement = self._lookup.get(key)
        if movement is None:
            raise ValueError(
                "No mapped junction movement for route connection: "
                f"{connection.from_edge}[{connection.from_lane}] -> "
                f"{connection.to_edge}[{connection.to_lane}] "
                f"at {incoming.to_node}"
            )

        if movement.connection != connection:
            raise ValueError(
                f"Mapped movement connection mismatch: {movement.movement_id}"
            )

        return movement

    def movements_for_route(
        self,
        route: NetworkRoute,
    ) -> tuple[NetworkRouteMovement, ...]:
        expected = max(0, len(route.edge_ids) - 1)

        if len(route.connections) != expected:
            raise ValueError(
                f"Route has {len(route.edge_ids)} edges but "
                f"{len(route.connections)} connections; expected {expected}"
            )

        resolved = []

        for index, connection in enumerate(route.connections):
            first_edge = route.edge_ids[index]
            second_edge = route.edge_ids[index + 1]

            if (
                connection.from_edge != first_edge
                or connection.to_edge != second_edge
            ):
                raise ValueError(
                    f"Route connection {index} does not match its edge sequence"
                )

            movement = self.movement_for_connection(connection)

            resolved.append(
                NetworkRouteMovement(
                    connection_index=index,
                    junction_id=movement.junction_id,
                    movement_id=movement.movement_id,
                    connection=connection,
                    movement=movement,
                )
            )

        return tuple(resolved)


@dataclass(frozen=True)
class NetworkMovementInterval:
    """Longitudinal route distances occupied by one junction movement."""

    connection_index: int
    junction_id: str
    movement_id: str
    entry_distance: float
    exit_distance: float


def movement_intervals_for_route(
    route: NetworkRoute,
    index: NetworkMovementIndex,
) -> tuple[NetworkMovementInterval, ...]:
    """Project mapped movement paths onto a route's cumulative distance."""

    from math import hypot
    from shapely.geometry import LineString, Point

    if len(route.points) < 2:
        if route.connections:
            raise ValueError("A route with connections needs route geometry")
        return ()

    geometry = LineString(route.points)
    resolved = index.movements_for_route(route)
    intervals = []
    previous_exit = -1.0

    for item in resolved:
        projected = [
            geometry.project(Point(point))
            for point in item.movement.path
        ]

        entry = min(projected)
        exit_distance = max(projected)

        if exit_distance - entry <= 1e-6:
            raise ValueError(
                f"Degenerate movement interval: {item.movement_id}"
            )

        if entry + 1e-5 < previous_exit:
            raise ValueError(
                "Junction movement intervals are out of route order: "
                f"{item.movement_id}"
            )

        # Every movement waypoint must lie on the route geometry.
        for point in item.movement.path:
            if geometry.distance(Point(point)) > 1e-5:
                raise ValueError(
                    f"Movement path leaves route geometry: "
                    f"{item.movement_id}"
                )

        intervals.append(
            NetworkMovementInterval(
                connection_index=item.connection_index,
                junction_id=item.junction_id,
                movement_id=item.movement_id,
                entry_distance=float(entry),
                exit_distance=float(exit_distance),
            )
        )
        previous_exit = exit_distance

    return tuple(intervals)
