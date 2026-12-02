"""Tests for lane-level navigation on SUMO road networks."""

from pathlib import Path

import pytest

from environment.network_navigation import NetworkNavigationPlanner
from environment.sumo_network import SUMORoadNetwork


ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / "data" / "scenarios" / "sumo"
MANIFEST = __import__("json").loads(
    (SCENARIO_DIR / "manifest.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module", params=MANIFEST, ids=lambda item: item["name"])
def network_and_planner(request):
    network = SUMORoadNetwork.from_file(ROOT / request.param["file"])
    return network, NetworkNavigationPlanner(network)


def test_route_produces_ordered_lane_waypoints(network_and_planner):
    network, planner = network_and_planner
    gates = network.boundary_nodes()

    route = planner.route(gates[0], gates[-1])

    assert route is not None
    assert route.edge_ids
    assert len(route.points) >= 2
    assert route.distance > 0
    assert all(
        isinstance(point, tuple) and len(point) == 2
        for point in route.points
    )


def test_route_transitions_are_explicit_connections(network_and_planner):
    network, planner = network_and_planner
    gates = network.boundary_nodes()

    route = planner.route(gates[0], gates[-1])

    assert route is not None
    assert len(route.connections) == max(0, len(route.edge_ids) - 1)

    for first, second, connection in zip(
        route.edge_ids,
        route.edge_ids[1:],
        route.connections,
    ):
        assert connection.from_edge == first
        assert connection.to_edge == second
        assert network.edge_graph.has_edge(first, second)


def test_internal_connector_geometry_is_retained(network_and_planner):
    network, _ = network_and_planner

    connectors = [
        connection
        for connection in network.connections
        if connection.via
    ]

    assert connectors
    assert any(connection.via_shape for connection in connectors)


def test_route_geometry_has_no_duplicate_consecutive_points(network_and_planner):
    _, planner = network_and_planner
    network = planner.network
    gates = network.boundary_nodes()

    route = planner.route(gates[0], gates[-1])

    assert route is not None
    assert all(
        first != second
        for first, second in zip(route.points, route.points[1:])
    )


def test_same_node_route_is_empty(network_and_planner):
    network, planner = network_and_planner
    node = next(iter(network.nodes))

    route = planner.route(node, node)

    assert route is not None
    assert route.edge_ids == ()
    assert route.points == ()
    assert route.distance == 0.0


def test_split_internal_connector_chain_reaches_outgoing_lane():
    from math import dist

    network = SUMORoadNetwork.from_file(
        ROOT / "data" / "scenarios" / "sumo" / "organic_44.net.xml"
    )

    connection = next(
        item for item in network.connections
        if item.from_edge == "-683"
        and item.to_edge == "-395"
        and item.via == ":394_1_0"
    )

    target_lane = next(
        lane for lane in network.roads["-395"].lanes
        if lane.index == connection.to_lane
    )

    assert len(connection.via_shape) >= 5
    assert dist(connection.via_shape[-1], target_lane.shape[0]) < 0.01
