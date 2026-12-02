from pathlib import Path

import pytest
from shapely.geometry import LineString, Point

from environment.city_scenario import load_city_scenario
from environment.network_junction_conflicts import (
    NetworkJunctionConflictMapper,
)
from environment.network_movement import NetworkMovementIndex
from environment.network_navigation import NetworkNavigationPlanner


@pytest.fixture(scope="module")
def scenarios():
    root = Path("data/scenarios/generated")
    if not root.exists():
        root = Path("data/scenarios")

    return [
        load_city_scenario(path)
        for path in sorted(root.glob("*.json"))
        if path.name != "manifest.json"
    ]


def test_every_scenario_route_connection_resolves_to_exact_movement(scenarios):
    routes_checked = 0
    movements_checked = 0

    for scenario in scenarios:
        mapper = NetworkJunctionConflictMapper(scenario.network)
        index = NetworkMovementIndex(scenario.network, mapper)
        navigation = NetworkNavigationPlanner(scenario.network)

        for gate in scenario.gates:
            for lot in scenario.parking_lots:
                for origin, destination in (
                    (gate.node_id, lot.access_node),
                    (lot.access_node, gate.node_id),
                ):
                    route = navigation.route(origin, destination)
                    assert route is not None

                    resolved = index.movements_for_route(route)

                    assert len(resolved) == len(route.connections)

                    if route.connections:
                        route_geometry = LineString(route.points)

                        for item in resolved:
                            assert item.movement.connection == item.connection
                            assert item.movement.junction_id == item.junction_id
                            assert item.movement_id == item.movement.movement_id

                            # Every mapped movement waypoint must lie on the
                            # actual lane-level route geometry.
                            for waypoint in item.movement.path:
                                assert (
                                    route_geometry.distance(Point(waypoint))
                                    < 1e-5
                                ), (
                                    scenario.scenario_id,
                                    origin,
                                    destination,
                                    item.movement_id,
                                    waypoint,
                                )

                    routes_checked += 1
                    movements_checked += len(resolved)

    assert routes_checked == 546
    assert movements_checked > 0


def test_route_without_junction_connections_resolves_to_empty(scenarios):
    scenario = scenarios[0]
    mapper = NetworkJunctionConflictMapper(scenario.network)
    index = NetworkMovementIndex(scenario.network, mapper)
    navigation = NetworkNavigationPlanner(scenario.network)

    node_id = next(iter(scenario.network.nodes))
    route = navigation.route(node_id, node_id)

    assert route is not None
    assert index.movements_for_route(route) == ()


def test_mapper_from_another_network_is_rejected(scenarios):
    first = scenarios[0]
    second = scenarios[1]

    mapper = NetworkJunctionConflictMapper(first.network)

    with pytest.raises(ValueError, match="share a network"):
        NetworkMovementIndex(second.network, mapper)


def test_movement_intervals_are_ordered_and_inside_route(scenarios):
    from environment.network_movement import movement_intervals_for_route

    checked_routes = 0
    checked_intervals = 0

    for scenario in scenarios:
        mapper = NetworkJunctionConflictMapper(scenario.network)
        index = NetworkMovementIndex(scenario.network, mapper)
        navigation = NetworkNavigationPlanner(scenario.network)

        for gate in scenario.gates:
            for lot in scenario.parking_lots:
                for origin, destination in (
                    (gate.node_id, lot.access_node),
                    (lot.access_node, gate.node_id),
                ):
                    route = navigation.route(origin, destination)
                    assert route is not None

                    intervals = movement_intervals_for_route(route, index)

                    previous_exit = -1.0
                    for interval in intervals:
                        assert interval.entry_distance >= previous_exit - 1e-5
                        assert interval.exit_distance > interval.entry_distance
                        assert interval.exit_distance <= route.distance + 1e-5
                        previous_exit = interval.exit_distance

                    assert len(intervals) == len(route.connections)
                    checked_routes += 1
                    checked_intervals += len(intervals)

    assert checked_routes == 546
    assert checked_intervals > 0


def test_same_node_route_has_no_movement_intervals(scenarios):
    from environment.network_movement import movement_intervals_for_route

    scenario = scenarios[0]
    mapper = NetworkJunctionConflictMapper(scenario.network)
    index = NetworkMovementIndex(scenario.network, mapper)
    navigation = NetworkNavigationPlanner(scenario.network)

    node_id = next(iter(scenario.network.nodes))
    route = navigation.route(node_id, node_id)

    assert route is not None
    assert movement_intervals_for_route(route, index) == ()
