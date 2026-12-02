from pathlib import Path

import pytest

from environment.city_scenario import load_city_scenario
from environment.network_junction_conflicts import NetworkJunctionConflictMapper
from environment.network_movement import NetworkMovementIndex
from environment.network_movement_runtime import (
    NetworkMovementRuntime,
    NetworkVehicleStatus,
)
from environment.network_navigation import NetworkNavigationPlanner
from environment.network_traffic_controller import NetworkTrafficController


@pytest.fixture(scope="module")
def scenario():
    root = Path("data/scenarios/generated")
    if not root.exists():
        root = Path("data/scenarios")
    path = sorted(p for p in root.glob("*.json") if p.name != "manifest.json")[0]
    return load_city_scenario(path)


@pytest.fixture(scope="module")
def components(scenario):
    mapper = NetworkJunctionConflictMapper(scenario.network)
    index = NetworkMovementIndex(scenario.network, mapper)
    return index, NetworkNavigationPlanner(scenario.network)


def test_vehicle_moves_along_route_and_finishes(scenario, components):
    index, navigation = components
    gate, lot = scenario.gates[0], scenario.parking_lots[0]
    route = navigation.route(gate.node_id, lot.access_node)
    runtime = NetworkMovementRuntime(index, request_distance=30.0)
    vehicle = runtime.add_vehicle("V1", route, max_speed=8.0)

    assert vehicle.position == route.points[0]
    history = runtime.run(500)

    assert vehicle.finished
    assert vehicle.progress == pytest.approx(route.distance)
    assert vehicle.travelled_distance == pytest.approx(route.distance)
    assert history
    runtime.validate()


def test_junction_reservation_is_held_until_rear_clears(scenario, components):
    index, navigation = components
    gate, lot = scenario.gates[0], scenario.parking_lots[0]
    route = navigation.route(gate.node_id, lot.access_node)
    assert route.connections

    controller = NetworkTrafficController(reservation_ticks=2)
    runtime = NetworkMovementRuntime(index, controller, request_distance=40.0)
    vehicle = runtime.add_vehicle("V1", route, length=8.0, max_speed=5.0)
    target = vehicle.intervals[0]

    for _ in range(100):
        runtime.step()
        if controller.is_reserved("V1"):
            break
    assert controller.is_reserved("V1")

    # Advance until the centre has passed the movement exit but the rear has not.
    while vehicle.progress <= target.exit_distance:
        runtime.step()
        assert controller.is_reserved("V1")
        assert vehicle.progress < target.exit_distance + vehicle.length / 2.0 + 1e-6

    # It is not released merely because its reservation timer elapsed.
    assert controller.reservation_for("V1").is_overdue(runtime.tick)
    assert controller.is_reserved("V1")

    while vehicle.progress - vehicle.length / 2.0 <= target.exit_distance:
        runtime.step()
    assert not controller.is_reserved("V1")
    assert vehicle.next_interval_index >= 1
    runtime.validate()


def test_ungranted_vehicle_stops_before_movement_entry(scenario, components):
    index, navigation = components
    gate, lot = scenario.gates[0], scenario.parking_lots[0]
    route = navigation.route(gate.node_id, lot.access_node)
    controller = NetworkTrafficController()
    runtime = NetworkMovementRuntime(index, controller, request_distance=40.0)
    vehicle = runtime.add_vehicle("V1", route, max_speed=8.0)

    # Occupy the exact conflict resources with a synthetic reservation.
    movement = vehicle.intervals[0]
    mapped = next(m for m in index.mapper.all_movements() if m.movement_id == movement.movement_id)
    controller.submit_request("BLOCKER", mapped, 0)
    controller.schedule(0)
    assert controller.is_reserved("BLOCKER")

    for _ in range(100):
        runtime.step()
        if vehicle.status == NetworkVehicleStatus.WAITING_FOR_JUNCTION:
            break
    assert vehicle.status == NetworkVehicleStatus.WAITING_FOR_JUNCTION
    assert vehicle.progress <= movement.entry_distance - vehicle.length / 2.0 + 1e-6
    assert not controller.is_reserved("V1")



def test_vehicle_collision_prevents_overlapping_footprints(scenario, components):
    index, navigation = components
    gate, lot = scenario.gates[0], scenario.parking_lots[0]
    route = navigation.route(gate.node_id, lot.access_node)
    runtime = NetworkMovementRuntime(index, request_distance=40.0)
    follower = runtime.add_vehicle("A_FOLLOWER", route, max_speed=20.0)
    leader = runtime.add_vehicle("B_LEADER", route, max_speed=1.0, initial_progress=15.0)

    for _ in range(3):
        runtime.step()

    follower_shape = runtime._footprint(
        follower.position, follower.heading, follower.length, follower.width
    )
    leader_shape = runtime._footprint(
        leader.position, leader.heading, leader.length, leader.width
    )
    assert follower_shape.distance(leader_shape) >= runtime.collision_clearance - 1e-8
    assert follower.status == NetworkVehicleStatus.BLOCKED_BY_VEHICLE



def test_vehicle_spawn_is_rejected_when_initial_footprint_is_occupied(
    scenario, components
):
    index, navigation = components
    gate, lot = scenario.gates[0], scenario.parking_lots[0]
    route = navigation.route(gate.node_id, lot.access_node)
    runtime = NetworkMovementRuntime(index)

    runtime.add_vehicle("SPAWN-LEADER", route, initial_progress=0.0)

    assert not runtime.can_add_vehicle("SPAWN-FOLLOWER", route)
    with pytest.raises(ValueError, match="Initial vehicle footprint overlaps"):
        runtime.add_vehicle("SPAWN-FOLLOWER", route)

    assert "SPAWN-FOLLOWER" not in runtime.vehicles
    runtime.validate()


def test_reused_vehicle_id_uses_new_route_geometry(scenario, components):
    index, navigation = components
    lot = scenario.parking_lots[0]

    first_route = navigation.route(
        scenario.gates[0].node_id,
        lot.access_node,
    )
    second_route = navigation.route(
        scenario.gates[1].node_id,
        lot.access_node,
    )

    assert first_route is not None
    assert second_route is not None
    assert first_route.points[0] != second_route.points[0]

    runtime = NetworkMovementRuntime(index)

    first_vehicle = runtime.add_vehicle("REUSED", first_route)
    assert first_vehicle.position == pytest.approx(first_route.points[0])

    assert runtime.remove_vehicle("REUSED")

    second_vehicle = runtime.add_vehicle("REUSED", second_route)

    assert second_vehicle.position == pytest.approx(second_route.points[0])
    assert second_vehicle.position != pytest.approx(first_route.points[0])

    expected_position, _ = runtime._pose(second_vehicle, 0.0)
    assert expected_position == pytest.approx(second_route.points[0])


def test_opposing_driveway_traffic_is_serialized(scenario, components):
    from environment.network_navigation import NetworkRoute

    index, _ = components
    inbound = NetworkRoute(
        "A", "B", (),
        ((0.0, 0.0), (20.0, 0.0), (80.0, 0.0), (100.0, 20.0)),
        (), 108.2842712475,
        driveway_resource_id="shared_lot_driveway",
        driveway_direction="inbound",
        driveway_entry_distance=20.0,
        driveway_exit_distance=80.0,
        driveway_width=7.0,
    )
    outbound = NetworkRoute(
        "B", "A", (),
        ((100.0, 0.0), (80.0, 0.0), (20.0, 0.0), (0.0, -20.0)),
        (), 108.2842712475,
        driveway_resource_id="shared_lot_driveway",
        driveway_direction="outbound",
        driveway_entry_distance=20.0,
        driveway_exit_distance=80.0,
        driveway_width=7.0,
    )

    runtime = NetworkMovementRuntime(
        index,
        driveway_request_distance=10.0,
    )
    first = runtime.add_vehicle("A_IN", inbound, max_speed=5.0)
    second = runtime.add_vehicle("B_OUT", outbound, max_speed=5.0)

    saw_driveway_wait = False
    for _ in range(100):
        runtime.step()
        if second.status == NetworkVehicleStatus.WAITING_FOR_DRIVEWAY:
            saw_driveway_wait = True
        if first.finished and second.finished:
            break

    assert saw_driveway_wait
    assert first.finished
    assert second.finished
    assert not runtime.driveway_controller.is_reserved("A_IN")
    assert not runtime.driveway_controller.is_reserved("B_OUT")
    runtime.validate()
