from pathlib import Path

import pytest

from environment.city_scenario import ScenarioArrival, load_city_scenario
from environment.network_parking_env import (
    NetworkParkingEnvironment,
    NetworkParkingStatus,
)
from environment.parking_slot import SlotStatus
from environment.terrain import TerrainMap


@pytest.fixture(scope="module")
def scenario():
    root = Path("data/scenarios/generated")
    if not root.exists():
        root = Path("data/scenarios")
    path = sorted(p for p in root.glob("*.json") if p.name != "manifest.json")[0]
    return load_city_scenario(path)


def make_arrival(scenario, vehicle_id="LIFE-1", dwell=3):
    gate = next(g for g in scenario.gates if g.entry_enabled and g.exit_enabled)
    return ScenarioArrival(
        vehicle_id=vehicle_id,
        arrival_tick=0,
        gate_node=gate.node_id,
        dwell_ticks_after_parking=dwell,
    )


def test_full_vehicle_lifecycle_releases_slot_only_after_exit(scenario):
    arrival = make_arrival(scenario, dwell=3)
    env = NetworkParkingEnvironment(
        scenario,
        arrivals=[arrival],
        vehicle_speed=25.0,
        movement_request_distance=50.0,
    )

    env.run(500)
    vehicle = env.vehicles[arrival.vehicle_id]

    assert vehicle.status == NetworkParkingStatus.DEPARTED
    assert vehicle.parked_tick is not None
    assert vehicle.departed_tick is not None
    assert vehicle.departed_tick - vehicle.parked_tick >= arrival.dwell_ticks_after_parking
    assert env.total_available_slots == env.total_capacity
    assert env.total_reserved_slots == 0
    assert env.total_occupied_slots == 0
    env.validate()


def test_departure_waits_when_its_spawn_footprint_is_occupied(scenario):
    arrival = make_arrival(scenario, vehicle_id="DEPARTURE-WAIT", dwell=10_000)
    env = NetworkParkingEnvironment(
        scenario,
        arrivals=[arrival],
        vehicle_speed=25.0,
        movement_request_distance=50.0,
    )

    for _ in range(500):
        env.step()
        vehicle = env.vehicles[arrival.vehicle_id]
        if vehicle.status == NetworkParkingStatus.PARKED:
            break

    vehicle = env.vehicles[arrival.vehicle_id]
    assert vehicle.status == NetworkParkingStatus.PARKED

    candidate = env._outbound_candidate(vehicle)
    assert candidate is not None
    _, route = candidate

    env.movement_runtime.add_vehicle(
        "DEPARTURE-SPAWN-BLOCKER",
        route,
        length=env.vehicle_length,
        width=env.vehicle_width,
        max_speed=env.vehicle_speed,
    )

    assert env._outbound_candidate(vehicle) is None
    assert vehicle.status == NetworkParkingStatus.PARKED

    slot = env.lots[vehicle.lot_id].get_slot(vehicle.slot_id)
    assert slot.status == SlotStatus.OCCUPIED
    assert slot.vehicle_id == vehicle.vehicle_id
    env.validate()


def test_full_lot_queues_without_releasing_or_double_assigning(scenario):
    arrival = make_arrival(scenario, vehicle_id="WAITING")
    env = NetworkParkingEnvironment(scenario, arrivals=[arrival])

    # Simulate a full facility using valid slot reservations.
    held = []
    for lot in env.lots.values():
        for slot in lot.slots:
            owner = f"HOLD-{len(held)}"
            assert slot.reserve(owner)
            held.append((lot, owner))
    assert env.total_available_slots == 0

    result = env.step()
    vehicle = env.vehicles[arrival.vehicle_id]
    assert vehicle.status == NetworkParkingStatus.QUEUED
    assert arrival.vehicle_id in result.queued
    assert vehicle.slot_id is None

    lot, owner = held.pop()
    assert lot.release_vehicle(owner)
    env.step()
    assert vehicle.status == NetworkParkingStatus.INBOUND
    assert vehicle.slot_id is not None
    env.validate()


def test_two_arrivals_receive_distinct_slots(scenario):
    gate = next(g for g in scenario.gates if g.entry_enabled)
    arrivals = [
        ScenarioArrival("CAR-A", 0, gate.node_id, 0),
        ScenarioArrival("CAR-B", 0, gate.node_id, 0),
    ]
    env = NetworkParkingEnvironment(
        scenario,
        arrivals=arrivals,
        vehicle_speed=5.0,
    )

    env.step()
    env.step()
    first, second = env.vehicles["CAR-A"], env.vehicles["CAR-B"]

    assert first.status == NetworkParkingStatus.INBOUND
    assert second.status == NetworkParkingStatus.INBOUND
    assert (first.lot_id, first.slot_id) != (second.lot_id, second.slot_id)
    env.validate()


def test_reject_policy_rejects_when_facility_is_full(scenario):
    arrival = make_arrival(scenario, vehicle_id="REJECT-ME")
    env = NetworkParkingEnvironment(
        scenario,
        arrivals=[arrival],
        full_policy="reject",
    )
    for lot in env.lots.values():
        for slot in lot.slots:
            slot.reserve(f"HELD-{lot.lot_id}-{slot.slot_id}")

    result = env.step()
    assert env.vehicles[arrival.vehicle_id].status == NetworkParkingStatus.REJECTED
    assert arrival.vehicle_id in result.rejected
    assert env.total_available_slots == 0


def test_scenario_terrain_is_enabled_by_default(scenario):
    env = NetworkParkingEnvironment(scenario, arrivals=[])

    assert len(env.terrain.regions) == len(scenario.terrain_regions)
    assert env.movement_runtime.terrain is env.terrain

    for raw, region in zip(scenario.terrain_regions, env.terrain.regions):
        assert region.region_id == raw["id"]
        assert region.terrain_type == raw["type"]
        assert len(region.vertices) == len(raw["polygon"])
        assert env.terrain.is_restricted(region.vertices[0])


def test_explicit_terrain_overrides_scenario_terrain(scenario):
    min_x, min_y, max_x, max_y = scenario.bounds
    empty_terrain = TerrainMap(width=max_x, height=max_y, regions=())

    env = NetworkParkingEnvironment(
        scenario,
        arrivals=[],
        terrain=empty_terrain,
    )

    assert env.terrain is empty_terrain
    assert env.movement_runtime.terrain is empty_terrain
    assert not env.terrain.regions
