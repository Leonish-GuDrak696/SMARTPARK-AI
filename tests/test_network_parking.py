from dataclasses import replace

import pytest
from shapely.geometry import Point

from environment.city_scenario import load_city_scenario
from environment.network_parking import NetworkParkingLot
from environment.parking_slot import SlotStatus


@pytest.fixture(scope="module")
def scenarios():
    from pathlib import Path

    root = Path("data/scenarios/generated")
    if not root.exists():
        root = Path("data/scenarios")

    return [
        load_city_scenario(path)
        for path in sorted(root.glob("*.json"))
        if path.name != "manifest.json"
    ]


def test_all_scenario_lots_have_valid_slot_geometry(scenarios):
    count = 0

    for scenario in scenarios:
        for source in scenario.parking_lots:
            lot = NetworkParkingLot.from_scenario(source)
            result = lot.validate()

            assert lot.capacity == source.capacity
            assert result["unique_slot_ids"]
            assert result["unique_vehicle_owners"]
            assert result["all_slots_inside_footprint"]
            assert lot.available_slots == source.capacity
            assert lot.reserved_slots == 0
            assert lot.occupied_slots == 0
            count += 1

    assert count == 27


def test_slot_reservation_is_unique_and_capacity_bounded(scenarios):
    source = scenarios[0].parking_lots[0]
    lot = NetworkParkingLot.from_scenario(source)

    reserved = []
    for index in range(source.capacity):
        slot = lot.reserve_slot(f"vehicle_{index}")
        assert slot is not None
        reserved.append(slot)

    assert len({slot.slot_id for slot in reserved}) == source.capacity
    assert lot.available_slots == 0
    assert lot.reserved_slots == source.capacity
    assert lot.reserve_slot("overflow") is None


def test_slot_cannot_be_reserved_twice(scenarios):
    lot = NetworkParkingLot.from_scenario(scenarios[0].parking_lots[0])

    first = lot.reserve_slot("vehicle_a")
    assert first is not None

    assert first.reserve("vehicle_b") is False
    assert first.vehicle_id == "vehicle_a"


def test_occupy_and_release_preserve_slot_ownership(scenarios):
    lot = NetworkParkingLot.from_scenario(scenarios[0].parking_lots[0])

    slot = lot.reserve_slot("vehicle_a")
    assert slot is not None

    assert slot.occupy("vehicle_b") is False
    assert slot.status == SlotStatus.RESERVED

    assert slot.occupy("vehicle_a") is True
    assert lot.occupied_slots == 1

    assert lot.release_vehicle("vehicle_b") is False
    assert lot.release_vehicle("vehicle_a") is True
    assert slot.status == SlotStatus.AVAILABLE
    assert slot.vehicle_id is None


def test_unknown_slot_raises_key_error(scenarios):
    lot = NetworkParkingLot.from_scenario(scenarios[0].parking_lots[0])

    with pytest.raises(KeyError):
        lot.get_slot("does_not_exist")


def test_invalid_boundary_margin_is_rejected(scenarios):
    with pytest.raises(ValueError):
        NetworkParkingLot.from_scenario(
            scenarios[0].parking_lots[0],
            boundary_margin=-1,
        )
