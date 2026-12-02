from pathlib import Path

import pytest

from environment.city_scenario import load_city_scenario
from environment.network_access import NetworkAccessPlanner
from environment.network_parking import NetworkParkingLot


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


def test_inbound_and_outbound_access_for_all_scenario_lots(scenarios):
    checked = 0

    for scenario in scenarios:
        lots = {
            source.lot_id: NetworkParkingLot.from_scenario(source)
            for source in scenario.parking_lots
        }
        planner = NetworkAccessPlanner(scenario, lots)

        for gate in scenario.gates:
            for source in scenario.parking_lots:
                lot = lots[source.lot_id]
                slot = lot.slots[0]

                if gate.entry_enabled:
                    route = planner.inbound(
                        "test_vehicle",
                        gate,
                        lot.lot_id,
                        slot.slot_id,
                    )
                    assert route.direction == "inbound"
                    assert route.points
                    assert route.points[0] == scenario.network.nodes[gate.node_id].position
                    assert route.points[-1] == slot.position
                    assert route.total_distance > 0
                    assert all(
                        b != a for a, b in zip(route.points, route.points[1:])
                    )
                    checked += 1

                if gate.exit_enabled:
                    route = planner.outbound(
                        "test_vehicle",
                        lot.lot_id,
                        slot.slot_id,
                        gate,
                    )
                    assert route.direction == "outbound"
                    assert route.points
                    assert route.points[0] == slot.position
                    assert route.points[-1] == scenario.network.nodes[gate.node_id].position
                    assert route.total_distance > 0
                    assert all(
                        b != a for a, b in zip(route.points, route.points[1:])
                    )
                    checked += 1

    assert checked > 500


def test_inbound_and_outbound_use_authorized_access_roads(scenarios):
    for scenario in scenarios:
        lots = {
            source.lot_id: NetworkParkingLot.from_scenario(source)
            for source in scenario.parking_lots
        }
        planner = NetworkAccessPlanner(scenario, lots)

        for source in scenario.parking_lots:
            lot = lots[source.lot_id]
            slot = lot.slots[0]

            for gate in scenario.gates:
                if gate.entry_enabled:
                    route = planner.inbound(
                        "inbound_test",
                        gate,
                        lot.lot_id,
                        slot.slot_id,
                    )
                    if route.network_edge_ids:
                        assert route.network_edge_ids[-1] in source.entry_road_ids

                if gate.exit_enabled:
                    route = planner.outbound(
                        "outbound_test",
                        lot.lot_id,
                        slot.slot_id,
                        gate,
                    )
                    if route.network_edge_ids:
                        assert route.network_edge_ids[0] in source.exit_road_ids


def test_unknown_lot_is_rejected(scenarios):
    scenario = scenarios[0]
    lots = {
        source.lot_id: NetworkParkingLot.from_scenario(source)
        for source in scenario.parking_lots
    }
    planner = NetworkAccessPlanner(scenario, lots)
    gate = next(g for g in scenario.gates if g.entry_enabled)

    with pytest.raises(KeyError):
        planner.inbound("vehicle", gate, "missing_lot", "missing_slot")
