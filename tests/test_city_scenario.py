"""Tests for generated network-backed city scenario loading."""

from pathlib import Path

import pytest

from environment.city_scenario import load_city_scenario


SCENARIO_DIR = Path("data/scenarios/generated")


def scenario_files():
    return sorted(
        path for path in SCENARIO_DIR.glob("*.json")
        if path.name != "manifest.json"
    )


@pytest.mark.parametrize(
    "scenario_path",
    scenario_files(),
    ids=lambda path: path.stem,
)
def test_generated_scenario_loads_and_matches_network(scenario_path):
    scenario = load_city_scenario(scenario_path)

    assert scenario.scenario_id == scenario_path.stem
    assert scenario.network.validate()["strongly_connected"]
    assert scenario.total_capacity == 36
    assert len(scenario.parking_lots) == 3
    assert len(scenario.terrain_regions) == 4
    assert scenario.demand_profiles.keys() == {"low", "normal", "peak"}


def test_scenario_parking_access_references_are_valid():
    for path in scenario_files():
        scenario = load_city_scenario(path)
        roads = scenario.network.roads
        nodes = scenario.network.nodes

        for lot in scenario.parking_lots:
            assert lot.access_node in nodes
            assert set(lot.entry_road_ids) <= roads.keys()
            assert set(lot.exit_road_ids) <= roads.keys()
            assert len(lot.driveway) >= 2
            assert len(lot.footprint) >= 3


def test_demand_arrivals_use_enabled_entry_gates():
    for path in scenario_files():
        scenario = load_city_scenario(path)
        enabled_nodes = {
            gate.node_id for gate in scenario.gates if gate.entry_enabled
        }

        for profile in scenario.demand_profiles.values():
            assert len(profile.arrivals) > 0
            assert all(
                arrival.gate_node in enabled_nodes
                for arrival in profile.arrivals
            )


def test_manifest_is_not_accepted_as_a_scenario():
    manifest = SCENARIO_DIR / "manifest.json"
    if not manifest.exists():
        pytest.skip("No generated manifest")

    with pytest.raises(ValueError, match="not a scenario object"):
        load_city_scenario(manifest)
