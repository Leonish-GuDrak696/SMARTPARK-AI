import json
from pathlib import Path

from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data" / "scenarios" / "generated"


def load_scenarios():
    manifest = json.loads(
        (SCENARIOS / "manifest.json").read_text()
    )
    return [
        json.loads((ROOT / item["file"]).read_text())
        for item in manifest
    ]


def test_all_networks_have_scenario_specs():
    scenarios = load_scenarios()
    assert len(scenarios) >= 9


def test_every_scenario_has_multiple_parking_lots():
    for scenario in load_scenarios():
        lots = scenario["parking"]["lots"]
        assert len(lots) >= 2
        assert scenario["parking"]["total_capacity"] > 0


def test_parking_lots_have_valid_access_nodes():
    for scenario in load_scenarios():
        for lot in scenario["parking"]["lots"]:
            assert lot["access_node"]
            assert lot["access_distance"] <= 240


def test_terrain_polygons_are_valid():
    for scenario in load_scenarios():
        for region in scenario["territory"]["terrain_regions"]:
            polygon = Polygon(region["polygon"])
            assert polygon.is_valid
            assert polygon.area > 0


def test_terrain_does_not_overlap_road_clearance():
    from environment.sumo_network import SUMORoadNetwork
    from environment.scenario_builder import _road_geometry

    for scenario in load_scenarios():
        network = SUMORoadNetwork.from_file(
            scenario["source_network"]
        )
        road_clearance = _road_geometry(network).buffer(17)

        for region in scenario["territory"]["terrain_regions"]:
            polygon = Polygon(region["polygon"])
            assert not polygon.intersects(road_clearance)


def test_gates_are_real_network_nodes():
    from environment.sumo_network import SUMORoadNetwork

    for scenario in load_scenarios():
        network = SUMORoadNetwork.from_file(
            scenario["source_network"]
        )
        for gate in scenario["gates"]:
            assert gate["node_id"] in network.nodes


def test_demand_profiles_are_reproducible_and_complete():
    for scenario in load_scenarios():
        profiles = scenario["demand_profiles"]
        assert set(profiles) == {"low", "normal", "peak"}

        counts = [
            profiles[name]["arrival_count"]
            for name in ("low", "normal", "peak")
        ]
        assert counts[0] < counts[1] < counts[2]

        for profile in profiles.values():
            arrivals = profile["arrivals"]
            assert len(arrivals) == profile["arrival_count"]
            assert arrivals == sorted(
                arrivals, key=lambda item: item["arrival_tick"]
            )
            assert all(item["gate_node"] for item in arrivals)
            assert all(
                item["dwell_ticks_after_parking"] > 0
                for item in arrivals
            )
            assert all(
                "departure_request_tick" not in item
                for item in arrivals
            )


def test_scenario_seeds_and_ids_are_unique():
    scenarios = load_scenarios()
    ids = [scenario["scenario_id"] for scenario in scenarios]
    assert len(ids) == len(set(ids))


def test_radial_scenarios_use_distinct_generation_seeds():
    scenarios = load_scenarios()
    radial = {
        scenario["scenario_id"]: scenario["seed"]
        for scenario in scenarios
        if scenario["scenario_id"].startswith("radial_")
    }
    assert radial == {
        "radial_42": 42,
        "radial_43": 43,
        "radial_44": 44,
    }


def test_dwell_is_not_scheduled_from_city_arrival():
    for scenario in load_scenarios():
        for profile in scenario["demand_profiles"].values():
            for arrival in profile["arrivals"]:
                assert "arrival_tick" in arrival
                assert "dwell_ticks_after_parking" in arrival
                assert "departure_request_tick" not in arrival


def test_parking_lots_have_real_driveway_geometry():
    for scenario in load_scenarios():
        for lot in scenario["parking"]["lots"]:
            footprint = Polygon(lot["footprint"])
            driveway = LineString(lot["driveway"])
            road_point = Point(lot["road_access_point"])
            lot_point = Point(lot["access_point"])

            assert footprint.is_valid
            assert driveway.is_valid
            assert driveway.length > 5
            assert driveway.length <= 180
            assert abs(driveway.length - lot["driveway_length"]) < 0.1
            assert lot["driveway_length"] == lot["access_distance"]
            assert driveway.distance(road_point) < 0.1
            assert driveway.distance(lot_point) < 0.1
            assert footprint.boundary.distance(lot_point) < 0.1


def test_parking_access_is_not_a_city_gate():
    for scenario in load_scenarios():
        gate_nodes = {
            gate["node_id"] for gate in scenario["gates"]
        }

        for lot in scenario["parking"]["lots"]:
            assert lot["access_node"] not in gate_nodes


def test_parking_driveways_have_bidirectional_road_access():
    from environment.sumo_network import SUMORoadNetwork

    for scenario in load_scenarios():
        network = SUMORoadNetwork.from_file(
            scenario["source_network"]
        )

        for lot in scenario["parking"]["lots"]:
            node = lot["access_node"]
            assert node in network.nodes
            assert lot["entry_road_ids"]
            assert lot["exit_road_ids"]

            for road_id in lot["entry_road_ids"]:
                assert network.roads[road_id].to_node == node

            for road_id in lot["exit_road_ids"]:
                assert network.roads[road_id].from_node == node


def test_driveways_do_not_cross_terrain():
    for scenario in load_scenarios():
        terrain = [
            Polygon(region["polygon"])
            for region in scenario["territory"]["terrain_regions"]
        ]

        for lot in scenario["parking"]["lots"]:
            driveway = LineString(lot["driveway"])
            assert all(
                not driveway.intersects(region)
                for region in terrain
            )


def test_lots_have_distinct_access_junctions():
    for scenario in load_scenarios():
        nodes = [
            lot["access_node"]
            for lot in scenario["parking"]["lots"]
        ]
        assert len(nodes) == len(set(nodes))
