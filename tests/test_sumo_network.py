import json
from pathlib import Path

import pytest

from environment.sumo_network import SUMORoadNetwork


ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / "data" / "scenarios" / "sumo"
MANIFEST = json.loads(
    (SCENARIO_DIR / "manifest.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def networks():
    return {
        item["name"]: SUMORoadNetwork.from_file(
            ROOT / item["file"]
        )
        for item in MANIFEST
    }


def test_all_nine_networks_import(networks):
    assert len(networks) == 9
    assert all(network.node_count > 0 for network in networks.values())
    assert all(network.road_count > 0 for network in networks.values())


def test_all_generated_networks_are_directly_strongly_connected(networks):
    assert all(
        network.is_strongly_connected
        for network in networks.values()
    )


def test_lane_geometry_and_lengths_are_preserved(networks):
    for network in networks.values():
        lanes = [
            lane
            for road in network.roads.values()
            for lane in road.lanes
        ]
        assert lanes
        assert all(lane.length > 0 for lane in lanes)
        assert all(len(lane.shape) >= 2 for lane in lanes)


def test_connections_reference_imported_roads(networks):
    for network in networks.values():
        assert network.connection_count > 0
        assert all(
            item.from_edge in network.roads
            and item.to_edge in network.roads
            for item in network.connections
        )


def test_boundary_candidates_exist(networks):
    for network in networks.values():
        assert len(network.boundary_nodes()) >= 2


def test_route_respects_directed_connections(networks):
    for network in networks.values():
        gates = network.boundary_nodes()
        route = network.route_edges(gates[0], gates[-1])

        assert route
        assert route[0] in network.roads
        assert route[-1] in network.roads

        for first, second in zip(route, route[1:]):
            assert network.edge_graph.has_edge(first, second)

        assert network.roads[route[0]].from_node == gates[0]
        assert network.roads[route[-1]].to_node == gates[-1]


def test_validation_reports_real_geometry(networks):
    for network in networks.values():
        result = network.validate()
        assert result["nodes"] == network.node_count
        assert result["roads"] == network.road_count
        assert result["lanes_with_geometry"] == result["lanes"]
        assert result["strong_components"] == 1


def test_route_edges_minimizes_total_physical_road_length():
    from types import SimpleNamespace

    import networkx as nx

    network = SUMORoadNetwork.__new__(SUMORoadNetwork)
    network.nodes = {
        node_id: object()
        for node_id in ("S", "X", "Y", "Z", "W", "T")
    }

    specifications = [
        ("a", "S", "X", 10.0),
        ("b", "X", "Y", 100.0),
        ("c", "Y", "T", 10.0),
        ("d", "X", "Z", 20.0),
        ("e", "Z", "W", 20.0),
        ("f", "W", "Y", 20.0),
    ]

    network.roads = {
        edge_id: SimpleNamespace(
            edge_id=edge_id,
            from_node=start,
            to_node=end,
            length=length,
        )
        for edge_id, start, end, length in specifications
    }

    network.edge_graph = nx.DiGraph()
    network.edge_graph.add_edges_from([
        ("a", "b", {"weight": 100.0}),
        ("b", "c", {"weight": 10.0}),
        ("a", "d", {"weight": 20.0}),
        ("d", "e", {"weight": 20.0}),
        ("e", "f", {"weight": 20.0}),
        ("f", "c", {"weight": 10.0}),
    ])

    route = network.route_edges("S", "T")

    assert route == ["a", "d", "e", "f", "c"]
    assert sum(network.roads[edge].length for edge in route) == 80.0
