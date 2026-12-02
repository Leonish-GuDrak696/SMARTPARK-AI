"""Audit physical lane-level routes between every gate and parking lot."""

from pathlib import Path
from math import dist
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from environment.city_scenario import load_city_scenario
from environment.network_navigation import NetworkNavigationPlanner


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data" / "scenarios" / "generated"
MAX_CONNECTOR_GAP = 8.0


def lane(road, index):
    return next(item for item in road.lanes if item.index == index)


def transition_gaps(network, connection):
    source = lane(
        network.roads[connection.from_edge], connection.from_lane
    ).shape
    target = lane(
        network.roads[connection.to_edge], connection.to_lane
    ).shape

    if not source or not target:
        return [float("inf")]

    if connection.via_shape:
        return [
            dist(source[-1], connection.via_shape[0]),
            dist(connection.via_shape[-1], target[0]),
        ]

    return [dist(source[-1], target[0])]


totals = {
    "pairs": 0,
    "routes": 0,
    "failures": 0,
    "lane_mismatches": 0,
    "missing_connectors": 0,
    "large_gaps": 0,
}
worst_gap = (0.0, None)

for path in sorted(SCENARIOS.glob("*.json")):
    if path.name == "manifest.json":
        continue

    scenario = load_city_scenario(path)
    network = scenario.network
    planner = NetworkNavigationPlanner(network)

    counts = {
        "pairs": 0,
        "routes": 0,
        "failures": 0,
        "lane_mismatches": 0,
        "missing_connectors": 0,
        "large_gaps": 0,
    }

    for gate in scenario.gates:
        if not gate.entry_enabled:
            continue

        for lot in scenario.parking_lots:
            counts["pairs"] += 1
            totals["pairs"] += 1

            directions = (
                (
                    "in",
                    gate.node_id,
                    lot.access_node,
                    set(lot.entry_road_ids),
                    "last",
                ),
                (
                    "out",
                    lot.access_node,
                    gate.node_id,
                    set(lot.exit_road_ids),
                    "first",
                ),
            )

            for label, origin, destination, expected, endpoint in directions:
                try:
                    route = planner.route(origin, destination)
                    if route is None:
                        raise ValueError("No route returned")

                    if route.edge_ids:
                        actual = (
                            route.edge_ids[-1]
                            if endpoint == "last"
                            else route.edge_ids[0]
                        )
                        if expected and actual not in expected:
                            raise ValueError(
                                f"{label}: endpoint road {actual} "
                                f"not in configured access roads"
                            )

                    for previous, current in zip(
                        route.connections, route.connections[1:]
                    ):
                        if previous.to_lane != current.from_lane:
                            counts["lane_mismatches"] += 1

                    for connection in route.connections:
                        if connection.via and not connection.via_shape:
                            counts["missing_connectors"] += 1

                        for gap in transition_gaps(network, connection):
                            if gap > worst_gap[0]:
                                worst_gap = (
                                    gap,
                                    (
                                        path.stem,
                                        origin,
                                        destination,
                                        connection.from_edge,
                                        connection.to_edge,
                                    ),
                                )
                            if gap > MAX_CONNECTOR_GAP:
                                counts["large_gaps"] += 1

                    counts["routes"] += 1

                except Exception as exc:
                    counts["failures"] += 1
                    print(
                        f"FAIL {path.stem} {gate.gate_id}->{lot.lot_id} "
                        f"{label}: {exc}"
                    )

    for key in counts:
        totals[key] += counts[key]

    print(
        f"{path.stem:14} "
        f"pairs={counts['pairs']:3} "
        f"routes={counts['routes']:3} "
        f"failures={counts['failures']} "
        f"lane_mismatch={counts['lane_mismatches']} "
        f"missing_connector={counts['missing_connectors']} "
        f"large_gaps={counts['large_gaps']}"
    )

print("\n========== TOTAL ROUTE AUDIT ==========")
for key, value in totals.items():
    print(f"{key:22} {value}")

print(f"worst_connector_gap    {worst_gap[0]:.3f} m")
print(f"worst_gap_location     {worst_gap[1]}")

if (
    totals["failures"]
    or totals["lane_mismatches"]
    or totals["missing_connectors"]
    or totals["large_gaps"]
):
    raise SystemExit("NETWORK ROUTE AUDIT FAILED")

print("\nNETWORK ROUTE AUDIT PASSED")
