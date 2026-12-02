"""Audit directed road connectivity between every city gate and parking lot."""

import json
from pathlib import Path

from environment.sumo_network import SUMORoadNetwork


ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / "data" / "scenarios" / "generated"

manifest = json.loads(
    (SCENARIO_DIR / "manifest.json").read_text(encoding="utf-8")
)

total_pairs = 0
inbound_ok = 0
outbound_ok = 0
failures = []


def valid_route(network, route, origin, destination):
    if origin == destination:
        return route == []

    if not route:
        return False

    roads = network.roads

    if roads[route[0]].from_node != origin:
        return False

    if roads[route[-1]].to_node != destination:
        return False

    return all(
        network.edge_graph.has_edge(first, second)
        for first, second in zip(route, route[1:])
    )


for item in manifest:
    scenario_path = ROOT / item["file"]
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    network = SUMORoadNetwork.from_file(scenario["source_network"])

    scenario_pairs = 0
    scenario_inbound = 0
    scenario_outbound = 0
    scenario_failures = []

    for gate in scenario["gates"]:
        for lot in scenario["parking"]["lots"]:
            total_pairs += 1
            scenario_pairs += 1

            gate_node = gate["node_id"]
            access_node = lot["access_node"]

            inbound = network.route_edges(gate_node, access_node)
            outbound = network.route_edges(access_node, gate_node)

            inbound_valid = valid_route(
                network, inbound, gate_node, access_node
            )
            outbound_valid = valid_route(
                network, outbound, access_node, gate_node
            )

            # The final inbound road must actually enter the lot's
            # access junction through one of its declared entry roads.
            if inbound_valid and inbound:
                inbound_valid = (
                    inbound[-1] in lot["entry_road_ids"]
                )

            # The first outbound road must leave the lot's access
            # junction through one of its declared exit roads.
            if outbound_valid and outbound:
                outbound_valid = (
                    outbound[0] in lot["exit_road_ids"]
                )

            if inbound_valid:
                inbound_ok += 1
                scenario_inbound += 1

            if outbound_valid:
                outbound_ok += 1
                scenario_outbound += 1

            if not inbound_valid or not outbound_valid:
                scenario_failures.append({
                    "gate": gate_node,
                    "lot": lot["id"],
                    "access_node": access_node,
                    "inbound": inbound_valid,
                    "outbound": outbound_valid,
                    "inbound_route": inbound,
                    "outbound_route": outbound,
                })

    failures.extend(
        (item["name"], failure)
        for failure in scenario_failures
    )

    print(
        f"{item['name']:14} "
        f"pairs={scenario_pairs:3} "
        f"inbound={scenario_inbound:3}/{scenario_pairs:3} "
        f"outbound={scenario_outbound:3}/{scenario_pairs:3} "
        f"failures={len(scenario_failures)}"
    )

print("\n========== TOTALS ==========")
print(f"Gate-lot pairs: {total_pairs}")
print(f"Inbound routes: {inbound_ok}/{total_pairs}")
print(f"Outbound routes: {outbound_ok}/{total_pairs}")
print(f"Failed pairs:   {len(failures)}")

if failures:
    print("\n========== FAILURE DETAILS ==========")
    for scenario_name, failure in failures:
        print(f"\n{scenario_name}: {failure}")

    raise SystemExit(1)

print("\nAll gate-to-lot directed road routes are valid.")
