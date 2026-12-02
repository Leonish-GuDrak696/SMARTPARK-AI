import json
from pathlib import Path

from environment.sumo_network import SUMORoadNetwork

ROOT = Path(".")
SCENARIO_DIR = ROOT / "data/scenarios/generated"

manifest = json.loads(
    (SCENARIO_DIR / "manifest.json").read_text()
)

total_pairs = 0
total_forward = 0
total_reverse = 0
failed = []

for item in manifest:
    scenario_path = ROOT / item["file"]
    scenario = json.loads(scenario_path.read_text())

    network = SUMORoadNetwork.from_file(
        scenario["source_network"]
    )

    gates = scenario["gates"]
    lots = scenario["parking"]["lots"]

    forward = 0
    reverse = 0
    pairs = 0

    for gate in gates:
        for lot in lots:
            pairs += 1

            outbound = network.route_edges(
                gate["node_id"],
                lot["access_node"],
            )
            inbound = network.route_edges(
                lot["access_node"],
                gate["node_id"],
            )

            if outbound:
                forward += 1
            else:
                failed.append((
                    scenario["scenario_id"],
                    gate["node_id"],
                    lot["id"],
                    "gate_to_lot",
                ))

            if inbound:
                reverse += 1
            else:
                failed.append((
                    scenario["scenario_id"],
                    lot["id"],
                    gate["node_id"],
                    "lot_to_gate",
                ))

    total_pairs += pairs
    total_forward += forward
    total_reverse += reverse

    print(
        f"{scenario['scenario_id']:14} "
        f"gate-lot pairs={pairs:3} "
        f"entry={forward:3}/{pairs:<3} "
        f"exit={reverse:3}/{pairs:<3}"
    )

print("\n========== CONNECTIVITY SUMMARY ==========")
print("Total gate-lot pairs:", total_pairs)
print("Reachable entries:", total_forward)
print("Reachable exits:", total_reverse)
print("Failed directions:", len(failed))

if failed:
    print("\n========== FIRST 30 FAILURES ==========")
    for failure in failed[:30]:
        print(failure)

print("\n========== SCENARIO DIVERSITY ==========")
for item in manifest:
    scenario = json.loads(
        (ROOT / item["file"]).read_text()
    )
    print(
        f"{item['name']:14} "
        f"seed={scenario['seed']} "
        f"capacity={scenario['parking']['total_capacity']} "
        f"terrain={len(scenario['territory']['terrain_regions'])} "
        f"gates={len(scenario['gates'])}"
    )
