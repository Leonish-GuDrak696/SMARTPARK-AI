"""Audit SUMO junction movement geometry across generated city scenarios."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from environment.city_scenario import load_city_scenario
from environment.network_junction_conflicts import (
    NetworkJunctionConflictMapper,
)


ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / "data" / "scenarios" / "generated"


def audit_scenario(path: Path):
    scenario = load_city_scenario(path)
    mapper = NetworkJunctionConflictMapper(scenario.network)

    total_movements = 0
    total_pairs = 0
    total_conflicts = 0
    empty_zones = []
    invalid_paths = []
    fully_serialized = 0

    print(f"\n========== {scenario.scenario_id} ==========")

    for junction_id in mapper.junction_ids:
        movements = mapper.movements_at(junction_id)
        count = len(movements)
        total_movements += count

        for movement in movements:
            if not movement.conflict_zones:
                empty_zones.append((junction_id, movement.movement_id))
            if len(movement.path) < 2:
                invalid_paths.append((junction_id, movement.movement_id))

        possible = count * (count - 1) // 2
        conflicts = sum(
            mapper.movements_conflict(movements[i], movements[j])
            for i in range(count)
            for j in range(i + 1, count)
        )
        compatible = possible - conflicts

        total_pairs += possible
        total_conflicts += conflicts

        if possible and compatible == 0:
            fully_serialized += 1

        if count > 1:
            print(
                f"junction={junction_id:>8} "
                f"movements={count:>3} "
                f"conflicts={conflicts:>4}/{possible:<4} "
                f"compatible={compatible:>4}"
            )

    compatible_pairs = total_pairs - total_conflicts

    print(
        f"SUMMARY movements={total_movements} "
        f"pairs={total_pairs} "
        f"conflicts={total_conflicts} "
        f"compatible={compatible_pairs} "
        f"fully_serialized_junctions={fully_serialized}"
    )

    return {
        "scenario": scenario.scenario_id,
        "junctions": len(mapper.junction_ids),
        "movements": total_movements,
        "pairs": total_pairs,
        "conflicts": total_conflicts,
        "compatible": compatible_pairs,
        "fully_serialized": fully_serialized,
        "empty_zones": empty_zones,
        "invalid_paths": invalid_paths,
    }


def main():
    paths = sorted(
        path for path in SCENARIO_DIR.glob("*.json")
        if path.name != "manifest.json"
    )

    if not paths:
        raise SystemExit(f"No scenario JSON files found in {SCENARIO_DIR}")

    results = [audit_scenario(path) for path in paths]

    print("\n========== AGGREGATE ==========")
    print(f"Scenarios: {len(results)}")
    print(f"Junctions: {sum(r['junctions'] for r in results)}")
    print(f"Movements: {sum(r['movements'] for r in results)}")
    print(f"Movement pairs: {sum(r['pairs'] for r in results)}")
    print(f"Conflicting pairs: {sum(r['conflicts'] for r in results)}")
    print(f"Compatible pairs: {sum(r['compatible'] for r in results)}")
    print(
        "Fully serialized junctions:",
        sum(r["fully_serialized"] for r in results),
    )

    empty = [item for r in results for item in r["empty_zones"]]
    invalid = [item for r in results for item in r["invalid_paths"]]

    print(f"Empty conflict zones: {len(empty)}")
    print(f"Invalid movement paths: {len(invalid)}")

    if empty:
        print("EMPTY ZONES:", empty[:20])
    if invalid:
        print("INVALID PATHS:", invalid[:20])

    if empty or invalid:
        raise SystemExit("NETWORK JUNCTION GEOMETRY AUDIT FAILED")

    print("\nNETWORK JUNCTION GEOMETRY AUDIT PASSED")


if __name__ == "__main__":
    main()
