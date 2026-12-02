"""Build reproducible, physically connected parking-city scenarios."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, unary_union

from environment.sumo_network import SUMORoadNetwork


TERRAIN_TYPES = ("water", "forest", "mountain", "restricted")

LOT_CAPACITIES = (8, 12, 16)
MAX_DRIVEWAY_LENGTH = 180.0
DRIVEWAY_WIDTH = 7.0


def _road_geometry(network):
    lines = []

    for road in network.roads.values():
        shape = road.shape
        if len(shape) < 2:
            shape = (
                network.nodes[road.from_node].position,
                network.nodes[road.to_node].position,
            )
        lines.append(LineString(shape))

    if not lines:
        raise ValueError("Network contains no usable road geometry")

    return unary_union(lines)


def _irregular_polygon(rng, cx, cy, rx, ry):
    count = rng.randint(7, 10)
    points = []

    for index in range(count):
        angle = 2 * math.pi * index / count
        radius = rng.uniform(0.72, 1.0)
        points.append((
            cx + rx * radius * math.cos(angle),
            cy + ry * radius * math.sin(angle),
        ))

    polygon = Polygon(points)
    return polygon if polygon.is_valid else polygon.buffer(0)


def _generate_terrain(network, road_geometry, seed, count=4):
    rng = random.Random(seed)
    min_x, min_y, max_x, max_y = network.bounds
    territory = box(min_x, min_y, max_x, max_y)

    road_clearance = road_geometry.buffer(17)
    regions = []
    attempts = 0

    while len(regions) < count and attempts < 1800:
        attempts += 1

        cx = rng.uniform(min_x + 35, max_x - 35)
        cy = rng.uniform(min_y + 35, max_y - 35)
        rx = rng.uniform(16, 35)
        ry = rng.uniform(14, 32)

        polygon = _irregular_polygon(rng, cx, cy, rx, ry)

        if polygon.is_empty or polygon.area < 250:
            continue
        if not territory.contains(polygon):
            continue
        if polygon.intersects(road_clearance):
            continue
        if any(
            polygon.buffer(12).intersects(existing["geometry"])
            for existing in regions
        ):
            continue

        terrain_type = TERRAIN_TYPES[len(regions) % len(TERRAIN_TYPES)]
        regions.append({
            "id": f"terrain_{len(regions) + 1:02d}",
            "type": terrain_type,
            "geometry": polygon,
        })

    if len(regions) != count:
        raise RuntimeError(
            f"Could place only {len(regions)}/{count} terrain regions "
            f"for seed {seed}"
        )

    return [
        {
            "id": region["id"],
            "type": region["type"],
            "polygon": [
                [round(x, 2), round(y, 2)]
                for x, y in list(region["geometry"].exterior.coords)[:-1]
            ],
            "area": round(region["geometry"].area, 2),
        }
        for region in regions
    ]


def _node_road_access(network, node_id):
    """Return directed roads available when entering/leaving a junction."""
    incoming = sorted(
        road.edge_id for road in network.roads.values()
        if road.to_node == node_id
    )
    outgoing = sorted(
        road.edge_id for road in network.roads.values()
        if road.from_node == node_id
    )
    return incoming, outgoing


def _make_driveway(network, node_id, footprint, road_geometry,
                   terrain_shapes, existing_lots):
    """Build and validate a driveway from a junction to a lot boundary."""
    node = network.nodes[node_id]
    road_point = Point(node.position)
    lot_point, _ = nearest_points(footprint, road_point)

    driveway = LineString([
        node.position,
        (lot_point.x, lot_point.y),
    ])

    if driveway.is_empty or driveway.length < 5:
        return None

    if driveway.length > MAX_DRIVEWAY_LENGTH:
        return None

    # The driveway may leave the junction through its immediate road
    # envelope, but must not cross another road further along its length.
    outside_junction = driveway.difference(road_point.buffer(20))
    if outside_junction.intersects(road_geometry.buffer(5)):
        return None

    if any(driveway.intersects(shape) for shape in terrain_shapes):
        return None

    if any(driveway.intersects(lot) for lot in existing_lots):
        return None

    incoming, outgoing = _node_road_access(network, node_id)
    if not incoming or not outgoing:
        return None

    return {
        "road_point": [round(v, 2) for v in node.position],
        "lot_point": [round(lot_point.x, 2), round(lot_point.y, 2)],
        "geometry": [
            [round(x, 2), round(y, 2)]
            for x, y in driveway.coords
        ],
        "length": round(driveway.length, 2),
        "width": DRIVEWAY_WIDTH,
        "incoming_road_ids": incoming,
        "outgoing_road_ids": outgoing,
    }


def _generate_parking_lots(
    network,
    road_geometry,
    terrain,
    seed,
    excluded_nodes=None,
    count=3,
):
    rng = random.Random(seed + 991)
    min_x, min_y, max_x, max_y = network.bounds
    territory = box(min_x, min_y, max_x, max_y)

    road_clearance = road_geometry.buffer(13)
    terrain_shapes = [
        Polygon(region["polygon"]) for region in terrain
    ]
    excluded_nodes = set(excluded_nodes or ())

    # Only internal junctions with both incoming and outgoing road access.
    candidates = []
    for node_id, node in network.nodes.items():
        if node_id in excluded_nodes:
            continue

        incoming, outgoing = _node_road_access(network, node_id)
        if incoming and outgoing:
            candidates.append(node_id)

    if len(candidates) < count:
        raise RuntimeError(
            f"Only {len(candidates)} internal access junctions available; "
            f"{count} lots requested"
        )

    lots = []
    lot_shapes = []
    used_access_nodes = set()
    attempts = 0
    max_attempts = 12000

    while len(lots) < count and attempts < max_attempts:
        attempts += 1

        cx = rng.uniform(min_x + 28, max_x - 28)
        cy = rng.uniform(min_y + 28, max_y - 28)

        width = rng.uniform(25, 34)
        height = rng.uniform(20, 28)
        footprint = box(
            cx - width / 2,
            cy - height / 2,
            cx + width / 2,
            cy + height / 2,
        )

        if not territory.contains(footprint):
            continue
        if footprint.intersects(road_clearance):
            continue
        if any(
            footprint.intersects(shape.buffer(8))
            for shape in terrain_shapes
        ):
            continue
        if any(
            footprint.distance(existing) < 45
            for existing in lot_shapes
        ):
            continue

        # Test nearby junctions in increasing geometric distance.
        ordered_nodes = sorted(
            (node_id for node_id in candidates if node_id not in used_access_nodes),
            key=lambda node_id: Point(
                network.nodes[node_id].position
            ).distance(footprint),
        )

        selected = None
        for node_id in ordered_nodes:
            driveway = _make_driveway(
                network,
                node_id,
                footprint,
                road_geometry,
                terrain_shapes,
                lot_shapes,
            )
            if driveway is not None:
                selected = (node_id, driveway)
                break

        if selected is None:
            continue

        node_id, driveway = selected

        lot = {
            "id": f"parking_{len(lots) + 1:02d}",
            "center": [round(cx, 2), round(cy, 2)],
            "footprint": [
                [round(x, 2), round(y, 2)]
                for x, y in list(footprint.exterior.coords)[:-1]
            ],
            "capacity": LOT_CAPACITIES[len(lots)],
            "access_node": node_id,
            "access_distance": driveway["length"],
            "access_point": driveway["lot_point"],
            "road_access_point": driveway["road_point"],
            "driveway": driveway["geometry"],
            "driveway_length": driveway["length"],
            "driveway_width": driveway["width"],
            "entry_road_ids": driveway["incoming_road_ids"],
            "exit_road_ids": driveway["outgoing_road_ids"],
        }

        lots.append(lot)
        lot_shapes.append(footprint)
        used_access_nodes.add(node_id)

    if len(lots) != count:
        raise RuntimeError(
            f"Could place only {len(lots)}/{count} connected parking lots "
            f"for seed {seed} after {attempts} attempts"
        )

    return lots


def _generate_demand(network, lots, gates, seed):
    rng = random.Random(seed + 1777)
    total_capacity = sum(lot["capacity"] for lot in lots)

    profiles = {
        "low": 0.55,
        "normal": 1.0,
        "peak": 1.45,
    }

    result = {}

    for profile, multiplier in profiles.items():
        count = max(1, round(total_capacity * multiplier))
        arrivals = []

        for index in range(count):
            gate = rng.choice(gates)
            arrival_tick = rng.randint(0, 600)
            dwell_ticks = rng.randint(80, 260)

            arrivals.append({
                "vehicle_id": f"{profile.upper()}_{index + 1:03d}",
                "arrival_tick": arrival_tick,
                "gate_node": gate["node_id"],
                "dwell_ticks_after_parking": dwell_ticks,
            })

        arrivals.sort(key=lambda item: item["arrival_tick"])

        result[profile] = {
            "arrival_count": count,
            "arrival_window_ticks": 600,
            "demand_to_capacity_ratio": round(
                count / total_capacity, 3
            ),
            "arrivals": arrivals,
        }

    return result


def build_scenario(network, name, seed):
    road_geometry = _road_geometry(network)

    terrain = _generate_terrain(network, road_geometry, seed)

    gates = [
        {
            "id": f"gate_{index + 1:02d}",
            "node_id": node_id,
            "position": list(network.nodes[node_id].position),
            "entry_enabled": True,
            "exit_enabled": True,
        }
        for index, node_id in enumerate(network.boundary_nodes())
    ]

    if len(gates) < 2:
        raise ValueError(f"{name}: fewer than two usable gates")

    gate_nodes = {gate["node_id"] for gate in gates}

    lots = _generate_parking_lots(
        network,
        road_geometry,
        terrain,
        seed,
        excluded_nodes=gate_nodes,
    )

    demand = _generate_demand(network, lots, gates, seed)

    return {
        "schema_version": 2,
        "scenario_id": name,
        "seed": seed,
        "source_network": network.source,
        "network": {
            "node_count": network.node_count,
            "road_count": network.road_count,
            "connection_count": network.connection_count,
            "bounds": list(network.bounds),
            "strongly_connected": network.is_strongly_connected,
        },
        "territory": {
            "bounds": list(network.bounds),
            "terrain_regions": terrain,
        },
        "parking": {
            "lots": lots,
            "total_capacity": sum(lot["capacity"] for lot in lots),
        },
        "gates": gates,
        "demand_profiles": demand,
        "generation": {
            "terrain_regions_requested": 4,
            "parking_lots_requested": 3,
            "road_clearance_m": 17,
            "max_driveway_length_m": MAX_DRIVEWAY_LENGTH,
            "driveway_width_m": DRIVEWAY_WIDTH,
        },
    }


def build_all(
    sumo_dir="data/scenarios/sumo",
    output_dir="data/scenarios/generated",
):
    sumo_dir = Path(sumo_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = sumo_dir / "manifest.json"
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    generated = []

    for item in manifest:
        name = item["name"]
        network = SUMORoadNetwork.from_file(item["file"])
        suffix = name.rsplit("_", 1)[-1]
        scenario_seed = int(item.get("seed", suffix))

        scenario = build_scenario(
            network,
            name,
            scenario_seed,
        )

        output_path = output_dir / f"{name}.json"
        output_path.write_text(
            json.dumps(scenario, indent=2),
            encoding="utf-8",
        )

        generated.append({
            "name": name,
            "file": str(output_path),
            "seed": scenario["seed"],
            "nodes": network.node_count,
            "roads": network.road_count,
            "parking_capacity": scenario["parking"]["total_capacity"],
            "terrain_regions": len(
                scenario["territory"]["terrain_regions"]
            ),
            "gates": len(scenario["gates"]),
        })

        print(
            f"{name:14} "
            f"lots={len(scenario['parking']['lots'])} "
            f"capacity={scenario['parking']['total_capacity']:2} "
            f"terrain={len(scenario['territory']['terrain_regions'])} "
            f"gates={len(scenario['gates']):2} "
            f"driveways="
            f"{max(lot['driveway_length'] for lot in scenario['parking']['lots']):.1f}m max"
        )

    (output_dir / "manifest.json").write_text(
        json.dumps(generated, indent=2),
        encoding="utf-8",
    )

    print(f"\nGenerated {len(generated)} simulation specifications.")


if __name__ == "__main__":
    build_all()
