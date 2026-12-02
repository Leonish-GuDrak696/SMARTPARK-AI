"""Validated loader for network-backed SMARTPARK city scenarios."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from environment.sumo_network import SUMORoadNetwork


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ScenarioGate:
    gate_id: str
    node_id: str
    position: tuple[float, float]
    entry_enabled: bool
    exit_enabled: bool


@dataclass(frozen=True)
class ScenarioParkingLot:
    lot_id: str
    center: tuple[float, float]
    footprint: tuple[tuple[float, float], ...]
    capacity: int
    access_node: str
    access_point: tuple[float, float]
    road_access_point: tuple[float, float]
    driveway: tuple[tuple[float, float], ...]
    driveway_width: float
    entry_road_ids: tuple[str, ...]
    exit_road_ids: tuple[str, ...]


@dataclass(frozen=True)
class ScenarioArrival:
    vehicle_id: str
    arrival_tick: int
    gate_node: str
    dwell_ticks_after_parking: int


@dataclass(frozen=True)
class ScenarioDemandProfile:
    name: str
    arrival_window_ticks: int
    demand_to_capacity_ratio: float
    arrivals: tuple[ScenarioArrival, ...]


@dataclass
class CityScenario:
    scenario_id: str
    seed: int
    bounds: tuple[float, float, float, float]
    network: SUMORoadNetwork
    terrain_regions: tuple[dict[str, Any], ...]
    parking_lots: tuple[ScenarioParkingLot, ...]
    gates: tuple[ScenarioGate, ...]
    demand_profiles: dict[str, ScenarioDemandProfile]

    @property
    def total_capacity(self) -> int:
        return sum(lot.capacity for lot in self.parking_lots)

    def get_lot(self, lot_id: str) -> ScenarioParkingLot:
        for lot in self.parking_lots:
            if lot.lot_id == lot_id:
                return lot
        raise KeyError(f"Unknown parking lot: {lot_id}")

    def get_gate(self, gate_id: str) -> ScenarioGate:
        for gate in self.gates:
            if gate.gate_id == gate_id:
                return gate
        raise KeyError(f"Unknown gate: {gate_id}")

    def get_demand_profile(self, name: str) -> ScenarioDemandProfile:
        try:
            return self.demand_profiles[name]
        except KeyError:
            raise KeyError(f"Unknown demand profile: {name}") from None

    def summary(self) -> dict[str, Any]:
        diagnostics = self.network.validate()
        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "nodes": diagnostics["nodes"],
            "roads": diagnostics["roads"],
            "connections": diagnostics["connections"],
            "strongly_connected": diagnostics["strongly_connected"],
            "parking_lots": len(self.parking_lots),
            "parking_capacity": self.total_capacity,
            "terrain_regions": len(self.terrain_regions),
            "entry_gates": sum(g.entry_enabled for g in self.gates),
            "exit_gates": sum(g.exit_enabled for g in self.gates),
            "demand_profiles": sorted(self.demand_profiles),
        }


def _point(value, field_name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field_name} must contain exactly two coordinates")
    return float(value[0]), float(value[1])


def load_city_scenario(path: str | Path) -> CityScenario:
    """Load and validate a generated scenario and its referenced SUMO network."""

    scenario_path = Path(path)
    if not scenario_path.is_absolute():
        scenario_path = PROJECT_ROOT / scenario_path
    scenario_path = scenario_path.resolve()

    if not scenario_path.is_file():
        raise FileNotFoundError(f"Scenario file not found: {scenario_path}")

    data = json.loads(scenario_path.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise ValueError(
            f"{scenario_path.name} is not a scenario object "
            "(it may be a manifest or index file)"
        )

    if data.get("schema_version") != 2:
        raise ValueError(
            f"Unsupported scenario schema: {data.get('schema_version')}"
        )

    required = {
        "scenario_id", "seed", "source_network",
        "network", "territory", "parking", "gates", "demand_profiles",
    }
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Scenario is missing fields: {sorted(missing)}")

    network_path = Path(data["source_network"])
    if not network_path.is_absolute():
        network_path = PROJECT_ROOT / network_path
    network_path = network_path.resolve()

    if not network_path.is_file():
        raise FileNotFoundError(f"SUMO network not found: {network_path}")

    network = SUMORoadNetwork.from_file(network_path)

    diagnostics = network.validate()
    expected = data["network"]

    for key, actual_key in (
        ("node_count", "nodes"),
        ("road_count", "roads"),
        ("connection_count", "connections"),
    ):
        if diagnostics[actual_key] != expected[key]:
            raise ValueError(
                f"Network mismatch for {key}: "
                f"scenario={expected[key]}, imported={diagnostics[actual_key]}"
            )

    if not diagnostics["strongly_connected"]:
        raise ValueError("Scenario road network is not strongly connected")

    nodes = network.nodes
    roads = network.roads

    territory = data["territory"]
    bounds = tuple(float(v) for v in territory["bounds"])
    if len(bounds) != 4:
        raise ValueError("Territory bounds must contain four values")

    terrain_regions = []
    for region in territory["terrain_regions"]:
        polygon = tuple(_point(p, "terrain polygon point") for p in region["polygon"])
        if len(polygon) < 3:
            raise ValueError(f"Terrain region {region['id']} has an invalid polygon")
        terrain_regions.append({
            **region,
            "polygon": polygon,
        })

    lots = []
    seen_lot_ids = set()

    for item in data["parking"]["lots"]:
        lot_id = str(item["id"])
        if lot_id in seen_lot_ids:
            raise ValueError(f"Duplicate parking lot ID: {lot_id}")
        seen_lot_ids.add(lot_id)

        access_node = str(item["access_node"])
        if access_node not in nodes:
            raise ValueError(f"Lot {lot_id} references unknown access node {access_node}")

        entry_roads = tuple(str(v) for v in item["entry_road_ids"])
        exit_roads = tuple(str(v) for v in item["exit_road_ids"])

        if not entry_roads or not exit_roads:
            raise ValueError(f"Lot {lot_id} needs entry and exit roads")

        unknown_roads = (set(entry_roads) | set(exit_roads)) - roads.keys()
        if unknown_roads:
            raise ValueError(f"Lot {lot_id} references unknown roads: {sorted(unknown_roads)}")

        driveway = tuple(_point(p, "driveway point") for p in item["driveway"])
        footprint = tuple(_point(p, "parking footprint point") for p in item["footprint"])

        if len(driveway) < 2 or len(footprint) < 3:
            raise ValueError(f"Lot {lot_id} has invalid driveway or footprint geometry")

        capacity = int(item["capacity"])
        if capacity < 1:
            raise ValueError(f"Lot {lot_id} has invalid capacity")

        lots.append(ScenarioParkingLot(
            lot_id=lot_id,
            center=_point(item["center"], "lot center"),
            footprint=footprint,
            capacity=capacity,
            access_node=access_node,
            access_point=_point(item["access_point"], "lot access point"),
            road_access_point=_point(item["road_access_point"], "road access point"),
            driveway=driveway,
            driveway_width=float(item["driveway_width"]),
            entry_road_ids=entry_roads,
            exit_road_ids=exit_roads,
        ))

    if sum(lot.capacity for lot in lots) != int(data["parking"]["total_capacity"]):
        raise ValueError("Parking capacity does not match the scenario total")

    gates = []
    seen_gate_ids = set()

    for item in data["gates"]:
        gate_id = str(item["id"])
        node_id = str(item["node_id"])

        if gate_id in seen_gate_ids:
            raise ValueError(f"Duplicate gate ID: {gate_id}")
        seen_gate_ids.add(gate_id)

        if node_id not in nodes:
            raise ValueError(f"Gate {gate_id} references unknown node {node_id}")

        gates.append(ScenarioGate(
            gate_id=gate_id,
            node_id=node_id,
            position=_point(item["position"], "gate position"),
            entry_enabled=bool(item["entry_enabled"]),
            exit_enabled=bool(item["exit_enabled"]),
        ))

    if not any(g.entry_enabled for g in gates):
        raise ValueError("Scenario has no enabled entry gate")
    if not any(g.exit_enabled for g in gates):
        raise ValueError("Scenario has no enabled exit gate")

    profiles = {}
    for name, item in data["demand_profiles"].items():
        arrivals = []

        for arrival in item["arrivals"]:
            gate_node = str(arrival["gate_node"])
            if gate_node not in nodes:
                raise ValueError(
                    f"Demand profile {name} references unknown gate node {gate_node}"
                )

            if not any(
                gate.node_id == gate_node and gate.entry_enabled
                for gate in gates
            ):
                raise ValueError(
                    f"Demand profile {name} uses a node without an enabled entry gate: "
                    f"{gate_node}"
                )

            arrival_tick = int(arrival["arrival_tick"])
            dwell = int(arrival["dwell_ticks_after_parking"])
            if arrival_tick < 0 or dwell < 0:
                raise ValueError(f"Profile {name} contains negative timing")

            arrivals.append(ScenarioArrival(
                vehicle_id=str(arrival["vehicle_id"]),
                arrival_tick=arrival_tick,
                gate_node=gate_node,
                dwell_ticks_after_parking=dwell,
            ))

        if len(arrivals) != int(item["arrival_count"]):
            raise ValueError(f"Arrival count mismatch in profile {name}")

        if len({a.vehicle_id for a in arrivals}) != len(arrivals):
            raise ValueError(f"Duplicate vehicle IDs in profile {name}")

        if any(
            first.arrival_tick > second.arrival_tick
            for first, second in zip(arrivals, arrivals[1:])
        ):
            raise ValueError(f"Arrivals in profile {name} are not time ordered")

        profiles[name] = ScenarioDemandProfile(
            name=name,
            arrival_window_ticks=int(item["arrival_window_ticks"]),
            demand_to_capacity_ratio=float(item["demand_to_capacity_ratio"]),
            arrivals=tuple(arrivals),
        )

    return CityScenario(
        scenario_id=str(data["scenario_id"]),
        seed=int(data["seed"]),
        bounds=bounds,
        network=network,
        terrain_regions=tuple(terrain_regions),
        parking_lots=tuple(lots),
        gates=tuple(gates),
        demand_profiles=profiles,
    )
