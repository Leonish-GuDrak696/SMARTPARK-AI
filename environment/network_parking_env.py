"""SUMO-native parking lifecycle built on the tested network movement runtime.

This environment is intentionally separate from the legacy grid ParkingEnvironment.
It owns admission, slot reservation, inbound travel, parking dwell, outbound travel,
and physical-departure slot release.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from environment.city_scenario import (
    CityScenario,
    ScenarioArrival,
    ScenarioGate,
    load_city_scenario,
)
from environment.network_access import NetworkAccessPlanner, NetworkAccessRoute
from environment.network_junction_conflicts import NetworkJunctionConflictMapper
from environment.network_movement import NetworkMovementIndex
from environment.network_movement_runtime import (
    NetworkMovementRuntime,
    NetworkVehicleStatus,
)
from environment.network_navigation import NetworkNavigationPlanner, NetworkRoute
from environment.network_parking import NetworkParkingLot
from environment.network_traffic_controller import NetworkTrafficController
from environment.parking_slot import SlotStatus
from environment.terrain import TerrainMap, TerrainRegion


def _terrain_map_from_scenario(scenario: CityScenario) -> TerrainMap:
    """Build runtime collision terrain from the scenario's territory polygons."""
    min_x, min_y, max_x, max_y = scenario.bounds

    # SUMO gate junctions and road approaches can extend beyond the nominal
    # territory rectangle. Keep that road apron traversable while preserving
    # the original terrain polygon coordinates.
    road_margin = 50.0
    terrain_origin_x = min_x - road_margin
    terrain_origin_y = min_y - road_margin

    regions = tuple(
        TerrainRegion(
            region_id=str(item["id"]),
            terrain_type=str(item["type"]),
            vertices=tuple(
                (float(point[0]), float(point[1]))
                for point in item["polygon"]
            ),
        )
        for item in scenario.terrain_regions
    )
    return TerrainMap(
        width=float(max_x - min_x + 2 * road_margin),
        height=float(max_y - min_y + 2 * road_margin),
        regions=regions,
        origin_x=float(terrain_origin_x),
        origin_y=float(terrain_origin_y),
    )


class NetworkParkingStatus(str, Enum):
    QUEUED = "queued"
    INBOUND = "inbound"
    PARKED = "parked"
    OUTBOUND = "outbound"
    DEPARTED = "departed"
    REJECTED = "rejected"


@dataclass
class NetworkParkingVehicle:
    vehicle_id: str
    arrival: ScenarioArrival
    status: NetworkParkingStatus = NetworkParkingStatus.QUEUED
    lot_id: str | None = None
    slot_id: str | None = None
    entry_gate_id: str | None = None
    exit_gate_id: str | None = None
    admitted_tick: int | None = None
    parked_tick: int | None = None
    departed_tick: int | None = None
    distance_travelled: float = 0.0
    runtime_distance_accounted: float = 0.0
    blocked_ticks: int = 0
    waiting_ticks: int = 0
    rejection_reason: str | None = None


@dataclass(frozen=True)
class NetworkParkingStep:
    tick: int
    arrivals: tuple[str, ...]
    admitted: tuple[str, ...]
    parked: tuple[str, ...]
    departed: tuple[str, ...]
    queued: tuple[str, ...]
    rejected: tuple[str, ...]
    movement: object


class NetworkParkingEnvironment:
    """Complete parking lifecycle over a SUMO road network.

    ``lot_selector`` is an optional allocation-policy hook. It receives
    ``(arrival, candidates)`` where candidates are dictionaries containing
    ``lot_id``, ``slot_id``, and ``route_distance``. It must return a candidate
    lot_id or None. The default policy chooses the shortest feasible route.
    PPO is deliberately not hard-wired here: its observation/action adapter
    should be added after this lifecycle is validated.
    """

    def __init__(
        self,
        scenario: CityScenario | str,
        *,
        demand_profile: str = "normal",
        arrivals: tuple[ScenarioArrival, ...] | list[ScenarioArrival] | None = None,
        terrain: TerrainMap | None = None,
        traffic_controller: NetworkTrafficController | None = None,
        lot_selector: Callable | None = None,
        full_policy: str = "queue",
        vehicle_length: float = 4.5,
        vehicle_width: float = 1.9,
        vehicle_speed: float = 10.0,
        movement_request_distance: float = 25.0,
        movement_safety_gap: float = 1.0,
        movement_substep_distance: float = 1.0,
    ):
        if isinstance(scenario, (str, bytes)):
            scenario = load_city_scenario(scenario)
        if full_policy not in {"queue", "reject"}:
            raise ValueError("full_policy must be 'queue' or 'reject'")
        if min(vehicle_length, vehicle_width, vehicle_speed) <= 0:
            raise ValueError("Vehicle dimensions and speed must be positive")

        self.scenario = scenario
        self.demand_profile = demand_profile
        selected_arrivals = (
            tuple(arrivals)
            if arrivals is not None
            else scenario.get_demand_profile(demand_profile).arrivals
        )
        self.arrivals = tuple(sorted(
            selected_arrivals,
            key=lambda item: (item.arrival_tick, item.vehicle_id),
        ))
        if len({item.vehicle_id for item in self.arrivals}) != len(self.arrivals):
            raise ValueError("Arrival vehicle IDs must be unique")
        if any(item.arrival_tick < 0 or item.dwell_ticks_after_parking < 0 for item in self.arrivals):
            raise ValueError("Arrival and dwell ticks cannot be negative")

        self.tick = 0
        self.full_policy = full_policy
        self.lot_selector = lot_selector
        self.vehicle_length = float(vehicle_length)
        self.vehicle_width = float(vehicle_width)
        self.vehicle_speed = float(vehicle_speed)
        self.lots = {
            item.lot_id: NetworkParkingLot.from_scenario(item)
            for item in scenario.parking_lots
        }
        self.mapper = NetworkJunctionConflictMapper(scenario.network)
        self.movement_index = NetworkMovementIndex(scenario.network, self.mapper)
        self.traffic_controller = traffic_controller or NetworkTrafficController()
        self.terrain = terrain if terrain is not None else _terrain_map_from_scenario(scenario)
        self.movement_runtime = NetworkMovementRuntime(
            self.movement_index,
            self.traffic_controller,
            self.terrain,
            request_distance=movement_request_distance,
            safety_gap=movement_safety_gap,
            substep_distance=movement_substep_distance,
        )
        self.access_planner = NetworkAccessPlanner(scenario, self.lots)
        self.navigation = NetworkNavigationPlanner(scenario.network)

        self.vehicles: dict[str, NetworkParkingVehicle] = {}
        self.queue: list[str] = []
        self._arrival_cursor = 0
        self._arrival_ids = {item.vehicle_id for item in self.arrivals}
        self._gate_by_node: dict[str, tuple[ScenarioGate, ...]] = {}
        for gate in scenario.gates:
            self._gate_by_node.setdefault(gate.node_id, ())
            self._gate_by_node[gate.node_id] += (gate,)

        self._runtime_to_parking: dict[str, str] = {}
        self._pending_admitted: list[str] = []
        self._pending_parked: list[str] = []
        self._pending_departed: list[str] = []
        self._pending_rejected: list[str] = []

    @staticmethod
    def _as_network_route(access: NetworkAccessRoute, road_route) -> NetworkRoute:
        """Attach legal SUMO connection metadata to the complete access geometry."""
        return NetworkRoute(
            origin=access.origin_node,
            destination=access.destination_node,
            edge_ids=tuple(road_route.edge_ids),
            points=tuple(access.points),
            connections=tuple(road_route.connections),
            distance=float(access.total_distance),
            driveway_resource_id=access.lot_id,
            driveway_direction=access.direction,
            driveway_entry_distance=float(access.driveway_entry_distance),
            driveway_exit_distance=float(access.driveway_exit_distance),
            driveway_width=float(access.driveway_width),
        )

    def _entry_gate(self, arrival: ScenarioArrival) -> ScenarioGate | None:
        options = [
            gate for gate in self._gate_by_node.get(arrival.gate_node, ())
            if gate.entry_enabled
        ]
        return options[0] if options else None

    def _candidate_allocations(self, arrival: ScenarioArrival) -> list[dict]:
        gate = self._entry_gate(arrival)
        if gate is None:
            return []

        candidates = []
        for lot_id, lot in self.lots.items():
            slot = lot.find_available_slot()
            if slot is None:
                continue
            try:
                access = self.access_planner.inbound(
                    arrival.vehicle_id, gate, lot_id, slot.slot_id
                )
                road = self.navigation.route(gate.node_id, lot.access_node)
                if road is None:
                    continue
                route = self._as_network_route(access, road)
                # Validate route-to-movement geometry before committing a slot.
                from environment.network_movement import movement_intervals_for_route
                movement_intervals_for_route(route, self.movement_index)
            except (KeyError, ValueError):
                continue
            candidates.append({
                "lot_id": lot_id,
                "slot_id": slot.slot_id,
                "route_distance": route.distance,
                "route": route,
                "gate": gate,
            })
        return candidates

    def _choose_candidate(self, arrival: ScenarioArrival, candidates: list[dict]) -> dict | None:
        if not candidates:
            return None
        if self.lot_selector is None:
            return min(candidates, key=lambda item: (
                item["route_distance"], item["lot_id"], item["slot_id"]
            ))
        chosen = self.lot_selector(arrival, [
            {key: item[key] for key in ("lot_id", "slot_id", "route_distance")}
            for item in candidates
        ])
        if chosen is None:
            return None
        for item in candidates:
            if item["lot_id"] == chosen:
                return item
        raise ValueError(f"lot_selector returned unavailable lot: {chosen!r}")

    def _admit_one(self, vehicle: NetworkParkingVehicle) -> bool:
        gate = self._entry_gate(vehicle.arrival)
        if gate is None:
            vehicle.status = NetworkParkingStatus.REJECTED
            vehicle.rejection_reason = (
                f"No entry-enabled gate at node {vehicle.arrival.gate_node}"
            )
            self._pending_rejected.append(vehicle.vehicle_id)
            return False

        candidates = self._candidate_allocations(vehicle.arrival)
        if not candidates:
            if self.full_policy == "reject":
                vehicle.status = NetworkParkingStatus.REJECTED
                vehicle.rejection_reason = "No feasible available parking slot"
                self._pending_rejected.append(vehicle.vehicle_id)
            return False

        safe_candidates = [
            item for item in candidates
            if self.movement_runtime.can_add_vehicle(
                vehicle.vehicle_id,
                item["route"],
                length=self.vehicle_length,
                width=self.vehicle_width,
            )
        ]
        # A temporarily occupied spawn point is not a full facility.
        # Keep this arrival queued so it can retry on a later tick.
        if not safe_candidates:
            return False

        candidate = self._choose_candidate(vehicle.arrival, safe_candidates)
        if candidate is None:
            if self.full_policy == "reject":
                vehicle.status = NetworkParkingStatus.REJECTED
                vehicle.rejection_reason = "No feasible available parking slot"
                self._pending_rejected.append(vehicle.vehicle_id)
            return False

        lot = self.lots[candidate["lot_id"]]
        slot = lot.get_slot(candidate["slot_id"])
        if not slot.reserve(vehicle.vehicle_id):
            # A defensive guard if an external allocator modified the lot.
            return False

        try:
            runtime_vehicle = self.movement_runtime.add_vehicle(
                vehicle.vehicle_id,
                candidate["route"],
                length=self.vehicle_length,
                width=self.vehicle_width,
                max_speed=self.vehicle_speed,
            )
        except Exception:
            slot.release(vehicle.vehicle_id)
            raise

        vehicle.status = NetworkParkingStatus.INBOUND
        vehicle.lot_id = lot.lot_id
        vehicle.slot_id = slot.slot_id
        vehicle.entry_gate_id = gate.gate_id
        vehicle.admitted_tick = self.tick
        self._runtime_to_parking[runtime_vehicle.vehicle_id] = vehicle.vehicle_id
        self._pending_admitted.append(vehicle.vehicle_id)
        return True

    def _process_arrivals(self) -> tuple[str, ...]:
        arrived = []
        while (
            self._arrival_cursor < len(self.arrivals)
            and self.arrivals[self._arrival_cursor].arrival_tick <= self.tick
        ):
            arrival = self.arrivals[self._arrival_cursor]
            self._arrival_cursor += 1
            vehicle = NetworkParkingVehicle(arrival.vehicle_id, arrival)
            self.vehicles[arrival.vehicle_id] = vehicle
            arrived.append(arrival.vehicle_id)
            self.queue.append(arrival.vehicle_id)
        return tuple(arrived)

    def _dispatch_queue(self) -> None:
        # Admit at most one new vehicle per tick. This prevents multiple vehicles
        # being placed on the same gate coordinate in a single simulation instant.
        if not self.queue:
            return
        vehicle_id = self.queue[0]
        vehicle = self.vehicles[vehicle_id]
        admitted = self._admit_one(vehicle)
        if admitted or vehicle.status == NetworkParkingStatus.REJECTED:
            self.queue.pop(0)

    def _mark_parked(self, vehicle: NetworkParkingVehicle) -> None:
        lot = self.lots[vehicle.lot_id]
        slot = lot.get_slot(vehicle.slot_id)
        if slot.vehicle_id != vehicle.vehicle_id or slot.status != SlotStatus.RESERVED:
            raise RuntimeError("Parking slot ownership changed before parking completion")
        slot.status = SlotStatus.OCCUPIED
        vehicle.status = NetworkParkingStatus.PARKED
        vehicle.parked_tick = self.tick
        self._pending_parked.append(vehicle.vehicle_id)

        # The inbound reservation covers the complete slot approach. Release
        # it only after the vehicle has physically reached its assigned slot.
        self.movement_runtime.driveway_controller.release(vehicle.vehicle_id)
        self.movement_runtime.remove_vehicle(vehicle.vehicle_id)
        self._runtime_to_parking.pop(vehicle.vehicle_id, None)

    def _outbound_candidate(self, vehicle: NetworkParkingVehicle) -> tuple[ScenarioGate, NetworkRoute] | None:
        options = []
        for gate in self.scenario.gates:
            if not gate.exit_enabled:
                continue
            try:
                access = self.access_planner.outbound(
                    vehicle.vehicle_id, vehicle.lot_id, vehicle.slot_id, gate
                )
                road = self.navigation.route(
                    self.scenario.get_lot(vehicle.lot_id).access_node,
                    gate.node_id,
                )
                if road is None:
                    continue
                route = self._as_network_route(access, road)
                from environment.network_movement import movement_intervals_for_route
                movement_intervals_for_route(route, self.movement_index)
            except (KeyError, ValueError):
                continue
            if not self.movement_runtime.can_add_vehicle(
                vehicle.vehicle_id,
                route,
                length=self.vehicle_length,
                width=self.vehicle_width,
            ):
                continue
            options.append((route.distance, gate.gate_id, gate, route))
        if not options:
            return None
        _, _, gate, route = min(options, key=lambda item: (item[0], item[1]))
        return gate, route

    def _start_departures(self) -> None:
        for vehicle in sorted(self.vehicles.values(), key=lambda item: item.vehicle_id):
            if vehicle.status != NetworkParkingStatus.PARKED:
                continue
            if vehicle.parked_tick is None:
                raise RuntimeError("Parked vehicle is missing parked_tick")
            if self.tick - vehicle.parked_tick < vehicle.arrival.dwell_ticks_after_parking:
                continue

            candidate = self._outbound_candidate(vehicle)
            if candidate is None:
                # Keep the slot occupied; never release it without a valid exit route.
                continue
            gate, route = candidate
            self.movement_runtime.add_vehicle(
                vehicle.vehicle_id,
                route,
                length=self.vehicle_length,
                width=self.vehicle_width,
                max_speed=self.vehicle_speed,
            )
            vehicle.status = NetworkParkingStatus.OUTBOUND
            vehicle.exit_gate_id = gate.gate_id
            vehicle.runtime_distance_accounted = 0.0
            self._runtime_to_parking[vehicle.vehicle_id] = vehicle.vehicle_id

    def _process_movement_completions(self) -> None:
        for vehicle in sorted(self.vehicles.values(), key=lambda item: item.vehicle_id):
            if vehicle.status not in (NetworkParkingStatus.INBOUND, NetworkParkingStatus.OUTBOUND):
                continue
            runtime_vehicle = self.movement_runtime.vehicles.get(vehicle.vehicle_id)
            if runtime_vehicle is None:
                continue
            current_distance = runtime_vehicle.travelled_distance
            vehicle.distance_travelled += max(
                0.0, current_distance - vehicle.runtime_distance_accounted
            )
            vehicle.runtime_distance_accounted = current_distance
            if not runtime_vehicle.finished:
                if runtime_vehicle.status in (
                    NetworkVehicleStatus.BLOCKED_BY_TERRAIN,
                    NetworkVehicleStatus.BLOCKED_BY_VEHICLE,
                ):
                    vehicle.blocked_ticks += 1
                elif runtime_vehicle.status in (
                    NetworkVehicleStatus.WAITING_FOR_JUNCTION,
                    NetworkVehicleStatus.WAITING_FOR_DRIVEWAY,
                ):
                    vehicle.waiting_ticks += 1
                continue

            if vehicle.status == NetworkParkingStatus.INBOUND:
                self._mark_parked(vehicle)
            else:
                # Reaching the exit gate is the only event that frees the slot.
                lot = self.lots[vehicle.lot_id]
                if not lot.release_vehicle(vehicle.vehicle_id):
                    raise RuntimeError(
                        f"Could not release slot for departed vehicle {vehicle.vehicle_id}"
                    )
                self.movement_runtime.remove_vehicle(vehicle.vehicle_id)
                self._runtime_to_parking.pop(vehicle.vehicle_id, None)
                vehicle.status = NetworkParkingStatus.DEPARTED
                vehicle.departed_tick = self.tick
                self._pending_departed.append(vehicle.vehicle_id)

    def step(self, dt: float = 1.0) -> NetworkParkingStep:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.tick += 1
        arrived = self._process_arrivals()
        self._dispatch_queue()
        self._start_departures()
        movement = self.movement_runtime.step(dt=dt)
        self._process_movement_completions()

        result = NetworkParkingStep(
            tick=self.tick,
            arrivals=arrived,
            admitted=tuple(self._pending_admitted),
            parked=tuple(self._pending_parked),
            departed=tuple(self._pending_departed),
            queued=tuple(self.queue),
            rejected=tuple(self._pending_rejected),
            movement=movement,
        )
        self._pending_admitted.clear()
        self._pending_parked.clear()
        self._pending_departed.clear()
        self._pending_rejected.clear()
        self.validate()
        return result

    def run(self, max_ticks: int, dt: float = 1.0) -> tuple[NetworkParkingStep, ...]:
        if max_ticks < 0:
            raise ValueError("max_ticks cannot be negative")
        history = []
        for _ in range(max_ticks):
            history.append(self.step(dt=dt))
            if (
                self._arrival_cursor >= len(self.arrivals)
                and not self.queue
                and all(
                    vehicle.status in (
                        NetworkParkingStatus.DEPARTED,
                        NetworkParkingStatus.REJECTED,
                    )
                    for vehicle in self.vehicles.values()
                )
            ):
                break
        return tuple(history)

    @property
    def total_capacity(self) -> int:
        return sum(lot.capacity for lot in self.lots.values())

    @property
    def total_available_slots(self) -> int:
        return sum(lot.available_slots for lot in self.lots.values())

    @property
    def total_reserved_slots(self) -> int:
        return sum(lot.reserved_slots for lot in self.lots.values())

    @property
    def total_occupied_slots(self) -> int:
        return sum(lot.occupied_slots for lot in self.lots.values())

    def summary(self) -> dict:
        counts = {
            status.value: sum(v.status == status for v in self.vehicles.values())
            for status in NetworkParkingStatus
        }
        return {
            "scenario_id": self.scenario.scenario_id,
            "tick": self.tick,
            "vehicles": len(self.vehicles),
            "capacity": self.total_capacity,
            "available_slots": self.total_available_slots,
            "reserved_slots": self.total_reserved_slots,
            "occupied_slots": self.total_occupied_slots,
            "status_counts": counts,
            "queued": len(self.queue),
            "traffic_reservations": len(self.traffic_controller.active_reservations()),
        }

    def validate(self) -> None:
        owners = []
        for lot in self.lots.values():
            report = lot.validate()
            if not all((
                report["unique_slot_ids"],
                report["unique_vehicle_owners"],
                report["all_slots_inside_footprint"],
            )):
                raise AssertionError(f"Parking lot invariant failed: {lot.lot_id}")
            owners.extend(
                slot.vehicle_id for slot in lot.slots
                if slot.status != SlotStatus.AVAILABLE
            )
        if len(owners) != len(set(owners)):
            raise AssertionError("A vehicle owns more than one parking slot")

        for vehicle in self.vehicles.values():
            if vehicle.status in (
                NetworkParkingStatus.INBOUND,
                NetworkParkingStatus.PARKED,
                NetworkParkingStatus.OUTBOUND,
            ):
                if vehicle.lot_id is None or vehicle.slot_id is None:
                    raise AssertionError("Admitted vehicle has no slot assignment")
                slot = self.lots[vehicle.lot_id].get_slot(vehicle.slot_id)
                if slot.vehicle_id != vehicle.vehicle_id:
                    raise AssertionError("Vehicle/slot ownership mismatch")
                if vehicle.status == NetworkParkingStatus.PARKED and slot.status != SlotStatus.OCCUPIED:
                    raise AssertionError("Parked vehicle must own an occupied slot")
                if vehicle.status in (NetworkParkingStatus.INBOUND, NetworkParkingStatus.OUTBOUND) and slot.status == SlotStatus.AVAILABLE:
                    raise AssertionError("Moving vehicle must retain its slot reservation")
        self.movement_runtime.validate()
