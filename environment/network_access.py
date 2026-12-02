"""Direction-aware routes between SUMO roads, parking lots and slots."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from environment.city_scenario import CityScenario, ScenarioGate
from environment.network_navigation import NetworkNavigationPlanner
from environment.network_parking import NetworkParkingLot
from environment.parking_slot import ParkingSlot


Point2D = tuple[float, float]


@dataclass(frozen=True)
class NetworkAccessRoute:
    vehicle_id: str
    lot_id: str
    slot_id: str
    direction: str
    origin_node: str
    destination_node: str
    points: tuple[Point2D, ...]
    network_edge_ids: tuple[str, ...]
    network_distance: float
    driveway_distance: float
    driveway_entry_distance: float
    driveway_exit_distance: float
    driveway_width: float
    slot_access_distance: float
    total_distance: float


class NetworkAccessPlanner:
    """Compose legal road routes with lot driveways and slot access."""

    def __init__(
        self,
        scenario: CityScenario,
        lots: dict[str, NetworkParkingLot],
        junction_connector_limit: float = 35.0,
    ):
        if junction_connector_limit <= 0:
            raise ValueError("junction_connector_limit must be positive")

        self.scenario = scenario
        self.network = scenario.network
        self.navigation = NetworkNavigationPlanner(self.network)
        self.lots = lots
        self.junction_connector_limit = junction_connector_limit

    @staticmethod
    def _distance(a: Point2D, b: Point2D) -> float:
        return hypot(a[0] - b[0], a[1] - b[1])

    @classmethod
    def _length(cls, points: list[Point2D] | tuple[Point2D, ...]) -> float:
        return sum(
            cls._distance(a, b)
            for a, b in zip(points, points[1:])
        )

    @staticmethod
    def _append(points: list[Point2D], point: Point2D) -> None:
        point = (float(point[0]), float(point[1]))
        if not points or NetworkAccessPlanner._distance(points[-1], point) > 0.01:
            points.append(point)

    def _gate(self, gate: ScenarioGate, direction: str) -> None:
        if direction == "inbound" and not gate.entry_enabled:
            raise ValueError(f"Gate {gate.gate_id} does not permit entry")
        if direction == "outbound" and not gate.exit_enabled:
            raise ValueError(f"Gate {gate.gate_id} does not permit exit")

    def _lot(self, lot_id: str) -> NetworkParkingLot:
        try:
            return self.lots[lot_id]
        except KeyError:
            raise KeyError(f"Unknown parking lot: {lot_id}") from None

    def _slot(self, lot: NetworkParkingLot, slot_id: str) -> ParkingSlot:
        return lot.get_slot(slot_id)

    def _junction_position(self, node_id: str) -> Point2D:
        node = self.network.nodes[node_id]
        return (float(node.position[0]), float(node.position[1]))

    def _connect_to_junction(
        self,
        points: list[Point2D],
        node_id: str,
        *,
        append: bool,
    ) -> float:
        """Connect a lane endpoint to the junction's access point."""
        junction = self._junction_position(node_id)

        if not points:
            if append:
                points.append(junction)
            return 0.0

        endpoint = points[-1] if append else points[0]
        gap = self._distance(endpoint, junction)

        if gap > self.junction_connector_limit:
            raise ValueError(
                f"Road/junction gap at {node_id} is {gap:.2f}m; "
                f"limit is {self.junction_connector_limit:.2f}m"
            )

        if append:
            self._append(points, junction)
        else:
            if gap > 0.01:
                points.insert(0, junction)

        return gap

    def inbound(
        self,
        vehicle_id: str,
        gate: ScenarioGate,
        lot_id: str,
        slot_id: str,
    ) -> NetworkAccessRoute:
        self._gate(gate, "inbound")
        lot = self._lot(lot_id)
        slot = self._slot(lot, slot_id)

        road_route = self.navigation.route(gate.node_id, lot.access_node)
        if road_route is None:
            raise ValueError(
                f"No inbound road route from {gate.node_id} "
                f"to lot {lot_id}"
            )

        if road_route.edge_ids:
            final_edge = road_route.edge_ids[-1]
            if final_edge not in lot.entry_road_ids:
                raise ValueError(
                    f"Inbound route reaches {lot.access_node} through "
                    f"{final_edge}, not an authorized entry road for {lot_id}"
                )

        points: list[Point2D] = []
        for point in road_route.points:
            self._append(points, point)

        # Include the perimeter gate-to-lane connector as real route geometry.
        gate_position = self._junction_position(gate.node_id)
        if points:
            gate_gap = self._distance(gate_position, points[0])
            if gate_gap > self.junction_connector_limit:
                raise ValueError(
                    f"Gate/lane gap at {gate.node_id} is {gate_gap:.2f}m"
                )
            if gate_gap > 0.01:
                points.insert(0, gate_position)
        else:
            gate_gap = 0.0
            points.append(gate_position)

        junction_gap = self._connect_to_junction(
            points, lot.access_node, append=True
        )

        driveway_start = len(points)
        driveway_entry_distance = self._length(points)
        for point in lot.driveway:
            self._append(points, point)
        driveway_distance = self._length(points[driveway_start - 1:])
        driveway_exit_distance = (
            driveway_entry_distance + driveway_distance
        )

        access_point = lot.access_point
        slot_point = slot.position
        slot_access_distance = self._distance(access_point, slot_point)
        self._append(points, slot_point)

        # Inbound traffic owns the complete lot access path, including the
        # access-point-to-slot connector. The reservation is released by the
        # parking lifecycle once the vehicle has reached and occupied its slot.
        total_distance = self._length(points)
        driveway_exit_distance = total_distance

        return NetworkAccessRoute(
            vehicle_id=vehicle_id,
            lot_id=lot_id,
            slot_id=slot_id,
            direction="inbound",
            origin_node=gate.node_id,
            destination_node=lot.access_node,
            points=tuple(points),
            network_edge_ids=tuple(road_route.edge_ids),
            network_distance=road_route.distance + gate_gap + junction_gap,
            driveway_distance=driveway_distance,
            driveway_entry_distance=driveway_entry_distance,
            driveway_exit_distance=driveway_exit_distance,
            driveway_width=float(lot.driveway_width),
            slot_access_distance=slot_access_distance,
            total_distance=total_distance,
        )

    def outbound(
        self,
        vehicle_id: str,
        lot_id: str,
        slot_id: str,
        gate: ScenarioGate,
    ) -> NetworkAccessRoute:
        self._gate(gate, "outbound")
        lot = self._lot(lot_id)
        slot = self._slot(lot, slot_id)

        road_route = self.navigation.route(lot.access_node, gate.node_id)
        if road_route is None:
            raise ValueError(
                f"No outbound road route from lot {lot_id} "
                f"to gate {gate.node_id}"
            )

        if road_route.edge_ids:
            first_edge = road_route.edge_ids[0]
            if first_edge not in lot.exit_road_ids:
                raise ValueError(
                    f"Outbound route leaves {lot.access_node} through "
                    f"{first_edge}, not an authorized exit road for {lot_id}"
                )

        points: list[Point2D] = []
        self._append(points, slot.position)
        self._append(points, lot.access_point)

        # The slot-to-access-point connector is part of the shared lot
        # approach. Outbound vehicles must obtain the resource before moving.
        slot_access_distance = self._distance(
            slot.position, lot.access_point
        )
        driveway_entry_distance = 0.0

        driveway_start = len(points) - 1
        for point in reversed(lot.driveway[:-1]):
            self._append(points, point)
        driveway_distance = self._length(points[driveway_start:])
        driveway_exit_distance = slot_access_distance + driveway_distance

        junction_gap = self._connect_to_junction(
            points, lot.access_node, append=True
        )

        road_start = len(points)
        for point in road_route.points:
            self._append(points, point)

        # Validate the first lane endpoint against the junction center.
        if road_route.points:
            first_lane_point = road_route.points[0]
            gap = self._distance(
                self._junction_position(lot.access_node),
                first_lane_point,
            )
            if gap > self.junction_connector_limit:
                raise ValueError(
                    f"Outbound road/junction gap at {lot.access_node} "
                    f"is {gap:.2f}m"
                )

        # End the physical route at the perimeter gate node, not at the
        # nearest lane-shape endpoint.
        gate_position = self._junction_position(gate.node_id)
        if points:
            gate_gap = self._distance(points[-1], gate_position)
            if gate_gap > self.junction_connector_limit:
                raise ValueError(
                    f"Lane/gate gap at {gate.node_id} is {gate_gap:.2f}m"
                )
            self._append(points, gate_position)
        else:
            gate_gap = 0.0
            points.append(gate_position)

        return NetworkAccessRoute(
            vehicle_id=vehicle_id,
            lot_id=lot_id,
            slot_id=slot_id,
            direction="outbound",
            origin_node=lot.access_node,
            destination_node=gate.node_id,
            points=tuple(points),
            network_edge_ids=tuple(road_route.edge_ids),
            network_distance=road_route.distance + junction_gap + gate_gap,
            driveway_distance=driveway_distance,
            driveway_entry_distance=driveway_entry_distance,
            driveway_exit_distance=driveway_exit_distance,
            driveway_width=float(lot.driveway_width),
            slot_access_distance=slot_access_distance,
            total_distance=self._length(points),
        )
