"""Geometry-derived conflict zones for roundabout junction movements."""

from dataclasses import dataclass
from math import floor, hypot
from typing import FrozenSet, List, Tuple

from environment.navigation import NavigationPlanner
from environment.parking_grid import Node, ParkingGrid


Position = Tuple[float, float]


@dataclass(frozen=True)
class JunctionMovement:
    intersection: Node
    incoming: Node
    outgoing: Node
    approach: str
    departure: str
    movement_id: str
    path: Tuple[Position, ...]
    conflict_zones: FrozenSet[str]


class JunctionConflictMapper:
    """Derive movement conflict zones from actual navigation geometry.

    The mapper rasterizes the vehicle-clearance envelope around each
    planned path. Shared cells indicate potentially conflicting movements.

    This is intentionally conservative. Physical trajectory collision
    checking remains authoritative during actual vehicle movement.
    """

    def __init__(
        self,
        grid: ParkingGrid,
        vehicle_radius: float = 3.0,
        cell_size: float = 6.0,
    ):
        if vehicle_radius <= 0:
            raise ValueError("vehicle_radius must be positive")
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")

        self.grid = grid
        self.planner = NavigationPlanner(grid)
        self.vehicle_radius = float(vehicle_radius)
        self.cell_size = float(cell_size)

    @staticmethod
    def _direction(node: Node, other: Node) -> str:
        dr = other[0] - node[0]
        dc = other[1] - node[1]

        if dr < 0:
            return "N"
        if dr > 0:
            return "S"
        if dc < 0:
            return "W"
        if dc > 0:
            return "E"

        raise ValueError("A movement cannot start and end at the same node")

    @staticmethod
    def _distance_to_segment(
        point: Position,
        start: Position,
        end: Position,
    ) -> float:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length_squared = dx * dx + dy * dy

        if length_squared <= 1e-12:
            return hypot(point[0] - start[0], point[1] - start[1])

        t = (
            (point[0] - start[0]) * dx
            + (point[1] - start[1]) * dy
        ) / length_squared
        t = max(0.0, min(1.0, t))

        projection = (
            start[0] + t * dx,
            start[1] + t * dy,
        )
        return hypot(
            point[0] - projection[0],
            point[1] - projection[1],
        )

    def _zones_for_path(
        self,
        intersection: Node,
        path: Tuple[Position, ...],
    ) -> FrozenSet[str]:
        center = self.grid.intersections[intersection]
        half_diagonal = self.cell_size * (2.0 ** 0.5) / 2.0
        clearance = self.vehicle_radius + half_diagonal

        zones = set()

        if len(path) < 2:
            return frozenset()

        for start, end in zip(path, path[1:]):
            min_x = min(start[0], end[0]) - clearance
            max_x = max(start[0], end[0]) + clearance
            min_y = min(start[1], end[1]) - clearance
            max_y = max(start[1], end[1]) + clearance

            min_i = floor((min_x - center[0]) / self.cell_size)
            max_i = floor((max_x - center[0]) / self.cell_size)
            min_j = floor((min_y - center[1]) / self.cell_size)
            max_j = floor((max_y - center[1]) / self.cell_size)

            for i in range(min_i, max_i + 1):
                for j in range(min_j, max_j + 1):
                    cell_center = (
                        center[0] + (i + 0.5) * self.cell_size,
                        center[1] + (j + 0.5) * self.cell_size,
                    )

                    if self._distance_to_segment(
                        cell_center, start, end
                    ) <= clearance:
                        zones.add(
                            f"J{intersection[0]}_{intersection[1]}:"
                            f"C{i}:{j}"
                        )

        return frozenset(zones)

    def build_movement(
        self,
        intersection: Node,
        incoming: Node,
        outgoing: Node,
    ) -> JunctionMovement:
        """Build one directed movement through a real roundabout."""

        neighbors = self.grid.get_neighbors(intersection)

        if incoming not in neighbors:
            raise ValueError(
                f"{incoming} is not connected to {intersection}"
            )
        if outgoing not in neighbors:
            raise ValueError(
                f"{outgoing} is not connected to {intersection}"
            )

        path = tuple(
            self.planner._junction_transition(
                intersection,
                incoming,
                outgoing,
            )
        )

        if len(path) < 2:
            raise ValueError("Junction movement produced an invalid path")

        approach = self._direction(intersection, incoming)
        departure = self._direction(intersection, outgoing)

        return JunctionMovement(
            intersection=intersection,
            incoming=incoming,
            outgoing=outgoing,
            approach=approach,
            departure=departure,
            movement_id=f"{approach}->{departure}",
            path=path,
            conflict_zones=self._zones_for_path(intersection, path),
        )

    def movements_at(self, intersection: Node) -> List[JunctionMovement]:
        """Build every possible incoming-to-outgoing movement at a junction."""

        neighbors = self.grid.get_neighbors(intersection)

        return [
            self.build_movement(intersection, incoming, outgoing)
            for incoming in neighbors
            for outgoing in neighbors
        ]

    @staticmethod
    def movements_conflict(
        first: JunctionMovement,
        second: JunctionMovement,
    ) -> bool:
        if first.intersection != second.intersection:
            return False

        return bool(first.conflict_zones & second.conflict_zones)
