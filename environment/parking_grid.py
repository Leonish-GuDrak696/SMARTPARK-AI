"""A connected grid-based city road network.

Intersections are graph nodes. Street sections connecting adjacent
intersections are graph edges.
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from environment.intersection import RoundaboutGeometry


Node = Tuple[int, int]
Edge = Tuple[Node, Node]


@dataclass(frozen=True)
class DirectedLane:
    """Physical lane geometry for one direction along a road section."""

    road_section_id: str
    start_node: Node
    end_node: Node
    start_position: Tuple[float, float]
    end_position: Tuple[float, float]


@dataclass(frozen=True)
class RoadSection:
    section_id: str
    start: Node
    end: Node
    start_position: Tuple[float, float]
    end_position: Tuple[float, float]

    @property
    def midpoint(self) -> Tuple[float, float]:
        return (
            (self.start_position[0] + self.end_position[0]) / 2,
            (self.start_position[1] + self.end_position[1]) / 2,
        )

    @property
    def orientation(self) -> str:
        """Return the geometric orientation of this road section."""
        if self.start_position[1] == self.end_position[1]:
            return "horizontal"
        return "vertical"


class ParkingGrid:
    """Creates a rectangular city road network."""

    def __init__(
        self,
        rows: int = 5,
        columns: int = 5,
        spacing: float = 160.0,
        lane_offset: float = 4.0,
    ):
        if rows < 2 or columns < 2:
            raise ValueError("Grid requires at least 2 rows and 2 columns.")

        if spacing <= 0:
            raise ValueError("Grid spacing must be positive.")

        if lane_offset <= 0:
            raise ValueError("Lane offset must be positive.")

        if 2 * lane_offset >= spacing:
            raise ValueError("Lane offset must be less than half the grid spacing.")

        self.rows = rows
        self.columns = columns
        self.spacing = float(spacing)
        self.lane_offset = float(lane_offset)

        self.intersections: Dict[Node, Tuple[float, float]] = {}
        self.adjacency: Dict[Node, List[Node]] = {}
        self.road_sections: List[RoadSection] = []

        self._build_network()

    def _build_network(self) -> None:
        # Create intersections.
        for row in range(self.rows):
            for column in range(self.columns):
                node = (row, column)
                self.intersections[node] = (
                    column * self.spacing,
                    row * self.spacing,
                )
                self.adjacency[node] = []

        # Connect horizontally and vertically adjacent intersections.
        for row in range(self.rows):
            for column in range(self.columns):
                current = (row, column)

                if column + 1 < self.columns:
                    self._add_road(current, (row, column + 1))

                if row + 1 < self.rows:
                    self._add_road(current, (row + 1, column))

    def _add_road(self, start: Node, end: Node) -> None:
        self.adjacency[start].append(end)
        self.adjacency[end].append(start)

        section_id = (
            f"R{start[0]}_{start[1]}__"
            f"{end[0]}_{end[1]}"
        )

        self.road_sections.append(
            RoadSection(
                section_id=section_id,
                start=start,
                end=end,
                start_position=self.intersections[start],
                end_position=self.intersections[end],
            )
        )

    def get_directional_lane(
        self,
        section_id: str,
        from_node: Node,
        to_node: Node,
    ) -> DirectedLane:
        """
        Return the lane centre-line for travel from one endpoint to the other.

        The road uses left-hand traffic. Coordinates increase rightward in x
        and downward in y, so the left-side normal is (dy, -dx).
        """
        section = self.get_road_section(section_id)

        valid_directions = {
            (section.start, section.end),
            (section.end, section.start),
        }
        if (from_node, to_node) not in valid_directions:
            raise ValueError(
                f"{from_node} -> {to_node} is not a direction on {section_id}."
            )

        start = self.intersections[from_node]
        end = self.intersections[to_node]

        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = (dx ** 2 + dy ** 2) ** 0.5

        # Left-hand traffic, accounting for screen-style y coordinates.
        normal_x = dy / length
        normal_y = -dx / length

        offset_x = normal_x * self.lane_offset
        offset_y = normal_y * self.lane_offset

        return DirectedLane(
            road_section_id=section_id,
            start_node=from_node,
            end_node=to_node,
            start_position=(
                start[0] + offset_x,
                start[1] + offset_y,
            ),
            end_position=(
                end[0] + offset_x,
                end[1] + offset_y,
            ),
        )

    def get_roundabout(self, node: Node) -> RoundaboutGeometry:
        """Return the roundabout geometry at an intersection."""
        if node not in self.intersections:
            raise KeyError(f"Unknown intersection: {node}")

        return RoundaboutGeometry(
            intersection=node,
            center=self.intersections[node],
        )

    def get_all_roundabouts(self) -> Dict[Node, RoundaboutGeometry]:
        """Return roundabout geometry for every city intersection."""
        return {
            node: self.get_roundabout(node)
            for node in self.intersections
        }

    @property
    def intersection_count(self) -> int:
        return len(self.intersections)

    @property
    def road_section_count(self) -> int:
        return len(self.road_sections)

    def get_neighbors(self, node: Node) -> List[Node]:
        if node not in self.adjacency:
            raise KeyError(f"Unknown intersection: {node}")
        return list(self.adjacency[node])

    def get_road_section(self, section_id: str) -> RoadSection:
        for section in self.road_sections:
            if section.section_id == section_id:
                return section
        raise KeyError(f"Unknown road section: {section_id}")

    def shortest_path(
        self,
        start: Node,
        destination: Node,
        excluded_edges: Optional[Set[Edge]] = None,
    ) -> List[Node]:
        """Find a shortest path, optionally avoiding selected road edges."""

        if start not in self.adjacency:
            raise KeyError(f"Unknown starting intersection: {start}")

        if destination not in self.adjacency:
            raise KeyError(f"Unknown destination intersection: {destination}")

        blocked_edges = {
            frozenset(edge)
            for edge in (excluded_edges or set())
        }

        queue = deque([start])
        previous = {start: None}

        while queue:
            current = queue.popleft()

            if current == destination:
                break

            for neighbor in self.adjacency[current]:
                edge = frozenset((current, neighbor))

                if edge in blocked_edges:
                    continue

                if neighbor not in previous:
                    previous[neighbor] = current
                    queue.append(neighbor)

        if destination not in previous:
            return []

        path = []
        current = destination

        while current is not None:
            path.append(current)
            current = previous[current]

        return list(reversed(path))

    def is_connected(self) -> bool:
        if not self.intersections:
            return True

        start = next(iter(self.intersections))
        visited = {start}
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for neighbor in self.adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return len(visited) == len(self.intersections)