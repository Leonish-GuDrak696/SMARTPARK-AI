"""Lane-aware road-network and mini-roundabout route planning."""

from math import atan2, ceil, hypot
from typing import List, Optional, Set, Tuple

from environment.parking_grid import ParkingGrid, DirectedLane
from environment.parking_area import ParkingArea

Position = Tuple[float, float]
Node = Tuple[int, int]


class NavigationPlanner:
    """Plans left-hand-traffic routes through directional lanes and roundabouts."""

    APPROACH_DISTANCE = 12.0
    ARC_SAMPLE_LENGTH = 6.0

    def __init__(self, grid: ParkingGrid):
        self.grid = grid

    @staticmethod
    def _distance(first: Position, second: Position) -> float:
        return hypot(first[0] - second[0], first[1] - second[1])

    def nearest_intersection(self, position: Position) -> Node:
        return min(self.grid.intersections, key=lambda node: self._distance(position, self.grid.intersections[node]))

    def _all_lanes(self):
        for section in self.grid.road_sections:
            yield self.grid.get_directional_lane(section.section_id, section.start, section.end)
            yield self.grid.get_directional_lane(section.section_id, section.end, section.start)

    @staticmethod
    def _project(position: Position, start: Position, end: Position):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length2 = dx * dx + dy * dy
        if length2 <= 1e-12:
            return start, 0.0
        t = max(0.0, min(1.0, ((position[0] - start[0]) * dx + (position[1] - start[1]) * dy) / length2))
        return (start[0] + t * dx, start[1] + t * dy), t

    def nearest_lane_context(self, position: Position):
        """Return (directed lane, projection, fraction, distance) for a road position."""
        best = None
        for lane in self._all_lanes():
            projection, fraction = self._project(position, lane.start_position, lane.end_position)
            distance = self._distance(position, projection)
            if best is None or distance < best[3]:
                best = (lane, projection, fraction, distance)
        return best

    def _approach_point(self, lane: DirectedLane) -> Position:
        dx = lane.end_position[0] - lane.start_position[0]
        dy = lane.end_position[1] - lane.start_position[1]
        length = hypot(dx, dy)
        return (lane.end_position[0] - dx / length * self.APPROACH_DISTANCE,
                lane.end_position[1] - dy / length * self.APPROACH_DISTANCE)

    def _departure_point(self, lane: DirectedLane) -> Position:
        dx = lane.end_position[0] - lane.start_position[0]
        dy = lane.end_position[1] - lane.start_position[1]
        length = hypot(dx, dy)
        return (lane.start_position[0] + dx / length * self.APPROACH_DISTANCE,
                lane.start_position[1] + dy / length * self.APPROACH_DISTANCE)

    @staticmethod
    def _append(points: List[Position], point: Position) -> None:
        if not points or hypot(points[-1][0] - point[0], points[-1][1] - point[1]) > 1e-6:
            points.append(point)

    def _junction_transition(self, node: Node, incoming: Node, outgoing: Node) -> List[Position]:
        """Join an incoming lane to an outgoing lane around the central statue."""
        incoming_section = self._section_between(incoming, node)
        outgoing_section = self._section_between(node, outgoing)
        in_lane = self.grid.get_directional_lane(incoming_section.section_id, incoming, node)
        out_lane = self.grid.get_directional_lane(outgoing_section.section_id, node, outgoing)
        return self._junction_transition_lanes(node, in_lane, out_lane)

    def _junction_transition_lanes(self, node: Node, in_lane: DirectedLane, out_lane: DirectedLane) -> List[Position]:
        approach = self._approach_point(in_lane)
        departure = self._departure_point(out_lane)
        center = self.grid.intersections[node]
        entry_angle = atan2(approach[1] - center[1], approach[0] - center[0])
        exit_angle = atan2(departure[1] - center[1], departure[0] - center[0])
        geometry = self.grid.get_roundabout(node)
        radius = geometry.circulation_radius
        entry = geometry.point_at(entry_angle)
        exit_point = geometry.point_at(exit_angle)
        # Clockwise circulation in screen coordinates. Sampling keeps each
        # vehicle movement segment short while remaining on the ring.
        raw = exit_angle - entry_angle
        sweep = raw % (2.0 * 3.141592653589793)
        if abs(raw) > 1e-12 and sweep < 1e-12:
            sweep = 2.0 * 3.141592653589793
        segments = max(2, int(ceil(radius * sweep / self.ARC_SAMPLE_LENGTH)))
        arc = geometry.clockwise_arc(entry_angle, exit_angle, segments=segments)
        return [approach, entry, *arc, exit_point, departure]

    def _section_between(self, first: Node, second: Node):
        for section in self.grid.road_sections:
            if {section.start, section.end} == {first, second}:
                return section
        raise ValueError(f"No road section connects {first} and {second}.")

    def plan_to_area(self, start_position: Position, start_node: Node, area: ParkingArea,
                     slot_position: Position, excluded_edges: Optional[Set[Tuple[Node, Node]]] = None) -> List[Position]:
        """Plan a route using directional lanes, roundabouts, and a parking spur."""
        target_section = self.grid.get_road_section(area.road_section_id)
        target_lanes = [
            self.grid.get_directional_lane(target_section.section_id, target_section.start, target_section.end),
            self.grid.get_directional_lane(target_section.section_id, target_section.end, target_section.start),
        ]
        # Approach from the directional lane physically closest to the parking area.
        target_lane = min(target_lanes, key=lambda lane: self._distance(
            ((lane.start_position[0] + lane.end_position[0]) / 2,
             (lane.start_position[1] + lane.end_position[1]) / 2), area.position))

        context = self.nearest_lane_context(start_position)
        if context is None:
            return []
        current_lane, _, _, lane_distance = context
        # All normal vehicle starts are on a lane. A generous tolerance also
        # permits replanning from a point slightly displaced by collision yielding.
        if lane_distance > 45.0:
            return []
        current_node = current_lane.end_node
        incoming = current_lane.start_node

        # Already on the correct target road and direction: stay in-lane and
        # take the short parking connector, rather than looping through a junction.
        if current_lane.road_section_id == target_lane.road_section_id and (
            current_lane.start_node, current_lane.end_node
        ) == (target_lane.start_node, target_lane.end_node):
            midpoint = ((target_lane.start_position[0] + target_lane.end_position[0]) / 2,
                        (target_lane.start_position[1] + target_lane.end_position[1]) / 2)
            route: List[Position] = []
            self._append(route, midpoint)
            self._append(route, slot_position)
            while route and self._distance(route[0], start_position) <= 1e-6:
                route.pop(0)
            return route

        target_node = target_lane.start_node
        node_path = self.grid.shortest_path(current_node, target_node, excluded_edges=excluded_edges)
        if not node_path:
            return []

        route: List[Position] = []
        self._append(route, self._approach_point(current_lane))
        for index, node in enumerate(node_path):
            outgoing = node_path[index + 1] if index + 1 < len(node_path) else target_lane.end_node
            prior = incoming if index == 0 else node_path[index - 1]
            for point in self._junction_transition(node, prior, outgoing):
                self._append(route, point)

        midpoint = ((target_lane.start_position[0] + target_lane.end_position[0]) / 2,
                    (target_lane.start_position[1] + target_lane.end_position[1]) / 2)
        self._append(route, midpoint)
        self._append(route, slot_position)
        while route and self._distance(route[0], start_position) <= 1e-6:
            route.pop(0)
        return route

    def _route_context(self, start_position: Position):
        context = self.nearest_lane_context(start_position)
        if context is None or context[3] > 45.0:
            return None
        return context[0]

    def plan_to_node_route(self, start_position: Position, destination: Node) -> List[Position]:
        """Roaming route ending on a safe outbound lane beyond a junction."""
        lane = self._route_context(start_position)
        if lane is None:
            return []
        start_node, incoming = lane.end_node, lane.start_node
        path = self.grid.shortest_path(start_node, destination)
        if not path:
            return []
        terminal_choices = [n for n in self.grid.get_neighbors(destination)
                            if len(path) < 2 or n != path[-2]]
        if not terminal_choices:
            terminal_choices = self.grid.get_neighbors(destination)
        if not terminal_choices:
            return []
        outgoing = terminal_choices[0]
        route: List[Position] = []
        self._append(route, self._approach_point(lane))
        for index, node in enumerate(path):
            prior = incoming if index == 0 else path[index - 1]
            following = path[index + 1] if index + 1 < len(path) else outgoing
            for point in self._junction_transition(node, prior, following):
                self._append(route, point)
        out_lane = self.grid.get_directional_lane(
            self._section_between(destination, outgoing).section_id, destination, outgoing)
        # Continue far enough beyond the roundabout to make the next replan
        # unambiguously identify the outbound directional lane.
        dx = out_lane.end_position[0] - out_lane.start_position[0]
        dy = out_lane.end_position[1] - out_lane.start_position[1]
        length = hypot(dx, dy)
        endpoint = (out_lane.start_position[0] + dx / length * 48.0,
                    out_lane.start_position[1] + dy / length * 48.0)
        self._append(route, endpoint)
        return [point for point in route if self._distance(point, start_position) > 1e-6]

    def plan_to_exit(self, start_position: Position, destination: Node) -> List[Position]:
        """Route to a perimeter junction and leave via its outward lane."""
        lane = self._route_context(start_position)
        if lane is None:
            return []
        start_node, incoming = lane.end_node, lane.start_node
        path = self.grid.shortest_path(start_node, destination)
        if not path:
            return []
        row, col = destination
        if row == 0:
            outside = (row - 1, col)
        elif row == self.grid.rows - 1:
            outside = (row + 1, col)
        elif col == 0:
            outside = (row, col - 1)
        elif col == self.grid.columns - 1:
            outside = (row, col + 1)
        else:
            return []
        center = self.grid.intersections[destination]
        virtual_center = (outside[1] * self.grid.spacing, outside[0] * self.grid.spacing)
        dx, dy = virtual_center[0] - center[0], virtual_center[1] - center[1]
        length = hypot(dx, dy)
        nx, ny = dy / length * self.grid.lane_offset, -dx / length * self.grid.lane_offset
        virtual_lane = DirectedLane(
            road_section_id="EXIT", start_node=destination, end_node=outside,
            start_position=(center[0] + nx, center[1] + ny),
            end_position=(virtual_center[0] + nx, virtual_center[1] + ny),
        )
        route: List[Position] = []
        self._append(route, self._approach_point(lane))
        for index, node in enumerate(path):
            prior = incoming if index == 0 else path[index - 1]
            if index + 1 < len(path):
                following = path[index + 1]
                points = self._junction_transition(node, prior, following)
            else:
                points = self._junction_transition_lanes(node, lane if len(path) == 1 else
                    self.grid.get_directional_lane(self._section_between(prior, node).section_id, prior, node),
                    virtual_lane)
            for point in points:
                self._append(route, point)
        exit_point = (virtual_lane.start_position[0] + dx / length * self.grid.spacing * 0.25,
                      virtual_lane.start_position[1] + dy / length * self.grid.spacing * 0.25)
        self._append(route, exit_point)
        return [point for point in route if self._distance(point, start_position) > 1e-6]

    def estimate_route_distance(self, start_position: Position, start_node: Node,
                                area: ParkingArea, slot_position: Position) -> float:
        route = self.plan_to_area(start_position, start_node, area, slot_position)
        if not route:
            return float("inf")
        previous, total = start_position, 0.0
        for point in route:
            total += self._distance(previous, point)
            previous = point
        return total
