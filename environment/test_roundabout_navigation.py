"""Geometry and clearance tests for lane-aware mini-roundabout routing."""
import unittest
from math import hypot
from types import SimpleNamespace

from environment.parking_grid import ParkingGrid
from environment.navigation import NavigationPlanner
from environment.collision import trajectory_avoids_obstacle


class RoundaboutNavigationTests(unittest.TestCase):
    def setUp(self):
        self.grid = ParkingGrid()
        self.navigation = NavigationPlanner(self.grid)
        self.obstacles = [item.statue for item in self.grid.get_all_roundabouts().values()]

    def assert_route_clear(self, start, route):
        previous = start
        for point in route:
            for obstacle in self.obstacles:
                self.assertTrue(
                    trajectory_avoids_obstacle(
                        previous, point, 3.0, obstacle.center, obstacle.radius
                    ),
                    msg=f"Segment {previous} -> {point} intersects {obstacle.obstacle_id}",
                )
            previous = point

    def test_opposing_directional_lanes_are_physically_separated(self):
        for section in self.grid.road_sections:
            forward = self.grid.get_directional_lane(section.section_id, section.start, section.end)
            reverse = self.grid.get_directional_lane(section.section_id, section.end, section.start)
            forward_mid = ((forward.start_position[0] + forward.end_position[0]) / 2,
                           (forward.start_position[1] + forward.end_position[1]) / 2)
            reverse_mid = ((reverse.start_position[0] + reverse.end_position[0]) / 2,
                           (reverse.start_position[1] + reverse.end_position[1]) / 2)
            self.assertAlmostEqual(hypot(forward_mid[0] - reverse_mid[0],
                                         forward_mid[1] - reverse_mid[1]), 8.0)

    def test_every_junction_turn_and_uturn_clears_statue(self):
        for node in self.grid.intersections:
            neighbors = self.grid.get_neighbors(node)
            for incoming in neighbors:
                for outgoing in neighbors:
                    # Includes same-road U-turns as well as left/right/straight movements.
                    route = self.navigation._junction_transition(node, incoming, outgoing)
                    self.assert_route_clear(route[0], route[1:])

    def test_parking_routes_clear_all_statues(self):
        for section in self.grid.road_sections:
            area = SimpleNamespace(
                road_section_id=section.section_id,
                position=(section.midpoint[0], section.midpoint[1] + 28.0),
            )
            for first, second in ((section.start, section.end), (section.end, section.start)):
                lane = self.grid.get_directional_lane(section.section_id, first, second)
                start = (lane.start_position[0] * 0.7 + lane.end_position[0] * 0.3,
                         lane.start_position[1] * 0.7 + lane.end_position[1] * 0.3)
                route = self.navigation.plan_to_area(start, lane.end_node, area, area.position)
                self.assertTrue(route)
                self.assert_route_clear(start, route)

    def test_roaming_and_exit_routes_clear_all_statues(self):
        perimeter = [node for node in self.grid.intersections
                     if node[0] in (0, self.grid.rows - 1)
                     or node[1] in (0, self.grid.columns - 1)]
        for section in self.grid.road_sections:
            for first, second in ((section.start, section.end), (section.end, section.start)):
                lane = self.grid.get_directional_lane(section.section_id, first, second)
                start = (lane.start_position[0] * 0.7 + lane.end_position[0] * 0.3,
                         lane.start_position[1] * 0.7 + lane.end_position[1] * 0.3)
                destination = next(node for node in self.grid.intersections if node != lane.end_node)
                roaming = self.navigation.plan_to_node_route(start, destination)
                self.assertTrue(roaming)
                self.assert_route_clear(start, roaming)
                exit_route = self.navigation.plan_to_exit(start, perimeter[0])
                self.assertTrue(exit_route)
                self.assert_route_clear(start, exit_route)


if __name__ == "__main__":
    unittest.main()
