import math
import unittest

from environment.collision import trajectory_avoids_obstacle
from environment.intersection import (
    CircularObstacle,
    RoundaboutGeometry,
)
from environment.parking_grid import ParkingGrid


class TestRoundaboutGeometry(unittest.TestCase):

    def test_every_intersection_has_roundabout_geometry(self):
        grid = ParkingGrid(rows=5, columns=5)
        roundabouts = grid.get_all_roundabouts()

        self.assertEqual(len(roundabouts), 25)
        self.assertEqual(set(roundabouts), set(grid.intersections))

    def test_roundabout_centres_match_intersections(self):
        grid = ParkingGrid(rows=3, columns=4)

        for node, roundabout in grid.get_all_roundabouts().items():
            self.assertEqual(
                roundabout.center,
                grid.intersections[node],
            )

    def test_statue_is_at_roundabout_centre(self):
        roundabout = RoundaboutGeometry(
            intersection=(1, 2),
            center=(320.0, 160.0),
        )

        self.assertEqual(roundabout.statue.center, (320.0, 160.0))
        self.assertEqual(roundabout.statue.radius, 8.0)
        self.assertEqual(roundabout.statue.obstacle_id, "STATUE_R1_C2")

    def test_circulation_points_have_correct_radius(self):
        roundabout = RoundaboutGeometry(
            intersection=(0, 0),
            center=(0.0, 0.0),
        )

        for angle in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
            point = roundabout.point_at(angle)
            self.assertAlmostEqual(
                math.hypot(point[0], point[1]),
                roundabout.circulation_radius,
            )

    def test_clockwise_arc_moves_through_increasing_screen_angles(self):
        roundabout = RoundaboutGeometry(
            intersection=(0, 0),
            center=(0.0, 0.0),
        )

        points = roundabout.clockwise_arc(
            0.0,
            math.pi / 2,
            segments=4,
        )

        self.assertEqual(len(points), 4)

        # At angle pi/4, both x and y are positive: clockwise on screen.
        self.assertGreater(points[0][0], 0)
        self.assertGreater(points[0][1], 0)

        self.assertAlmostEqual(points[-1][0], 0.0, places=6)
        self.assertAlmostEqual(
            points[-1][1],
            roundabout.circulation_radius,
        )

    def test_clockwise_arc_can_complete_a_full_circle(self):
        roundabout = RoundaboutGeometry(
            intersection=(0, 0),
            center=(0.0, 0.0),
        )

        points = roundabout.clockwise_arc(
            0.0,
            2 * math.pi,
            segments=8,
        )

        self.assertEqual(len(points), 8)
        self.assertAlmostEqual(
            points[-1][0],
            roundabout.circulation_radius,
        )
        self.assertAlmostEqual(points[-1][1], 0.0, places=6)

    def test_invalid_roundabout_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            RoundaboutGeometry(
                intersection=(0, 0),
                center=(0.0, 0.0),
                circulation_radius=8.0,
                statue_radius=8.0,
            )

    def test_unknown_intersection_is_rejected(self):
        grid = ParkingGrid(rows=2, columns=2)

        with self.assertRaises(KeyError):
            grid.get_roundabout((5, 5))


class TestObstacleCollision(unittest.TestCase):

    def test_trajectory_through_statue_is_rejected(self):
        self.assertFalse(
            trajectory_avoids_obstacle(
                (-20.0, 0.0),
                (20.0, 0.0),
                3.0,
                (0.0, 0.0),
                8.0,
            )
        )

    def test_trajectory_clear_of_statue_is_allowed(self):
        self.assertTrue(
            trajectory_avoids_obstacle(
                (-20.0, 15.0),
                (20.0, 15.0),
                3.0,
                (0.0, 0.0),
                8.0,
            )
        )

    def test_stationary_vehicle_inside_statue_is_rejected(self):
        self.assertFalse(
            trajectory_avoids_obstacle(
                (0.0, 0.0),
                (0.0, 0.0),
                3.0,
                (0.0, 0.0),
                8.0,
            )
        )

    def test_tangency_is_allowed(self):
        self.assertTrue(
            trajectory_avoids_obstacle(
                (-20.0, 11.0),
                (20.0, 11.0),
                3.0,
                (0.0, 0.0),
                8.0,
            )
        )

    def test_negative_radius_is_rejected(self):
        with self.assertRaises(ValueError):
            trajectory_avoids_obstacle(
                (0.0, 0.0),
                (10.0, 0.0),
                -1.0,
                (5.0, 5.0),
                2.0,
            )

    def test_obstacle_rejects_non_positive_radius(self):
        with self.assertRaises(ValueError):
            CircularObstacle(
                obstacle_id="INVALID",
                center=(0.0, 0.0),
                radius=0.0,
            )


if __name__ == "__main__":
    unittest.main()
