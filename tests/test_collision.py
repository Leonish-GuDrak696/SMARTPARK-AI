import unittest

from environment.collision import (
    circles_overlap,
    distance_between,
    movement_is_safe,
)
from environment.vehicle import Vehicle


class TestCollisionGeometry(unittest.TestCase):

    def test_distance(self):
        self.assertAlmostEqual(
            distance_between((0, 0), (3, 4)),
            5.0,
        )

    def test_overlapping_circles(self):
        self.assertTrue(
            circles_overlap((0, 0), 3, (5, 0), 3)
        )

    def test_non_overlapping_circles(self):
        self.assertFalse(
            circles_overlap((0, 0), 3, (7, 0), 3)
        )

    def test_negative_radius_rejected(self):
        with self.assertRaises(ValueError):
            circles_overlap((0, 0), -1, (5, 0), 2)

    def test_safe_movement(self):
        first = Vehicle("AV001", position=(0, 0))
        second = Vehicle("AV002", position=(20, 0))

        self.assertTrue(
            movement_is_safe(first, (5, 0), [second])
        )

    def test_unsafe_movement(self):
        first = Vehicle("AV001", position=(0, 0))
        second = Vehicle("AV002", position=(10, 0))

        self.assertFalse(
            movement_is_safe(first, (5, 0), [second])
        )


if __name__ == "__main__":
    unittest.main()