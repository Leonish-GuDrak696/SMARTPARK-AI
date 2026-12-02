import unittest

from environment.junction_conflicts import JunctionConflictMapper
from environment.parking_grid import ParkingGrid


class TestJunctionConflictMapper(unittest.TestCase):

    def setUp(self):
        self.grid = ParkingGrid(rows=3, columns=3)
        self.mapper = JunctionConflictMapper(self.grid)
        self.node = (1, 1)

    def test_builds_all_incoming_and_outgoing_movements(self):
        movements = self.mapper.movements_at(self.node)

        # Four approaches, each with four possible departures.
        self.assertEqual(len(movements), 16)

    def test_movement_uses_real_roundabout_route(self):
        movement = self.mapper.build_movement(
            self.node,
            incoming=(0, 1),
            outgoing=(1, 2),
        )

        self.assertEqual(movement.approach, "N")
        self.assertEqual(movement.departure, "E")
        self.assertEqual(movement.movement_id, "N->E")
        self.assertGreaterEqual(len(movement.path), 4)
        self.assertTrue(movement.conflict_zones)

    def test_same_incoming_approach_movements_share_entry_conflict_zones(self):
        north_to_east = self.mapper.build_movement(
            self.node, (0, 1), (1, 2)
        )
        north_to_west = self.mapper.build_movement(
            self.node, (0, 1), (1, 0)
        )

        self.assertTrue(
            self.mapper.movements_conflict(
                north_to_east,
                north_to_west,
            )
        )

    def test_movements_at_different_intersections_do_not_conflict(self):
        first = self.mapper.build_movement(
            (1, 1), (0, 1), (1, 2)
        )
        second = self.mapper.build_movement(
            (1, 2), (0, 2), (1, 1)
        )

        self.assertFalse(
            self.mapper.movements_conflict(first, second)
        )

    def test_conflict_zones_are_scoped_to_intersection(self):
        movement = self.mapper.build_movement(
            self.node, (0, 1), (1, 2)
        )

        self.assertTrue(
            all(zone.startswith("J1_1:") for zone in movement.conflict_zones)
        )

    def test_invalid_incoming_neighbor_is_rejected(self):
        with self.assertRaises(ValueError):
            self.mapper.build_movement(
                self.node, (0, 0), (1, 2)
            )

    def test_invalid_outgoing_neighbor_is_rejected(self):
        with self.assertRaises(ValueError):
            self.mapper.build_movement(
                self.node, (0, 1), (2, 2)
            )

    def test_invalid_geometry_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            JunctionConflictMapper(self.grid, vehicle_radius=0)

        with self.assertRaises(ValueError):
            JunctionConflictMapper(self.grid, cell_size=0)

    def test_all_grid_intersections_can_generate_movements(self):
        for node in self.grid.intersections:
            movements = self.mapper.movements_at(node)
            degree = len(self.grid.get_neighbors(node))

            self.assertEqual(len(movements), degree * degree)
            self.assertTrue(
                all(movement.conflict_zones for movement in movements)
            )


if __name__ == "__main__":
    unittest.main()
