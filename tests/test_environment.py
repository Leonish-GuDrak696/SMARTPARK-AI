"""Tests for the Batch 1 environment foundation."""

import unittest

from config import create_config
from environment.parking_env import ParkingEnvironment
from environment.parking_grid import ParkingGrid
from environment.parking_slot import ParkingSlot, SlotStatus


class TestParkingGrid(unittest.TestCase):

    def test_default_grid_counts(self):
        grid = ParkingGrid(rows=5, columns=5)

        self.assertEqual(grid.intersection_count, 25)
        self.assertEqual(grid.road_section_count, 40)

    def test_grid_is_connected(self):
        grid = ParkingGrid(rows=5, columns=5)
        self.assertTrue(grid.is_connected())

    def test_shortest_path(self):
        grid = ParkingGrid(rows=5, columns=5)

        path = grid.shortest_path((0, 0), (2, 2))

        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (2, 2))
        self.assertEqual(len(path), 5)


    def test_road_section_orientation_matches_graph_direction(self):
        grid = ParkingGrid(rows=5, columns=5)

        for section in grid.road_sections:
            start_row, start_column = section.start
            end_row, end_column = section.end

            if start_row == end_row:
                self.assertEqual(
                    section.orientation,
                    "horizontal",
                    f"{section.section_id} should be horizontal",
                )
                self.assertEqual(
                    section.start_position[1],
                    section.end_position[1],
                )
            else:
                self.assertEqual(
                    start_column,
                    end_column,
                    f"{section.section_id} should connect the same column",
                )
                self.assertEqual(
                    section.orientation,
                    "vertical",
                    f"{section.section_id} should be vertical",
                )
                self.assertEqual(
                    section.start_position[0],
                    section.end_position[0],
                )

    def test_directional_lanes_follow_left_hand_traffic(self):
        grid = ParkingGrid(rows=2, columns=2, spacing=160)
        horizontal = next(
            section for section in grid.road_sections
            if section.orientation == "horizontal"
        )
        vertical = next(
            section for section in grid.road_sections
            if section.orientation == "vertical"
        )

        eastbound = grid.get_directional_lane(
            horizontal.section_id, horizontal.start, horizontal.end
        )
        westbound = grid.get_directional_lane(
            horizontal.section_id, horizontal.end, horizontal.start
        )
        southbound = grid.get_directional_lane(
            vertical.section_id, vertical.start, vertical.end
        )
        northbound = grid.get_directional_lane(
            vertical.section_id, vertical.end, vertical.start
        )

        # Eastbound uses the northern lane; westbound uses the southern lane.
        self.assertEqual(eastbound.start_position[1], -4.0)
        self.assertEqual(westbound.start_position[1], 4.0)

        # Southbound uses the eastern lane; northbound uses the western lane.
        self.assertEqual(southbound.start_position[0], 4.0)
        self.assertEqual(northbound.start_position[0], -4.0)

    def test_opposing_directional_lanes_are_eight_units_apart(self):
        grid = ParkingGrid(rows=2, columns=2, spacing=160)
        section = next(
            section for section in grid.road_sections
            if section.orientation == "horizontal"
        )

        forward = grid.get_directional_lane(
            section.section_id, section.start, section.end
        )
        reverse = grid.get_directional_lane(
            section.section_id, section.end, section.start
        )

        self.assertAlmostEqual(
            abs(forward.start_position[1] - reverse.end_position[1]),
            8.0,
        )

    def test_directional_lane_preserves_road_section_length(self):
        grid = ParkingGrid(rows=2, columns=2, spacing=160)
        section = grid.road_sections[0]
        lane = grid.get_directional_lane(
            section.section_id, section.start, section.end
        )

        self.assertAlmostEqual(
            grid._distance_for_test(lane.start_position, lane.end_position)
            if hasattr(grid, "_distance_for_test")
            else (
                (lane.end_position[0] - lane.start_position[0]) ** 2
                + (lane.end_position[1] - lane.start_position[1]) ** 2
            ) ** 0.5,
            160.0,
        )

    def test_directional_lane_rejects_non_adjacent_nodes(self):
        grid = ParkingGrid(rows=3, columns=3, spacing=160)
        section = grid.road_sections[0]

        with self.assertRaises(ValueError):
            grid.get_directional_lane(
                section.section_id, (0, 0), (2, 2)
            )

    def test_default_grid_has_twenty_roads_of_each_orientation(self):
        grid = ParkingGrid(rows=5, columns=5)

        horizontal = sum(
            section.orientation == "horizontal"
            for section in grid.road_sections
        )
        vertical = sum(
            section.orientation == "vertical"
            for section in grid.road_sections
        )

        self.assertEqual(horizontal, 20)
        self.assertEqual(vertical, 20)


class TestConfiguration(unittest.TestCase):

    def test_default_configuration(self):
        config = create_config()

        self.assertEqual(config.parking_area_count, 3)
        self.assertEqual(config.slots_per_area, 5)
        self.assertEqual(config.autonomous_vehicle_count, 10)

    def test_minimum_slots_validation(self):
        with self.assertRaises(ValueError):
            create_config(slots_per_area=4)

    def test_vehicle_count_can_exceed_capacity(self):
        config = create_config(
            parking_area_count=1,
            slots_per_area=5,
            autonomous_vehicle_count=12,
        )

        environment = ParkingEnvironment(config)

        self.assertEqual(len(environment.vehicles), 12)
        self.assertEqual(environment.total_parking_capacity, 5)


class TestParkingEnvironment(unittest.TestCase):

    def test_environment_generation(self):
        config = create_config(
            parking_area_count=4,
            slots_per_area=6,
            autonomous_vehicle_count=8,
        )

        environment = ParkingEnvironment(config)

        self.assertEqual(len(environment.parking_areas), 4)
        self.assertEqual(environment.total_parking_capacity, 24)
        self.assertEqual(len(environment.vehicles), 8)

    def test_every_area_has_at_least_five_slots(self):
        environment = ParkingEnvironment()

        for area in environment.parking_areas:
            self.assertGreaterEqual(area.capacity, 5)

    def test_parking_areas_use_distinct_road_sections(self):
        environment = ParkingEnvironment()

        section_ids = [
            area.road_section_id
            for area in environment.parking_areas
        ]

        self.assertEqual(len(section_ids), len(set(section_ids)))

    def test_generation_is_reproducible(self):
        first = ParkingEnvironment()
        second = ParkingEnvironment()

        first_layout = [
            (area.road_section_id, area.position, area.side)
            for area in first.parking_areas
        ]

        second_layout = [
            (area.road_section_id, area.position, area.side)
            for area in second.parking_areas
        ]

        self.assertEqual(first_layout, second_layout)

    def test_reset_reproduces_initial_layout(self):
        environment = ParkingEnvironment()

        original = [
            (area.road_section_id, area.position)
            for area in environment.parking_areas
        ]

        environment.reset()

        reset_layout = [
            (area.road_section_id, area.position)
            for area in environment.parking_areas
        ]

        self.assertEqual(original, reset_layout)


class TestParkingSlot(unittest.TestCase):

    def test_reserve_occupy_and_release(self):
        slot = ParkingSlot(
            slot_id="PA001_S1",
            position=(10.0, 20.0),
        )

        self.assertTrue(slot.is_available)

        self.assertTrue(slot.reserve("AV001"))
        self.assertEqual(slot.status, SlotStatus.RESERVED)

        self.assertTrue(slot.occupy("AV001"))
        self.assertEqual(slot.status, SlotStatus.OCCUPIED)

        self.assertTrue(slot.release("AV001"))
        self.assertEqual(slot.status, SlotStatus.AVAILABLE)
        self.assertIsNone(slot.vehicle_id)

    def test_slot_cannot_be_reserved_twice(self):
        slot = ParkingSlot(
            slot_id="PA001_S1",
            position=(10.0, 20.0),
        )

        self.assertTrue(slot.reserve("AV001"))
        self.assertFalse(slot.reserve("AV002"))

    def test_wrong_vehicle_cannot_occupy_or_release(self):
        slot = ParkingSlot(
            slot_id="PA001_S1",
            position=(10.0, 20.0),
        )

        slot.reserve("AV001")

        self.assertFalse(slot.occupy("AV002"))
        self.assertFalse(slot.release("AV002"))


if __name__ == "__main__":
    unittest.main()