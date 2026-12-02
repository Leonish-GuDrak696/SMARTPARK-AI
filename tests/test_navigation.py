import unittest

from config import create_config
from environment.parking_env import ParkingEnvironment
from environment.vehicle import VehicleStatus


class TestNavigation(unittest.TestCase):

    def setUp(self):
        self.environment = ParkingEnvironment(
            create_config(
                parking_area_count=2,
                slots_per_area=5,
                autonomous_vehicle_count=3,
            )
        )

    def test_vehicle_on_target_road_uses_direct_approach(self):
        area = self.environment.parking_areas[0]
        section = self.environment.grid.get_road_section(
            area.road_section_id
        )

        start_position = (
            section.start_position[0] * 0.75
            + section.end_position[0] * 0.25,
            section.start_position[1] * 0.75
            + section.end_position[1] * 0.25,
        )

        start_node = self.environment.navigation.nearest_intersection(
            start_position
        )
        slot = area.slots[0]

        route = self.environment.navigation.plan_to_area(
            start_position,
            start_node,
            area,
            slot.position,
        )

        self.assertTrue(route)
        self.assertEqual(route[-1], slot.position)
        self.assertNotIn(section.start_position, route)
        self.assertNotIn(section.end_position, route)

    def test_vehicle_can_receive_parking_target(self):
        vehicle = self.environment.vehicles[0]

        result = self.environment.assign_parking_target(
            vehicle.vehicle_id
        )

        self.assertTrue(result)
        self.assertEqual(vehicle.status, VehicleStatus.NAVIGATING)
        self.assertIsNotNone(vehicle.target_area_id)
        self.assertIsNotNone(vehicle.target_slot_id)
        self.assertGreater(len(vehicle.route), 0)

    def test_target_slot_is_reserved(self):
        vehicle = self.environment.vehicles[0]

        self.environment.assign_parking_target(vehicle.vehicle_id)

        area = self.environment.get_area(vehicle.target_area_id)
        slot = next(
            item for item in area.slots
            if item.slot_id == vehicle.target_slot_id
        )

        self.assertEqual(slot.vehicle_id, vehicle.vehicle_id)
        self.assertEqual(slot.status.value, "reserved")

    def test_dispatch_assigns_available_slots(self):
        result = self.environment.dispatch_all_vehicles()

        self.assertEqual(result["assigned"], 3)
        self.assertEqual(result["waiting"], 0)

    def test_simulation_step_advances_time(self):
        self.environment.dispatch_all_vehicles()

        result = self.environment.step()

        self.assertEqual(result["step"], 1)

    def test_vehicle_eventually_reaches_parking(self):
        vehicle = self.environment.vehicles[0]

        self.assertTrue(
            self.environment.assign_parking_target(vehicle.vehicle_id)
        )

        result = self.environment.run(max_steps=1000)

        self.assertGreaterEqual(result["parked"], 1)
        self.assertEqual(vehicle.status, VehicleStatus.PARKED)

    def test_vehicles_can_exceed_parking_capacity(self):
        environment = ParkingEnvironment(
            create_config(
                parking_area_count=1,
                slots_per_area=5,
                autonomous_vehicle_count=8,
            )
        )

        result = environment.dispatch_all_vehicles()

        self.assertEqual(result["assigned"], 5)
        self.assertEqual(result["waiting"], 0)
        self.assertEqual(result["unassigned"], 3)
        self.assertTrue(result["capacity_reached"])

        unassigned_vehicles = [
            vehicle
            for vehicle in environment.vehicles
            if vehicle.status == VehicleStatus.IDLE
        ]
        self.assertEqual(len(unassigned_vehicles), 3)

    def test_run_stops_when_parking_capacity_is_reached(self):
        environment = ParkingEnvironment(
            create_config(
                parking_area_count=1,
                slots_per_area=5,
                autonomous_vehicle_count=8,
            )
        )

        result = environment.run(max_steps=1000)

        self.assertEqual(result["parked"], 5)
        self.assertEqual(result["unaccommodated"], 3)
        self.assertEqual(result["waiting"], 0)
        self.assertEqual(result["still_navigating"], 0)
        self.assertTrue(result["parking_full"])
        self.assertEqual(
            result["termination_reason"],
            "capacity_reached",
        )

        unassigned = [
            vehicle for vehicle in environment.vehicles
            if vehicle.target_slot_id is None
        ]
        self.assertEqual(len(unassigned), 3)
        self.assertTrue(
            all(vehicle.status == VehicleStatus.IDLE for vehicle in unassigned)
        )

    def test_vehicles_have_distinct_initial_positions(self):
        positions = [
            vehicle.position
            for vehicle in self.environment.vehicles
        ]

        self.assertEqual(len(positions), len(set(positions)))


if __name__ == "__main__":
    unittest.main()