import unittest

from environment.parking_env import ParkingEnvironment
from environment.vehicle import Vehicle


class TestMovementCoordination(unittest.TestCase):

    def make_environment(self, *vehicles):
        env = ParkingEnvironment()
        env.vehicles = list(vehicles)
        return env

    def test_safe_coordinated_movements_are_both_accepted(self):
        first = Vehicle("AV001", position=(0.0, 0.0))
        second = Vehicle("AV002", position=(8.0, 4.0))

        first.set_route([(16.0, 0.0)])
        second.set_route([(24.0, 4.0)])

        env = self.make_environment(first, second)
        result = env.step()

        self.assertEqual(first.position, (8.0, 0.0))
        self.assertEqual(second.position, (16.0, 4.0))
        self.assertEqual(result["moved"], 2)
        self.assertEqual(result["blocked"], 0)

    def test_vehicle_cannot_move_through_stationary_vehicle(self):
        moving = Vehicle("AV001", position=(0.0, 0.0))
        stationary = Vehicle("AV002", position=(8.0, 0.0))

        moving.set_route([(16.0, 0.0)])

        env = self.make_environment(moving, stationary)
        result = env.step()

        self.assertEqual(moving.position, (0.0, 0.0))
        self.assertEqual(stationary.position, (8.0, 0.0))
        self.assertEqual(result["moved"], 0)
        self.assertEqual(result["blocked"], 1)
        self.assertEqual(moving.blocked_steps, 1)

    def test_head_on_conflict_does_not_allow_collision(self):
        first = Vehicle("AV001", position=(0.0, 0.0))
        second = Vehicle("AV002", position=(16.0, 0.0))

        first.set_route([(16.0, 0.0)])
        second.set_route([(0.0, 0.0)])

        env = self.make_environment(first, second)
        result = env.step()

        # The first vehicle has priority and can safely advance 8 units.
        # The second yields; the resulting separation remains collision-safe.
        self.assertEqual(first.position, (8.0, 0.0))
        self.assertEqual(second.position, (16.0, 0.0))
        self.assertEqual(result["moved"], 1)
        self.assertEqual(result["blocked"], 1)
        self.assertEqual(first.blocked_steps, 0)
        self.assertEqual(second.blocked_steps, 1)


if __name__ == "__main__":
    unittest.main()
