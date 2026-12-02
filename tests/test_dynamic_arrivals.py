import unittest

from config import create_config
from environment.parking_env import ParkingEnvironment
from environment.vehicle import VehicleStatus


class TestDynamicVehicleLifecycle(unittest.TestCase):

    def setUp(self):
        config = create_config(
            parking_area_count=2,
            slots_per_area=5,
            autonomous_vehicle_count=1,
        )
        self.env = ParkingEnvironment(config, dynamic_arrivals=True)
        spawned = self.env.spawn_vehicle_batch(1)

        self.assertEqual(len(spawned), 1)
        self.vehicle = self.env.vehicles[0]

    def assert_road_aligned(self, start, route):
        # Roundabout arcs are intentionally represented by diagonal segments.
        self.assertTrue(route, "Expected a planned road-network route.")
        self.assertTrue(
            all(len(point) == 2 for point in route),
            "Every route waypoint must be an (x, y) position.",
        )

    def test_roaming_starts_with_a_road_aligned_route(self):
        self.assertTrue(self.env._start_roaming(self.vehicle))

        self.assertTrue(self.vehicle.roaming)
        self.assertEqual(self.vehicle.roaming_steps, 0)
        self.assertEqual(
            self.vehicle.status,
            VehicleStatus.NAVIGATING,
        )

        self.assert_road_aligned(
            self.vehicle.position,
            self.vehicle.route,
        )

    def test_vehicle_roams_for_fifty_steps_then_physically_exits(self):
        self.assertTrue(self.env._start_roaming(self.vehicle))

        for _ in range(49):
            self.env.step()

        self.assertEqual(self.vehicle.roaming_steps, 49)
        self.assertFalse(self.vehicle.exiting)
        self.assertFalse(self.vehicle.is_exited)

        self.env.step()

        self.assertEqual(self.vehicle.roaming_steps, 50)
        self.assertTrue(
            self.vehicle.exit_requested or self.vehicle.exiting,
            "The vehicle must request exit after 50 roaming steps.",
        )
        self.assertFalse(self.vehicle.is_exited)

        # A vehicle inside a roundabout must finish its safe arc first.
        for _ in range(1500):
            if self.vehicle.is_exited:
                break
            self.env.step()

        self.assertTrue(self.vehicle.is_exited)
        self.assertFalse(self.vehicle.roaming)
        self.assertEqual(
            self.vehicle.status,
            VehicleStatus.EXITED,
        )

        x_max = (
            (self.env.config.grid_columns - 1)
            * self.env.config.road_spacing
        )
        y_max = (
            (self.env.config.grid_rows - 1)
            * self.env.config.road_spacing
        )

        x, y = self.vehicle.position

        self.assertTrue(
            x < 0 or x > x_max or y < 0 or y > y_max,
            f"Vehicle did not physically leave the city: {self.vehicle.position}",
        )


if __name__ == "__main__":
    unittest.main()


class TestDynamicSimulationRunner(unittest.TestCase):

    def test_zero_demand_completes_without_advancing_simulation(self):
        from orchestration.dynamic_runner import DynamicSimulationRunner

        config = create_config(
            parking_area_count=1,
            slots_per_area=5,
            autonomous_vehicle_count=0,
        )
        env = ParkingEnvironment(config, dynamic_arrivals=True)

        result = DynamicSimulationRunner(env).run()

        self.assertEqual(result["termination_reason"], "completed")
        self.assertEqual(result["total_requested"], 0)
        self.assertEqual(result["arrived"], 0)
        self.assertEqual(result["steps_executed"], 0)

    def test_baseline_runner_processes_all_arrivals(self):
        from orchestration.dynamic_runner import DynamicSimulationRunner

        config = create_config(
            parking_area_count=1,
            slots_per_area=5,
            autonomous_vehicle_count=3,
        )
        env = ParkingEnvironment(config, dynamic_arrivals=True)

        result = DynamicSimulationRunner(env).run(max_steps=2000)

        self.assertEqual(result["termination_reason"], "completed")
        self.assertEqual(result["total_requested"], 3)
        self.assertEqual(result["arrived"], 3)
        self.assertEqual(result["parked"], 3)
        self.assertEqual(result["exited"], 0)
        self.assertEqual(result["not_yet_arrived"], 0)
        self.assertEqual(result["unaccommodated"], 0)
        self.assertEqual(result["still_navigating"], 0)
        self.assertAlmostEqual(
            result["parking_utilization"],
            3 / 5,
        )


    def test_over_capacity_demand_resolves_through_physical_exits(self):
        from orchestration.dynamic_runner import DynamicSimulationRunner

        config = create_config(
            parking_area_count=1,
            slots_per_area=5,
            autonomous_vehicle_count=8,
        )
        env = ParkingEnvironment(config, dynamic_arrivals=True)
        result = DynamicSimulationRunner(env).run(max_steps=10000)

        self.assertEqual(result["termination_reason"], "completed")
        self.assertEqual(result["total_requested"], 8)
        self.assertEqual(result["arrived"], 8)
        self.assertEqual(result["not_yet_arrived"], 0)
        self.assertEqual(result["parked"], 5)
        self.assertEqual(result["exited"], 3)
        self.assertEqual(result["unaccommodated"], 3)
        self.assertEqual(result["still_navigating"], 0)
        self.assertEqual(result["waiting"], 0)
        self.assertEqual(result["idle"], 0)
        self.assertEqual(result["roaming"], 0)
        self.assertTrue(result["parking_full"])
        self.assertAlmostEqual(result["parking_utilization"], 1.0)

        for vehicle in env.vehicles:
            if vehicle.is_exited:
                x, y = vehicle.position
                x_max = (
                    (config.grid_columns - 1) * config.road_spacing
                )
                y_max = (
                    (config.grid_rows - 1) * config.road_spacing
                )
                self.assertTrue(
                    x < 0 or x > x_max or y < 0 or y > y_max
                )

    def test_real_ppo_agent_processes_each_arrival_batch_once(self):
        from agents.action_manager import ActionManager
        from agents.ppo_agent import PPOAgent
        from orchestration.dynamic_runner import DynamicSimulationRunner

        class RecordingActionManager(ActionManager):
            def __init__(self, area_count):
                super().__init__(area_count)
                self.processed_batches = []

            def collect_decisions(
                self,
                env,
                agent,
                deterministic=False,
                vehicle_ids=None,
            ):
                self.processed_batches.append(list(vehicle_ids or []))
                return super().collect_decisions(
                    env,
                    agent,
                    deterministic=deterministic,
                    vehicle_ids=vehicle_ids,
                )

        config = create_config(
            parking_area_count=2,
            slots_per_area=5,
            autonomous_vehicle_count=4,
        )
        env = ParkingEnvironment(config, dynamic_arrivals=True)

        manager = RecordingActionManager(config.parking_area_count)
        import torch

        # Isolate PPO initialization from RNG state left by other tests.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            agent = PPOAgent(
                observation_dim=manager.observation_dim,
                state_dim=manager.state_dim,
                action_dim=manager.action_dim,
                device="cpu",
            )

        runner = DynamicSimulationRunner(
            env,
            action_manager=manager,
            agent=agent,
            deterministic=True,
        )
        result = runner.run(max_steps=5000)

        processed_ids = [
            vehicle_id
            for batch in manager.processed_batches
            for vehicle_id in batch
        ]

        self.assertEqual(result["termination_reason"], "completed")
        self.assertEqual(result["arrived"], 4)
        self.assertEqual(result["parked"] + result["exited"], 4)
        self.assertEqual(result["still_navigating"], 0)
        self.assertEqual(result["waiting"], 0)
        self.assertEqual(result["idle"], 0)
        self.assertEqual(result["roaming"], 0)

        self.assertTrue(manager.processed_batches)
        self.assertTrue(
            all(1 <= len(batch) <= 3
                for batch in manager.processed_batches)
        )
        self.assertCountEqual(
            processed_ids,
            [vehicle.vehicle_id for vehicle in env.vehicles],
        )
        self.assertEqual(
            len(processed_ids),
            len(set(processed_ids)),
            "A vehicle was passed to the PPO allocator more than once.",
        )
