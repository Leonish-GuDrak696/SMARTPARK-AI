"""Tests for the Batch 3 learning components."""

import unittest
import torch

from config import SimulationConfig
from agents.shared_policy import SharedPolicy
from agents.ppo_agent import PPOAgent
from agents.action_manager import ActionManager
from environment.parking_env import ParkingEnvironment
from training.rollout import RolloutBuffer


class TestSharedPolicy(unittest.TestCase):
    def test_actor_and_critic_output_shapes(self):
        policy = SharedPolicy(15, 18, 4)
        observations = torch.zeros(3, 15)
        states = torch.zeros(3, 18)

        actions, log_probs, values = policy.act(
            observations, states
        )

        self.assertEqual(actions.shape, (3,))
        self.assertEqual(log_probs.shape, (3,))
        self.assertEqual(values.shape, (3,))

    def test_action_mask_is_respected(self):
        policy = SharedPolicy(15, 18, 4)
        observations = torch.zeros(1, 15)
        states = torch.zeros(1, 18)
        mask = torch.tensor([[False, True, False, True]])

        for _ in range(20):
            actions, _, _ = policy.act(
                observations, states, mask
            )
            self.assertIn(actions.item(), [1, 3])


class TestPPOAgent(unittest.TestCase):
    def test_update_changes_policy(self):
        agent = PPOAgent(15, 18, 4, device="cpu")
        before = next(agent.policy.parameters()).detach().clone()

        batch = {
            "observations": [[0.1] * 15, [0.2] * 15],
            "global_states": [[0.1] * 18, [0.2] * 18],
            "action_masks": [[True, True, True, True]] * 2,
            "actions": [0, 1],
            "log_probabilities": [-1.2, -1.2],
            "rewards": [10.0, -2.0],
        }

        result = agent.update(batch)
        after = next(agent.policy.parameters()).detach()

        self.assertIn("loss", result)
        self.assertFalse(torch.equal(before, after))


class TestActionManager(unittest.TestCase):
    def test_observation_dimensions_and_action_mask(self):
        config = SimulationConfig()
        env = ParkingEnvironment(config)
        manager = ActionManager(config.parking_area_count)
        vehicle = env.vehicles[0]

        observation = manager.observation(
            env, vehicle, env.parking_areas[0]
        )

        self.assertEqual(len(observation), manager.observation_dim)
        self.assertEqual(
            len(manager.action_mask(env)),
            config.parking_area_count + 1,
        )

    def test_collection_creates_valid_decisions(self):
        config = SimulationConfig()
        env = ParkingEnvironment(config)
        manager = ActionManager(config.parking_area_count)
        agent = PPOAgent(
            manager.observation_dim, manager.state_dim,
            manager.action_dim, device="cpu"
        )

        records = manager.collect_decisions(env, agent)

        self.assertEqual(len(records), len(env.vehicles))
        for record in records:
            self.assertIn(
                record["action"],
                range(config.parking_area_count + 1),
            )


class TestRolloutBuffer(unittest.TestCase):
    def test_episode_storage(self):
        buffer = RolloutBuffer()
        record = {
            "observation": [0.0] * 15,
            "global_state": [0.0] * 18,
            "action_mask": [True, True, True, True],
            "action": 0,
            "log_probability": -1.0,
        }

        buffer.add_episode([record], [5.0])
        batch = buffer.as_batch()

        self.assertEqual(len(buffer), 1)
        self.assertEqual(batch["rewards"], [5.0])

        buffer.clear()
        self.assertEqual(len(buffer), 0)


if __name__ == "__main__":
    unittest.main()
