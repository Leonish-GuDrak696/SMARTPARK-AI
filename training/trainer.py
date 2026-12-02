"""Training loop for cooperative MAPPO-style parking allocation."""

from dataclasses import replace
from pathlib import Path
import random

import torch

from config import SimulationConfig
from environment.parking_env import ParkingEnvironment
from environment.vehicle import VehicleStatus
from agents.action_manager import ActionManager
from agents.ppo_agent import PPOAgent
from training.rollout import RolloutBuffer
from training.checkpoints import save_checkpoint
from training.evaluator import _finish_simulation


class MAPPOTrainer:
    def __init__(
        self,
        config=None,
        episodes=200,
        update_every=10,
        max_steps=1000,
        checkpoint_dir="models/checkpoints",
        seed=42,
    ):
        self.config = config or SimulationConfig()
        self.config.validate()

        self.episodes = episodes
        self.update_every = update_every
        self.max_steps = max_steps
        self.checkpoint_dir = Path(checkpoint_dir)
        self.seed = seed

        random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.manager = ActionManager(self.config.parking_area_count)
        self.agent = PPOAgent(
            observation_dim=self.manager.observation_dim,
            state_dim=self.manager.state_dim,
            action_dim=self.manager.action_dim,
        )

        self.buffer = RolloutBuffer()
        self.history = []

    def _run_episode(self, episode):
        episode_config = replace(
            self.config, random_seed=self.seed + episode
        )
        env = ParkingEnvironment(episode_config)

        records = self.manager.collect_decisions(
            env, self.agent, deterministic=False
        )

        # Do not call env.run(): that method automatically dispatches
        # waiting vehicles and would bypass the learned allocation policy.
        simulation_result = _finish_simulation(env, self.max_steps)

        max_steps_reached = (
            simulation_result["steps"] >= self.max_steps
            and any(
                v.status == VehicleStatus.NAVIGATING for v in env.vehicles
            )
        )

        rewards = [
            self.manager.calculate_reward(
                env, record["vehicle_id"], max_steps_reached
            )
            for record in records
        ]

        self.buffer.add_episode(records, rewards)

        return {
            "episode": episode + 1,
            "parked": simulation_result["parked"],
            "waiting": simulation_result["waiting"],
            "distance": simulation_result["distance"],
            "blocked_steps": simulation_result["blocked_steps"],
            "mean_reward": (
                sum(rewards) / len(rewards) if rewards else 0.0
            ),
            "steps": simulation_result["steps"],
        }

    def train(self):
        print(f"Training device: {self.agent.device}")
        if self.agent.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")

        for episode in range(self.episodes):
            metrics = self._run_episode(episode)
            self.history.append(metrics)

            should_update = (
                (episode + 1) % self.update_every == 0
                or episode == self.episodes - 1
            )

            if should_update and len(self.buffer):
                update_metrics = self.agent.update(
                    self.buffer.as_batch()
                )
                self.buffer.clear()
                metrics.update(update_metrics)

            if (episode + 1) % 10 == 0 or episode == 0:
                print(
                    f"Episode {episode + 1}/{self.episodes} | "
                    f"Parked: {metrics['parked']} | "
                    f"Waiting: {metrics['waiting']} | "
                    f"Distance: {metrics['distance']:.1f} | "
                    f"Reward: {metrics['mean_reward']:.3f}"
                )

        checkpoint = self.checkpoint_dir / "smartpark_mappo.pt"
        save_checkpoint(
            self.agent,
            checkpoint,
            metadata={
                "episodes": self.episodes,
                "seed": self.seed,
                "algorithm": "shared-actor centralized-critic PPO",
            },
        )

        print(f"Checkpoint saved: {checkpoint}")
        return self.agent, self.history
