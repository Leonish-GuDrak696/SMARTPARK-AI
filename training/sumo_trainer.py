"""PPO training for the SUMO-native parking environment.

This is deliberately separate from the legacy grid MAPPOTrainer.
"""

import argparse
import json
import random
from pathlib import Path

import torch

from agents.ppo_agent import PPOAgent
from agents.sumo_action_manager import SUMOActionManager
from environment.city_scenario import load_city_scenario
from environment.network_parking_env import NetworkParkingEnvironment
from training.checkpoints import save_checkpoint, load_checkpoint
from training.rollout import RolloutBuffer


class SUMOPPOTrainer:
    def __init__(
        self,
        scenarios,
        demand_profile="normal",
        episodes=100,
        max_ticks=5000,
        update_every=16,
        checkpoint_dir="models/checkpoints/sumo",
        seed=42,
        resume=None,
        device=None,
    ):
        self.scenario_paths = tuple(str(Path(p)) for p in scenarios)
        if not self.scenario_paths:
            raise ValueError("At least one SUMO scenario is required")

        self.demand_profile = demand_profile
        self.episodes = int(episodes)
        self.max_ticks = int(max_ticks)
        self.update_every = int(update_every)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.seed = int(seed)

        if self.episodes <= 0 or self.max_ticks <= 0 or self.update_every <= 0:
            raise ValueError("episodes, max_ticks and update_every must be positive")

        map_count = len(self.scenario_paths)
        if self.episodes % map_count != 0:
            raise ValueError(
                f"Episode count must be divisible by map count ({map_count}) "
                "to preserve balanced map exposure."
            )
        if self.update_every % map_count != 0:
            raise ValueError(
                f"update_every must be divisible by map count ({map_count}) "
                "to keep every PPO update balanced."
            )

        random.seed(self.seed)
        self.schedule_rng = random.Random(self.seed + 1009)

        self.episode_scenarios = []
        while len(self.episode_scenarios) < self.episodes:
            cycle = list(self.scenario_paths)
            self.schedule_rng.shuffle(cycle)
            self.episode_scenarios.extend(cycle)

        self.episode_scenarios = self.episode_scenarios[:self.episodes]
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        first_scenario = load_city_scenario(self.scenario_paths[0])
        self.manager = SUMOActionManager(first_scenario, self.max_ticks)
        self.agent = PPOAgent(
            observation_dim=self.manager.observation_dim,
            state_dim=self.manager.state_dim,
            action_dim=self.manager.action_dim,
            device=device,
        )

        if resume:
            metadata = load_checkpoint(self.agent, resume)
            print(f"Loaded training weights and optimizer: {resume}")
            print(
                "Resume mode: warm start. Episode schedule and history "
                "start a new run; this is not an exact interrupted-run resume."
            )
            if metadata:
                print(f"Checkpoint metadata: {metadata}")

        self.buffer = RolloutBuffer()
        self.history = []

    def _run_episode(self, episode):
        scenario_path = self.episode_scenarios[episode]
        scenario = load_city_scenario(scenario_path)

        lot_ids = tuple(sorted(item.lot_id for item in scenario.parking_lots))
        if lot_ids != self.manager.lot_ids:
            raise ValueError(
                "All training scenarios must have the same parking-lot IDs "
                "and therefore the same PPO action space."
            )

        # Rebuild scenario-specific observation metadata for this episode.
# The PPO network remains shared across all scenarios.
        self.manager = SUMOActionManager(scenario, self.max_ticks)

        if (
            self.manager.observation_dim != self.agent.policy.actor[0].in_features
            or self.manager.state_dim != self.agent.policy.critic[0].in_features
            or self.manager.action_dim != self.agent.policy.actor[-1].out_features
            ):
            raise ValueError(f"Incompatible PPO dimensions for scenario {scenario.scenario_id}")

        env = NetworkParkingEnvironment(
            scenario,
            demand_profile=self.demand_profile,
        )
        env.lot_selector = lambda arrival, candidates: (
            self.manager.choose_candidate(
                env, arrival, candidates, self.agent
            )
        )

        env.run(self.max_ticks)
        accounting = self.manager.episode_accounting(env)
        rewards = accounting["decision_rewards"]
        self.buffer.add_episode(self.manager.records, rewards)
        lifecycle = accounting["summary"]

        summary = env.summary()
        counts = summary["status_counts"]
        total_blocked = sum(v.blocked_ticks for v in env.vehicles.values())
        total_waiting = sum(v.waiting_ticks for v in env.vehicles.values())
        total_distance = sum(v.distance_travelled for v in env.vehicles.values())
        decisions = len(self.manager.records)

        return {
            "episode": episode + 1,
            "scenario": scenario.scenario_id,
            "profile": self.demand_profile,
            "ticks": env.tick,
            "vehicles": len(env.vehicles),
            "departed": counts.get("departed", 0),
            "parked": counts.get("parked", 0),
            "queued": counts.get("queued", 0),
            "inbound": counts.get("inbound", 0),
            "outbound": counts.get("outbound", 0),
            "rejected": counts.get("rejected", 0),
            "blocked_ticks": total_blocked,
            "waiting_ticks": total_waiting,
            "distance": round(total_distance, 2),
            "decisions": decisions,
            "mean_reward": (
                sum(rewards) / len(rewards) if rewards else 0.0
            ),
            "lifecycle_completed": lifecycle["completed"],
            "lifecycle_incomplete": lifecycle["incomplete"],
            "lifecycle_rejected": lifecycle["rejected"],
            "vehicles_without_decisions": lifecycle["without_decisions"],
            "completion_rate": lifecycle["completion_rate"],
            "mean_lifecycle_reward": lifecycle["mean_lifecycle_reward"],
            "reward_component_totals": lifecycle["reward_component_totals"],
        }

    def train(self):
        print(f"SUMO PPO device: {self.agent.device}")
        print(f"Scenarios: {len(self.scenario_paths)}")
        print(
            f"Profile: {self.demand_profile} | Episodes: {self.episodes} | "
            f"Tick limit: {self.max_ticks}"
        )
        print(
            f"Balanced shuffled cycles | PPO update every "
            f"{self.update_every} episodes | Seed: {self.seed}"
        )

        for episode in range(self.episodes):
            metrics = self._run_episode(episode)
            self.history.append(metrics)

            should_update = (
                (episode + 1) % self.update_every == 0
                or episode == self.episodes - 1
            )
            if should_update and len(self.buffer):
                update_metrics = self.agent.update(self.buffer.as_batch())
                self.buffer.clear()
                metrics.update(update_metrics)
                self._save_checkpoint(episode + 1)

            self._write_history()

            if episode == 0 or (episode + 1) % 5 == 0:
                print(
                    f"Episode {episode + 1}/{self.episodes} "
                    f"| {metrics['scenario']} "
                    f"| departed={metrics['departed']}/{metrics['vehicles']} "
                    f"| queued={metrics['queued']} "
                    f"| blocked_ticks={metrics['blocked_ticks']} "
                    f"| reward={metrics['mean_reward']:.3f}"
                )

        self._save_checkpoint(self.episodes)
        self._write_history()
        return self.agent, self.history

    def _save_checkpoint(self, episodes_completed):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = self.checkpoint_dir / "smartpark_sumo_ppo.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")

        save_checkpoint(
            self.agent,
            temporary,
            metadata={
                "algorithm": "SUMO PPO lot allocation",
                "episodes": self.episodes,
                "episodes_completed": episodes_completed,
                "seed": self.seed,
                "update_every": self.update_every,
                "demand_profile": self.demand_profile,
                "scenario_paths": list(self.scenario_paths),
                "scenario_schedule": self.episode_scenarios,
                "observation_dim": self.manager.observation_dim,
                "action_dim": self.manager.action_dim,
                "reward_blocked_tick": -0.10,
                "reward_waiting_tick": -0.02,
                "resume_semantics": "warm_start_only",
            },
        )
        temporary.replace(checkpoint)
        print(f"Checkpoint saved after episode {episodes_completed}: {checkpoint}")

    def _write_history(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        history_path = self.checkpoint_dir / "training_history.json"
        temporary = history_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.history, indent=2), encoding="utf-8"
        )
        temporary.replace(history_path)


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO parking allocation on SUMO-native scenarios."
    )
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--profile", default="normal",
                        choices=("low", "normal", "peak"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-ticks", type=int, default=5000)
    parser.add_argument("--update-every", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir",
                        default="models/checkpoints/sumo")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    scenarios = args.scenarios
    if scenarios is None:
        root = Path("data/scenarios/generated")
        if not root.exists():
            root = Path("data/scenarios")
        scenarios = sorted(
            str(path) for path in root.glob("*.json")
            if path.name != "manifest.json"
        )

    if not scenarios:
        parser.error("No scenario JSON files were found.")

    trainer = SUMOPPOTrainer(
        scenarios=scenarios,
        demand_profile=args.profile,
        episodes=args.episodes,
        max_ticks=args.max_ticks,
        update_every=args.update_every,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        resume=args.resume,
        device=args.device,
    )
    trainer.train()


if __name__ == "__main__":
    main()
