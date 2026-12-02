"""Clipped PPO optimization for the shared multi-agent policy."""

import torch
from torch import nn

from agents.shared_policy import SharedPolicy


class PPOAgent:
    def __init__(
        self,
        observation_dim,
        state_dim,
        action_dim,
        learning_rate=3e-4,
        gamma=0.99,
        clip_epsilon=0.2,
        value_coefficient=0.5,
        entropy_coefficient=0.02,
        epochs=6,
        max_gradient_norm=0.5,
        device=None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.policy = SharedPolicy(
            observation_dim, state_dim, action_dim
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=learning_rate
        )

        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.value_coefficient = value_coefficient
        self.entropy_coefficient = entropy_coefficient
        self.epochs = epochs
        self.max_gradient_norm = max_gradient_norm

    @torch.no_grad()
    def select_action(self, observation, global_state, action_mask,
                      deterministic=False):
        obs = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        state = torch.as_tensor(
            global_state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        mask = torch.as_tensor(
            action_mask, dtype=torch.bool, device=self.device
        ).unsqueeze(0)

        action, log_prob, value = self.policy.act(
            obs, state, mask, deterministic
        )

        return int(action.item()), float(log_prob.item()), float(value.item())

    def update(self, batch):
        """Update actor and critic from completed allocation episodes."""
        if not batch or len(batch["rewards"]) == 0:
            return {"loss": 0.0, "actor_loss": 0.0, "critic_loss": 0.0}

        obs = torch.as_tensor(
            batch["observations"], dtype=torch.float32, device=self.device
        )
        states = torch.as_tensor(
            batch["global_states"], dtype=torch.float32, device=self.device
        )
        masks = torch.as_tensor(
            batch["action_masks"], dtype=torch.bool, device=self.device
        )
        actions = torch.as_tensor(
            batch["actions"], dtype=torch.long, device=self.device
        )
        old_log_probs = torch.as_tensor(
            batch["log_probabilities"], dtype=torch.float32,
            device=self.device
        )
        returns = torch.as_tensor(
            batch["rewards"], dtype=torch.float32, device=self.device
        )

        with torch.no_grad():
            old_values = self.policy.critic(states).squeeze(-1)
            advantages = returns - old_values

            if advantages.numel() > 1:
                advantages = (
                    advantages - advantages.mean()
                ) / (advantages.std(unbiased=False) + 1e-8)

        totals = {"loss": 0.0, "actor_loss": 0.0, "critic_loss": 0.0}

        for _ in range(self.epochs):
            new_log_probs, entropy, values = (
                self.policy.evaluate_actions(
                    obs, states, actions, masks
                )
            )

            ratios = torch.exp(new_log_probs - old_log_probs)

            unclipped = ratios * advantages
            clipped = torch.clamp(
                ratios,
                1.0 - self.clip_epsilon,
                1.0 + self.clip_epsilon,
            ) * advantages

            actor_loss = -torch.minimum(unclipped, clipped).mean()
            critic_loss = nn.functional.smooth_l1_loss(values, returns)
            entropy_bonus = entropy.mean()

            loss = (
                actor_loss
                + self.value_coefficient * critic_loss
                - self.entropy_coefficient * entropy_bonus
            )

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.max_gradient_norm
            )
            self.optimizer.step()

            totals["loss"] += float(loss.detach())
            totals["actor_loss"] += float(actor_loss.detach())
            totals["critic_loss"] += float(critic_loss.detach())

        return {
            key: value / self.epochs
            for key, value in totals.items()
        }
