"""Shared actor and centralized critic for cooperative parking allocation."""

import torch
from torch import nn
from torch.distributions import Categorical


class SharedPolicy(nn.Module):
    """Parameter-shared actor with a centralized state-value critic."""

    def __init__(self, observation_dim, state_dim, action_dim, hidden_dim=128):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def distribution(self, observations, action_masks=None):
        logits = self.actor(observations)

        if action_masks is not None:
            action_masks = action_masks.bool()
            if not action_masks.any(dim=-1).all():
                raise ValueError("Every agent must have at least one valid action.")
            logits = logits.masked_fill(~action_masks, -1e9)

        return Categorical(logits=logits)

    def act(self, observations, global_states, action_masks=None,
            deterministic=False):
        distribution = self.distribution(observations, action_masks)

        if deterministic:
            actions = distribution.probs.argmax(dim=-1)
        else:
            actions = distribution.sample()

        log_probabilities = distribution.log_prob(actions)
        values = self.critic(global_states).squeeze(-1)

        return actions, log_probabilities, values

    def evaluate_actions(self, observations, global_states,
                         actions, action_masks=None):
        distribution = self.distribution(observations, action_masks)
        log_probabilities = distribution.log_prob(actions)
        entropy = distribution.entropy()
        values = self.critic(global_states).squeeze(-1)

        return log_probabilities, entropy, values
