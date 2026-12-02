"""Save and load policy checkpoints."""

from pathlib import Path
import torch


def save_checkpoint(agent, path, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "policy_state_dict": agent.policy.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "metadata": metadata or {},
    }, path)

    return path


def load_checkpoint(agent, path):
    checkpoint = torch.load(
        path, map_location=agent.device, weights_only=False
    )
    agent.policy.load_state_dict(checkpoint["policy_state_dict"])

    if "optimizer_state_dict" in checkpoint:
        agent.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    return checkpoint.get("metadata", {})
