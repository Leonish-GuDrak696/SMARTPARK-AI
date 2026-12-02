"""Storage and conversion of completed multi-agent allocation episodes."""


class RolloutBuffer:
    def __init__(self):
        self.records = []

    def add_episode(self, records, rewards):
        if len(records) != len(rewards):
            raise ValueError(
                f"Rollout record/reward mismatch: "
                f"{len(records)} records, {len(rewards)} rewards"
            )

        for record, reward in zip(records, rewards):
            item = dict(record)
            item["reward"] = float(reward)
            self.records.append(item)

    def as_batch(self):
        return {
            "observations": [r["observation"] for r in self.records],
            "global_states": [r["global_state"] for r in self.records],
            "action_masks": [r["action_mask"] for r in self.records],
            "actions": [r["action"] for r in self.records],
            "log_probabilities": [
                r["log_probability"] for r in self.records
            ],
            "rewards": [r["reward"] for r in self.records],
        }

    def clear(self):
        self.records.clear()

    def __len__(self):
        return len(self.records)
