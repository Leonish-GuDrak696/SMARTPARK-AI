import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HISTORY_FILE = ROOT / "models/checkpoints/sumo_pilot_100/training_history.json"
EVALUATION_FILE = ROOT / "results/graphs/evaluation_summary.csv"
OUTPUT = ROOT / "results/graphs/four_map_analysis"

MAPS = ["grid_44", "organic_42", "organic_43", "radial_44"]
COLORS = {
    "grid_44": "#2878B5",
    "organic_42": "#E07A25",
    "organic_43": "#31965B",
    "radial_44": "#9567B4",
}


def load_history():
    with HISTORY_FILE.open() as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = data.get("episodes", data.get("history", []))

    df = pd.DataFrame(data)
    df = df[df["scenario"].isin(MAPS)].copy()
    df["episode"] = pd.to_numeric(df["episode"], errors="coerce")
    return df.sort_values("episode")


def save_training_plot(df, metric, title, ylabel, filename, rolling=False):
    fig, ax = plt.subplots(figsize=(11, 6))

    for scenario in MAPS:
        part = df[df["scenario"] == scenario].sort_values("episode")
        if metric not in part.columns or part[metric].notna().sum() == 0:
            continue

        x = part["episode"].to_numpy()
        y = pd.to_numeric(part[metric], errors="coerce").to_numpy(dtype=float)

        ax.plot(
            x, y,
            color=COLORS[scenario],
            alpha=0.25 if rolling else 0.85,
            linewidth=1.2,
            label=f"{scenario} raw",
        )

        if rolling:
            smooth = pd.Series(y).rolling(5, min_periods=1).mean()
            ax.plot(
                x, smooth,
                color=COLORS[scenario],
                linewidth=2.5,
                label=f"{scenario} 5-episode average",
            )

    ax.set_title(title)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=180)
    plt.close(fig)


def save_evaluation_plot(df, metric, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(df))
    width = 0.36

    ax.bar(x - width / 2, df[f"baseline_{metric}"], width, label="Baseline")
    ax.bar(x + width / 2, df[f"ppo_{metric}"], width, label="PPO")

    ax.set_xticks(x)
    ax.set_xticklabels(df["scenario"], rotation=15)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    history = load_history()
    evaluation = pd.read_csv(EVALUATION_FILE)
    evaluation = evaluation[evaluation["scenario"].isin(MAPS)].copy()

    evaluation["scenario"] = pd.Categorical(
        evaluation["scenario"], categories=MAPS, ordered=True
    )
    evaluation = evaluation.sort_values("scenario")

    if history.empty:
        raise RuntimeError("No pilot training episodes found for the four selected maps.")

    if len(evaluation) != 4:
        raise RuntimeError(
            f"Expected evaluation results for all four maps; found {len(evaluation)}."
        )

    save_training_plot(
        history, "mean_reward",
        "PPO Training Reward — Four Showcase Maps",
        "Mean episode reward",
        "01_training_reward.png",
        rolling=True,
    )

    save_training_plot(
        history, "completion_rate",
        "PPO Training Completion Rate — Four Showcase Maps",
        "Completion rate",
        "02_training_completion.png",
    )

    save_evaluation_plot(
        evaluation, "completion_pct",
        "Baseline vs PPO — Completion Rate",
        "Completed vehicles (%)",
        "03_evaluation_completion.png",
    )

    save_evaluation_plot(
        evaluation, "blocked",
        "Baseline vs PPO — Blocked Ticks",
        "Blocked ticks (lower is better)",
        "04_evaluation_blocked_ticks.png",
    )

    save_evaluation_plot(
        evaluation, "waiting",
        "Baseline vs PPO — Waiting Ticks",
        "Waiting ticks (lower is better)",
        "05_evaluation_waiting_ticks.png",
    )

    print("\nFOUR-MAP ANALYSIS COMPLETE")
    print(f"Maps: {', '.join(MAPS)}")
    print(f"Training episodes included: {len(history)}")
    print(f"Evaluation maps included: {len(evaluation)}")
    print(f"Graphs saved to: {OUTPUT}")

    for path in sorted(OUTPUT.glob("*.png")):
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
