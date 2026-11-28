"""100-episode test evaluation and W&B logging."""

import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

from env_utils import run_test_episodes


def evaluate_and_log(agent, test_env, run_name, n_episodes=100, base_seed=10000,
                     output_dir="runs", step=None, video_folder=None):
    durations, rewards = run_test_episodes(agent, test_env, n_episodes, base_seed)
    durations = np.asarray(durations)

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{run_name}_test_durations.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "duration", "reward"])
        writer.writerows(zip(range(n_episodes), durations.tolist(), rewards))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(durations, bins=20, color="steelblue", edgecolor="black")
    ax.axvline(durations.mean(), color="red", linestyle="--", label=f"mean = {durations.mean():.1f}")
    ax.set(title=f"Test episode duration ({n_episodes} episodes)", xlabel="Duration (steps)", ylabel="Count")
    ax.legend()
    figure_path = os.path.join(output_dir, f"{run_name}_test_duration_histogram.png")
    fig.savefig(figure_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    table = wandb.Table(columns=["episode", "duration", "reward"],
                        data=list(zip(range(n_episodes), durations.tolist(), rewards)))
    log = {
        "test/mean_duration": float(durations.mean()),
        "test/std_duration": float(durations.std()),
        "test/median_duration": float(np.median(durations)),
        "test/min_duration": int(durations.min()),
        "test/max_duration": int(durations.max()),
        "test/duration_hist": wandb.Histogram(durations),
        "test/duration_histogram_plot": wandb.plot.histogram(table, "duration", title="Test episode duration"),
        "test/duration_per_episode": wandb.plot.line(table, "episode", "duration", title="Test duration per episode"),
        "test/results_table": table,
        "test/duration_figure": wandb.Image(figure_path),
    }
    wandb.log(log, step=step) if step is not None else wandb.log(log)
    wandb.save(csv_path)
    wandb.save(figure_path)

    if video_folder:
        for path in sorted(glob.glob(os.path.join(video_folder, "*.mp4"))):
            wandb.log({"test/agent_video": wandb.Video(path, format="mp4")})

    return {"durations": durations.tolist(), "rewards": rewards, "mean": float(durations.mean()),
            "std": float(durations.std()), "median": float(np.median(durations)),
            "min": int(durations.min()), "max": int(durations.max()),
            "csv_path": csv_path, "figure_path": figure_path}
