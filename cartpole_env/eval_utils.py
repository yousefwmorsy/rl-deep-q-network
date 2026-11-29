"""100-episode test evaluation and W&B logging."""

import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

from cartpole_env.env_utils import run_test_episodes


def evaluate_and_log(agent, test_env, run_name, n_episodes=100, base_seed=10000,
                     output_dir="runs", step=None, video_folder=None, max_steps=None):
    durations, rewards = run_test_episodes(agent, test_env, n_episodes, base_seed, max_steps)
    # Close here so RecordVideo finalises the mp4 before we upload it.
    test_env.close()
    durations = np.asarray(durations)
    episodes = np.arange(n_episodes)

    # `step` keeps all logs in this run on one monotonic x-axis. When it is None
    # (checkpoint evaluation) let W&B auto-increment as usual.
    def log(data, offset=0):
        if step is None:
            wandb.log(data)
        else:
            wandb.log(data, step=step + offset)

    # Per-episode scalars: W&B draws these as a normal line chart in "Charts".
    for episode, duration, reward in zip(episodes, durations, rewards):
        log({"test/episode_duration": int(duration), "test/episode_reward": float(reward)}, episode)

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{run_name}_test_durations.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "duration", "reward"])
        writer.writerows(zip(episodes.tolist(), durations.tolist(), rewards))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(durations, bins=20, color="steelblue", edgecolor="black")
    ax.axvline(durations.mean(), color="red", linestyle="--", label=f"mean = {durations.mean():.1f}")
    ax.set(title=f"Test episode duration ({n_episodes} episodes)", xlabel="Duration (steps)", ylabel="Count")
    ax.legend()
    figure_path = os.path.join(output_dir, f"{run_name}_test_duration_histogram.png")
    fig.savefig(figure_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    # A plotted figure always renders, independent of W&B's custom-chart panels.
    line_path = os.path.join(output_dir, f"{run_name}_test_duration_per_episode.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(episodes, durations, marker="o", markersize=3, linewidth=1)
    ax.set(title="Test duration per episode", xlabel="Test episode", ylabel="Duration (steps)")
    fig.savefig(line_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    table = wandb.Table(columns=["episode", "duration", "reward"],
                        data=list(zip(episodes.tolist(), durations.tolist(), rewards)))
    log({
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
        "test/duration_per_episode_figure": wandb.Image(line_path),
        "test/max_steps": int(max_steps) if max_steps is not None else int(durations.max()),
    }, n_episodes)

    wandb.save(csv_path)
    wandb.save(figure_path)
    wandb.save(line_path)

    video_paths = []
    if video_folder:
        video_paths = sorted(glob.glob(os.path.join(video_folder, "*.mp4")))
        for video_path in video_paths:
            log({"test/agent_video": wandb.Video(video_path, format="mp4")}, n_episodes + 1)

    return {"durations": durations.tolist(), "rewards": rewards, "mean": float(durations.mean()),
            "std": float(durations.std()), "median": float(np.median(durations)),
            "min": int(durations.min()), "max": int(durations.max()),
            "csv_path": csv_path, "figure_path": figure_path,
            "line_path": line_path, "video_paths": video_paths}
