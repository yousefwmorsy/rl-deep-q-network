"""Shared CartPole-v1 training loop for W&B sweeps and hyperparameter ablations."""

import glob
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from cartpole_env.dqn import DQNAgent
from cartpole_env.env_utils import choose_device, make_env, state_to_tensor, MAX_STEPS
from cartpole_env.eval_utils import evaluate_and_log

PROJECT, ENTITY, WANDB_MODE = "DQN-cartpole", None, os.getenv("WANDB_MODE", "online")
SEED, OUTPUT_DIR = 42, "runs"
EPISODES, TEST_EPISODES, VIDEO, LOG_EVERY = 400, 100, True, 1
GAMMA, EPS_START, EPS_END, EPS_DECAY = 0.99, 0.9, 0.01, 2500
LR, MEMORY_SIZE, BATCH_SIZE, TAU = 3e-4, 10000, 128, 0.005

device = choose_device()

def default_hp(**overrides):
    hp = dict(gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY,
              lr=LR, memory_size=MEMORY_SIZE, batch_size=BATCH_SIZE, tau=TAU)
    hp.update(overrides)
    return hp


def train_agent(algorithm, episodes, test_episodes, seed, video, run_name=None, **hyperparams):
    """Train one DQN/DDQN sweep trial and log everything to W&B."""
    hp = default_hp(**hyperparams)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    name = run_name or (wandb.run.name if wandb.run else None) or (
        f"{algorithm}-g{hp['gamma']:g}-ed{hp['eps_decay']:g}-lr{hp['lr']:g}-m{hp['memory_size']}-b{hp['batch_size']}"
    )
    name = name.replace(" ", "-")
    train_video = os.path.join(OUTPUT_DIR, "videos", name, "train") if video else None
    test_video = os.path.join(OUTPUT_DIR, "videos", name, "test") if video else None

    train_env = make_env(video_folder=train_video, name_prefix=f"{name}-train",
                         episode_trigger=(lambda ep: ep == 0 or ep == episodes - 1) if video else None)
    agent = DQNAgent(4, 2, device, algorithm=algorithm, **hp)

    durations, started = [], time.time()
    for episode in range(episodes):
        state = state_to_tensor(train_env.reset(seed=seed + episode)[0], device)
        episode_reward = 0.0
        for step in range(MAX_STEPS):
            action = agent.select_action(state)
            obs, reward, terminated, truncated, _ = train_env.step(action.item())
            episode_reward += reward
            done = terminated or truncated
            next_state = None if terminated else state_to_tensor(obs, device)
            agent.push_transition(state, action, next_state, torch.tensor([reward], device=device))
            state = next_state

            metrics = agent.optimize_model()
            agent.soft_update_target()
            if agent.steps_done % LOG_EVERY == 0 or done:
                log = {"train/epsilon": agent.last_epsilon, "train/reward": float(reward), "train/action": action.item(),
                       "train/episode": episode, "train/memory_size": len(agent.memory)}
                if metrics:
                    log.update({f"train/{k}": v for k, v in metrics.items()})
                wandb.log(log, step=agent.steps_done)
            if done:
                break

        durations.append(step + 1)
        window = durations[-100:]
        wandb.log({"episode/index": episode, "episode/duration": durations[-1], "episode/reward": episode_reward,
                   "episode/mean_duration_100": sum(window) / len(window)}, step=agent.steps_done)

    train_seconds = time.time() - started
    train_env.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(durations, alpha=0.4, label="episode duration")
    if len(durations) >= 100:
        means = np.convolve(durations, np.ones(100) / 100, mode="valid")
        ax.plot(range(99, len(durations)), means, label="100-episode mean")
    ax.set(title=f"{algorithm} training on CartPole-v1", xlabel="Episode", ylabel="Duration (steps)")
    ax.legend(); plt.close(fig)

    final_step = agent.steps_done
    wandb.log({"train/learning_curve": wandb.Image(fig),
               "train/total_steps": final_step, "train/seconds": train_seconds}, step=final_step)

    train_videos = sorted(glob.glob(os.path.join(train_video, "*.mp4"))) if video else []
    for i, path in enumerate(train_videos):
        key = "train/agent_video" if i == len(train_videos) - 1 else f"train/agent_video_{i}"
        wandb.log({key: wandb.Video(path, format="mp4")}, step=final_step + 1 + i)

    test_env = make_env(video_folder=test_video, name_prefix=f"{name}-test", episode_trigger=lambda ep: ep == 0)
    results = evaluate_and_log(agent, test_env, name, n_episodes=test_episodes, base_seed=20000 + seed,
                               output_dir=OUTPUT_DIR, step=final_step + len(train_videos) + 1, video_folder=test_video)

    checkpoint_path = os.path.join(OUTPUT_DIR, "checkpoints", f"{name}.pt")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    agent.save(checkpoint_path, config=dict(algorithm=algorithm, environment="CartPole-v1", episodes=episodes,
                                            test_episodes=test_episodes, seed=seed, device=str(device), **hp))

    artifact = wandb.Artifact(f"cartpole-{algorithm}-{name}", type="model",
                              metadata={"algorithm": algorithm, "mean_test_duration": results["mean"], "train_seconds": train_seconds})
    artifact.add_file(checkpoint_path)
    wandb.log_artifact(artifact)
    wandb.summary.update({"train/seconds": train_seconds, "train/total_steps": final_step,
                          "test/mean_duration": results["mean"], "test/std_duration": results["std"],
                          "test/median_duration": results["median"], "model/checkpoint": os.path.basename(checkpoint_path)})
    wandb.finish()

    print(f"{algorithm}: mean {results['mean']:.1f} +/- {results['std']:.1f} over {test_episodes} tests ({train_seconds:.1f}s)")