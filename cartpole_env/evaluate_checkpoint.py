"""Evaluate a saved checkpoint on 100 CartPole-v1 test episodes.

Results are written to `evaluations/`, separate from the original sweep/ablation outputs.
W&B logging remains online by default; set WANDB_MODE=offline for local-only logs.
"""

import argparse
import os

import torch
import wandb

from cartpole_env.dqn import DQNAgent
from cartpole_env.env_utils import choose_device, make_env
from cartpole_env.eval_utils import evaluate_and_log
from cartpole_env.train_utils import (
    BATCH_SIZE, ENTITY, EPS_DECAY, EPS_END, EPS_START, GAMMA, LR, MEMORY_SIZE, PROJECT,
    SEED, TAU, VIDEO, WANDB_MODE,
)


def evaluate_checkpoint(path, n_episodes=100, output_dir="evaluations", video=VIDEO, run_name=None):
    """Load a checkpoint, run greedy test episodes, and log CSV/figures/video to W&B."""
    device = choose_device()
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = payload.get("config", {})

    agent = DQNAgent(
        4, 2, device,
        algorithm=cfg.get("algorithm", "dqn"),
        gamma=cfg.get("gamma", GAMMA),
        eps_start=cfg.get("eps_start", EPS_START),
        eps_end=cfg.get("eps_end", EPS_END),
        eps_decay=cfg.get("eps_decay", EPS_DECAY),
        lr=cfg.get("lr", LR),
        memory_size=cfg.get("memory_size", MEMORY_SIZE),
        batch_size=cfg.get("batch_size", BATCH_SIZE),
        tau=cfg.get("tau", TAU),
    )
    agent.load(path, device=device)

    run_name = run_name or f"eval-{os.path.splitext(os.path.basename(path))[0]}"
    video_folder = os.path.join(output_dir, "videos", run_name, "test") if video else None
    test_env = make_env(video_folder=video_folder, name_prefix=f"{run_name}-test",
                        episode_trigger=lambda ep: ep == 0)

    wandb.init(project=PROJECT, entity=ENTITY, name=run_name, mode=WANDB_MODE,
               job_type="evaluation", tags=["evaluation", cfg.get("algorithm", "dqn")],
               config=dict(cfg, checkpoint=path, test_episodes=n_episodes, device=str(device)))
    results = evaluate_and_log(agent, test_env, run_name, n_episodes=n_episodes,
                               base_seed=20000 + int(cfg.get("seed", SEED)),
                               output_dir=output_dir, step=None, video_folder=video_folder)
    wandb.summary.update({"test/mean_duration": results["mean"], "test/std_duration": results["std"]})
    wandb.finish()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, n_episodes=args.episodes, video=not args.no_video)
    print(f"mean {result['mean']:.1f} +/- {result['std']:.1f} over {args.episodes} tests")
