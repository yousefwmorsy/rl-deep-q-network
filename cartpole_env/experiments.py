"""Reusable experiment entry points for the CartPole-v1 lab.

Each runner initialises a W&B run and calls the shared training loop in
`train_utils.py`, which also performs the required 100-episode test evaluation.
W&B stays online by default; set WANDB_MODE=offline in the environment for local-only logs.
"""

import wandb

from cartpole_env.train_utils import (
    BATCH_SIZE, ENTITY, EPISODES, EPS_DECAY, GAMMA, LR, MEMORY_SIZE, PROJECT, SEED,
    TAU, TEST_EPISODES, VIDEO, WANDB_MODE, device, train_agent,
)

HYPERPARAMS = dict(gamma=GAMMA, eps_decay=EPS_DECAY, lr=LR, memory_size=MEMORY_SIZE,
                   batch_size=BATCH_SIZE, tau=TAU)
DQN_BASELINE = dict(algorithm="dqn", **HYPERPARAMS)
DDQN_BASELINE = dict(algorithm="ddqn", **HYPERPARAMS)

ABLATION_GRID = {
    "gamma": [0.90, 0.95, 0.99],
    "eps_decay": [500, 1000, 2500],
    "lr": [1e-4, 3e-4, 1e-3],
    "memory_size": [2000, 10000, 20000],
    "batch_size": [32, 64, 128],
    "tau": [0.001, 0.005, 0.01],
}


def run_trial(name, job_type, tags, **hyperparams):
    """Initialise W&B and train+evaluate one agent with the given hyperparameters."""
    config = dict(hyperparams, episodes=EPISODES, test_episodes=TEST_EPISODES,
                  seed=SEED, device=str(device), video=VIDEO)
    wandb.init(project=PROJECT, entity=ENTITY, name=name, mode=WANDB_MODE,
               job_type=job_type, tags=tags, config=config)
    train_agent(episodes=EPISODES, test_episodes=TEST_EPISODES, seed=SEED,
                video=VIDEO, run_name=name, **hyperparams)


def run_dqn_baseline():
    """Train and evaluate the vanilla one-network DQN baseline."""
    run_trial("dqn-baseline", job_type="baseline", tags=["baseline", "dqn"], **DQN_BASELINE)


def ablation_combinations():
    """Yield one-factor DDQN settings, skipping repeated baseline configurations."""
    seen = set()
    for factor, values in ABLATION_GRID.items():
        for value in values:
            config = dict(DDQN_BASELINE, **{factor: value})
            key = tuple(sorted(config.items()))
            if key in seen:
                continue
            seen.add(key)
            yield factor, value


def run_ablation(factor, value):
    """Train and evaluate one DDQN ablation, holding every other value fixed."""
    if factor not in ABLATION_GRID or value not in ABLATION_GRID[factor]:
        raise ValueError(f"Unknown ablation setting: {factor}={value}")
    config = dict(DDQN_BASELINE, **{factor: value})
    name = f"ablation-{factor}-{value:g}"
    run_trial(name, job_type="ablation", tags=["ablation", "ddqn"], **config)


def run_all_ablations():
    """Train and evaluate every one-factor DDQN ablation sequentially."""
    for factor, value in ablation_combinations():
        print(f"Running {factor}={value:g}")
        run_ablation(factor, value)
