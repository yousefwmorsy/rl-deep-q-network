"""Reusable experiment entry points for the CartPole/Acrobot/MountainCar labs."""

from functools import partial

import wandb

from cartpole_env.env_utils import env_spec
from cartpole_env.train_utils import (
    BATCH_SIZE, ENTITY, EPS_DECAY, GAMMA, LR, MEMORY_SIZE, PROJECT, SEED, TAU,
    TEST_EPISODES, VIDEO, WANDB_MODE, device, train_agent,
)

COMMON_GRID = {
    "gamma": [0.90, 0.95, 0.99],
    "eps_decay": [500, 1000, 2500],
    "lr": [1e-4, 3e-4, 1e-3],
    "memory_size": [2000, 10000, 20000],
    "batch_size": [32, 64, 128],
    "tau": [0.001, 0.005, 0.01],
}

ENV_CONFIGS = {
    "CartPole-v1": {
        "project": PROJECT,
        "output_dir": "runs",
        "episodes": 400,
        "test_episodes": TEST_EPISODES,
        "baseline": dict(gamma=GAMMA, eps_decay=EPS_DECAY, lr=LR,
                         memory_size=MEMORY_SIZE, batch_size=BATCH_SIZE, tau=TAU),
        "grid": COMMON_GRID,
    },
    "Acrobot-v1": {
        "project": "DQN-acrobot",
        "output_dir": "runs_acrobot",
        "episodes": 500,
        "test_episodes": TEST_EPISODES,
        "baseline": dict(gamma=0.99, eps_decay=1000, lr=1e-3,
                         memory_size=10000, batch_size=64, tau=0.01),
        "grid": COMMON_GRID,
    },
    "MountainCar-v0": {
        "project": "DQN-mountaincar",
        "output_dir": "runs_mountaincar",
        "episodes": 500,
        "test_episodes": TEST_EPISODES,
        "baseline": dict(gamma=0.99, eps_decay=2500, lr=1e-3,
                         memory_size=10000, batch_size=64, tau=0.01),
        "grid": COMMON_GRID,
    },
}


def config_for(env_id):
    if env_id not in ENV_CONFIGS:
        raise ValueError(f"Unknown environment: {env_id}")
    return ENV_CONFIGS[env_id]


def run_trial(env_id, name, job_type, tags, **hyperparams):
    """Initialise W&B and train+evaluate one agent with the given hyperparameters."""
    spec = config_for(env_id)
    env_meta = env_spec(env_id)
    hp = dict(hyperparams)
    algorithm = hp.pop("algorithm")
    cfg = dict(hp, algorithm=algorithm, environment=env_id, episodes=spec["episodes"],
               test_episodes=spec["test_episodes"], seed=SEED, device=str(device),
               max_steps=env_meta["max_steps"], objective=env_meta["objective"], video=VIDEO)
    wandb.init(project=spec["project"], entity=ENTITY, name=name, mode=WANDB_MODE,
               job_type=job_type, tags=tags, config=cfg)
    train_agent(algorithm=algorithm, episodes=spec["episodes"],
                test_episodes=spec["test_episodes"], seed=SEED, video=VIDEO,
                env_id=env_id, max_steps=env_meta["max_steps"],
                output_dir=spec["output_dir"], run_name=name, **hp)


def run_env_dqn_baseline(env_id):
    """Train and evaluate the vanilla one-network DQN baseline for an environment."""
    hp = dict(algorithm="dqn", **config_for(env_id)["baseline"])
    run_trial(env_id, f"dqn-baseline-{env_spec(env_id)['slug']}",
              job_type="baseline", tags=["baseline", "dqn"], **hp)


def env_ablation_combinations(env_id):
    """Yield one-factor settings, skipping repeated baseline configurations."""
    baseline = dict(algorithm="ddqn", **config_for(env_id)["baseline"])
    seen = set()
    for factor, values in config_for(env_id)["grid"].items():
        for value in values:
            cfg = dict(baseline, **{factor: value})
            key = tuple(sorted(cfg.items()))
            if key in seen:
                continue
            seen.add(key)
            yield factor, value


def run_env_ablation(env_id, factor, value):
    """Train and evaluate one DDQN ablation, holding every other value fixed."""
    grid = config_for(env_id)["grid"]
    if factor not in grid or value not in grid[factor]:
        raise ValueError(f"Unknown ablation setting for {env_id}: {factor}={value}")
    hp = dict(algorithm="ddqn", **config_for(env_id)["baseline"])
    hp[factor] = value
    name = f"ablation-{env_spec(env_id)['slug']}-{factor}-{value:g}"
    run_trial(env_id, name, job_type="ablation", tags=["ablation", "ddqn"], **hp)


def run_env_all_ablations(env_id):
    """Train and evaluate every one-factor DDQN ablation sequentially."""
    for factor, value in env_ablation_combinations(env_id):
        print(f"Running {env_id} {factor}={value:g}")
        run_env_ablation(env_id, factor, value)


def run_env_sweep(env_id, count=10):
    """Run a random W&B sweep for an environment, maximising its test score."""
    spec = config_for(env_id)
    env_meta = env_spec(env_id)
    sweep_config = {
        "name": f"{env_meta['slug']}-dqn-ddqn-sweep",
        "method": "random",
        "run_cap": count,
        "metric": {"name": "test/score", "goal": "maximize"},
        "parameters": {
            "algorithm": {"values": ["dqn", "ddqn"]},
            "gamma": {"values": spec["grid"]["gamma"]},
            "eps_decay": {"values": spec["grid"]["eps_decay"]},
            "lr": {"values": spec["grid"]["lr"]},
            "memory_size": {"values": spec["grid"]["memory_size"]},
            "batch_size": {"values": spec["grid"]["batch_size"]},
            "episodes": {"value": spec["episodes"]},
            "test_episodes": {"value": spec["test_episodes"]},
            "tau": {"value": spec["baseline"]["tau"]},
            "video": {"value": True},
        },
    }

    def sweep_train():
        wandb.init(project=spec["project"], entity=ENTITY, mode=WANDB_MODE, job_type="sweep")
        cfg = dict(wandb.config)
        train_agent(algorithm=cfg.pop("algorithm"), episodes=cfg.pop("episodes", spec["episodes"]),
                    test_episodes=cfg.pop("test_episodes", spec["test_episodes"]),
                    seed=SEED, video=cfg.pop("video", True), env_id=env_id,
                    max_steps=env_meta["max_steps"], output_dir=spec["output_dir"], **cfg)

    sweep_id = wandb.sweep(sweep=sweep_config, project=spec["project"], entity=ENTITY)
    print("Sweep:", f"https://wandb.ai/{ENTITY or '<entity>'}/{spec['project']}/sweeps/{sweep_id}")
    wandb.agent(sweep_id, function=sweep_train, count=count)
    return sweep_id


# Backwards-compatible CartPole entry points used by cartpole_lab.ipynb and ablation.py.
run_dqn_baseline = partial(run_env_dqn_baseline, "CartPole-v1")
ablation_combinations = partial(env_ablation_combinations, "CartPole-v1")
run_ablation = partial(run_env_ablation, "CartPole-v1")
run_all_ablations = partial(run_env_all_ablations, "CartPole-v1")
