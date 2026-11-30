import argparse, time
import numpy as np
import torch
import gymnasium as gym
import wandb
from agent import Agent
from config import CONFIGS
import os
from shaping import EnergyShaping

def train(env_name, double, overrides=None, run_name=None, tags=None):
    cfg = dict(CONFIGS[env_name])
    cfg.update(overrides or {})
    algo = "DDQN" if double else "DQN"

    run = wandb.run or wandb.init(   # reuse the run if a sweep agent already started it
        project="rl-assignment3-dqn",
        group=env_name,
        name=run_name or f"{algo}-{env_name}",
        tags=tags,
        config={**cfg, "env": env_name, "algo": algo},
    )
    
    cfg.update({k: v for k, v in dict(wandb.config).items() if k in cfg})
    wandb.config.update({k: v for k, v in cfg.items() if k not in wandb.config})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = gym.make(env_name)
    if cfg.get("shaping"):
        env = EnergyShaping(env, scale=cfg.get("shaping_scale", 10.0), gamma=cfg["gamma"])
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = Agent(state_dim, action_dim, cfg, double=double, device=device)

    wandb.define_metric("episode")
    wandb.define_metric("train/*", step_metric="episode")

    recent_rewards = []
    best_avg = -float("inf")
    if run_name:
        tag = run_name
    elif getattr(run, "sweep_id", None):      # sweep runs get unique files, never overwrite baseline
        tag = f"{algo}-{env_name}-sweep-{run.id}"
    else:
        tag = f"{algo}-{env_name}"
    os.makedirs("models", exist_ok=True)
    best_path = f"models/{tag}_best.pt"
    start = time.time()

    for ep in range(cfg["episodes"]):
        state, _ = env.reset(seed=ep)
        ep_reward, ep_raw, ep_len, losses = 0.0, 0.0, 0, []
        done = False

        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, info = env.step(action)

            loss = agent.step(state, action, reward, next_state, terminated)
            if loss is not None:
                losses.append(loss)

            state = next_state
            ep_reward += reward                              # what the agent learns from
            ep_raw += info.get("raw_reward", reward)         # real env reward
            ep_len += 1
            done = terminated or truncated

        agent.decay_epsilon()
        recent_rewards.append(ep_raw)                        # judge on the REAL reward

        wandb.log({
            "episode": ep,
            "train/reward": ep_raw,
            "train/shaped_reward": ep_reward,
            "train/duration": ep_len,
            "train/reward_avg100": np.mean(recent_rewards[-100:]),
            "train/epsilon": agent.epsilon,
            "train/loss": np.mean(losses) if losses else 0.0,
            "train/elapsed_sec": time.time() - start,
        })

        avg100 = np.mean(recent_rewards[-100:])
        if ep >= 100 and avg100 > best_avg:      # wait for a full 100-episode window
            best_avg = avg100
            torch.save(agent.online.state_dict(), best_path)

    train_time = time.time() - start

    path = f"models/{tag}_final.pt"
    torch.save(agent.online.state_dict(), path)
    if best_avg == -float("inf"):              # run too short to have a full window
        torch.save(agent.online.state_dict(), best_path)
        best_avg = np.mean(recent_rewards[-100:])

    wandb.summary["train_time_sec"] = train_time
    wandb.summary["best_reward_avg100"] = float(best_avg)
    wandb.summary["final_reward_avg100"] = float(np.mean(recent_rewards[-100:]))

    env.close()
    run.finish()
    return best_path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1", choices=list(CONFIGS))
    p.add_argument("--double", action="store_true", help="use DDQN instead of DQN")
    args = p.parse_args()
    train(args.env, args.double)    