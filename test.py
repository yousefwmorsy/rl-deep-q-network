import argparse
import numpy as np
import torch
import gymnasium as gym
import wandb
from model import QNetwork

def load_policy(path, state_dim, action_dim, device):
    net = QNetwork(state_dim, action_dim).to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    net.eval()
    return net

def greedy_action(net, state, device):
    with torch.no_grad():
        s = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return net(s).argmax(dim=1).item()

def test(env_name, algo, n_episodes=100):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = f"models/{algo}-{env_name}_best.pt"

    run = wandb.init(
        project="rl-assignment3-dqn",
        group=env_name,
        name=f"TEST-{algo}-{env_name}",
        job_type="test",
        config={"env": env_name, "algo": algo, "n_test_episodes": n_episodes},
    )
    wandb.define_metric("test_episode")
    wandb.define_metric("test/*", step_metric="test_episode")

    env = gym.make(env_name)
    net = load_policy(path, env.observation_space.shape[0], env.action_space.n, device)

    durations, rewards = [], []
    for i in range(n_episodes):
        state, _ = env.reset(seed=10_000 + i)        # seeds never used in training
        done, ep_len, ep_reward = False, 0, 0.0
        while not done:
            action = greedy_action(net, state, device)
            state, reward, terminated, truncated, _ = env.step(action)
            ep_len += 1
            ep_reward += reward
            done = terminated or truncated

        durations.append(ep_len)
        rewards.append(ep_reward)
        wandb.log({"test_episode": i, "test/duration": ep_len, "test/reward": ep_reward})

    d = np.array(durations)
    wandb.summary.update({
        "summary/duration_mean": d.mean(),
        "summary/duration_std": d.std(),
        "summary/duration_min": int(d.min()),
        "summary/duration_max": int(d.max()),
        "summary/reward_mean": float(np.mean(rewards)),
    })
    wandb.log({"test_episode": n_episodes - 1, "test/duration_hist": wandb.Histogram(d)})

    print(f"{algo} on {env_name}: duration {d.mean():.1f} ± {d.std():.1f} "
          f"(min {d.min()}, max {d.max()})")

    env.close()
    run.finish()
    return d

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--algo", default="DQN", choices=["DQN", "DDQN"])
    args = p.parse_args()
    test(args.env, args.algo)