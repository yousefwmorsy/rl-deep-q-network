"""CartPole-v1 environment helpers."""

import gymnasium as gym
import torch
from gymnasium.wrappers import RecordVideo

ENV_ID = "CartPole-v1"
MAX_STEPS = 500


def make_env(video_folder=None, name_prefix="cartpole", episode_trigger=None, seed=None):
    env = gym.make(ENV_ID, render_mode="rgb_array" if video_folder else None)
    if video_folder:
        env = RecordVideo(env, video_folder=video_folder, name_prefix=name_prefix,
                          episode_trigger=episode_trigger or (lambda _: True))
    if seed is not None:
        env.reset(seed=seed)
    return env


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def state_to_tensor(state, device):
    return torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)


def run_test_episodes(agent, env, n_episodes=100, base_seed=10000, max_steps=MAX_STEPS):
    durations, rewards = [], []
    for episode in range(n_episodes):
        state, _ = env.reset(seed=base_seed + episode)
        state = state_to_tensor(state, agent.device)
        total_reward = 0.0
        for step in range(max_steps):
            action = agent.select_action(state, greedy=True)
            observation, reward, terminated, truncated, _ = env.step(action.item())
            total_reward += reward
            if terminated or truncated:
                break
            state = state_to_tensor(observation, agent.device)
        durations.append(step + 1)
        rewards.append(total_reward)
    return durations, rewards
