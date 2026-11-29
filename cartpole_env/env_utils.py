"""Gymnasium environment helpers for the DQN/DDQN labs."""

import gymnasium as gym
import torch
from gymnasium.wrappers import RecordVideo

ENV_SPECS = {
    "CartPole-v1": {"slug": "cartpole", "max_steps": 500, "objective": "maximize"},
    "Acrobot-v1": {"slug": "acrobot", "max_steps": 500, "objective": "minimize"},
    "MountainCar-v0": {"slug": "mountaincar", "max_steps": 200, "objective": "minimize"},
}

ENV_ID = "CartPole-v1"
MAX_STEPS = ENV_SPECS[ENV_ID]["max_steps"]


def env_spec(env_id=ENV_ID):
    if env_id not in ENV_SPECS:
        raise ValueError(f"Unknown environment: {env_id}")
    return ENV_SPECS[env_id]


def make_env(env_id=ENV_ID, video_folder=None, name_prefix=None, episode_trigger=None, seed=None):
    env = gym.make(env_id, render_mode="rgb_array" if video_folder else None)
    if video_folder:
        env = RecordVideo(env, video_folder=video_folder,
                          name_prefix=name_prefix or env_spec(env_id)["slug"],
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


def run_test_episodes(agent, env, n_episodes=100, base_seed=10000, max_steps=None):
    durations, rewards = [], []
    limit = max_steps or getattr(env.spec, "max_episode_steps", MAX_STEPS)
    for episode in range(n_episodes):
        state, _ = env.reset(seed=base_seed + episode)
        state = state_to_tensor(state, agent.device)
        total_reward = 0.0
        for step in range(limit):
            action = agent.select_action(state, greedy=True)
            observation, reward, terminated, truncated, _ = env.step(action.item())
            total_reward += reward
            if terminated or truncated:
                break
            state = state_to_tensor(observation, agent.device)
        durations.append(step + 1)
        rewards.append(total_reward)
    return durations, rewards
