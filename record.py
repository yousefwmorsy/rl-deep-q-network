import argparse, glob, os
import torch
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import wandb
from test import load_policy, greedy_action   

def record(env_name, algo, n_episodes=3, upload=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = f"videos/{algo}_{env_name}"

    env = gym.make(env_name, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=folder,
        name_prefix=f"{algo}-{env_name}",
        episode_trigger=lambda ep: ep < n_episodes, # record only the first N episodes
    )

    net = load_policy(f"models/{algo}-{env_name}_best.pt",
                      env.observation_space.shape[0], env.action_space.n, device)

    for i in range(n_episodes):
        state, _ = env.reset(seed=20_000 + i)
        start_x = state[0] # remember the start (stays here)
        done, steps = False, 0
        while not done:
            action = greedy_action(net, state, device)
            state, _, terminated, truncated, _ = env.step(action)
            steps += 1
            done = terminated or truncated
        msg = f"episode {i}: {steps} steps"
        if env_name.startswith("CartPole") and terminated:
            x, angle = state[0], state[2]
            cause = "cart off track" if abs(x) > 2.4 else "pole fell"
            msg += f"  -> FAILED ({cause}: x={x:+.2f}, angle={angle:+.3f} rad)"
        if env_name.startswith("MountainCar"):
            msg += f"  (start x={start_x:+.3f})"
        print(msg)

    env.close() # flushes the last video to disk

    if upload:
        run = wandb.init(project="rl-assignment3-dqn", group=env_name,
                         name=f"VIDEO-{algo}-{env_name}", job_type="video")
        for path in sorted(glob.glob(f"{folder}/*.mp4")):
            wandb.log({"video": wandb.Video(path, format="mp4")})
        run.finish()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--algo", default="DDQN", choices=["DQN", "DDQN"])
    p.add_argument("--episodes", type=int, default=3)
    args = p.parse_args()
    record(args.env, args.algo, args.episodes)