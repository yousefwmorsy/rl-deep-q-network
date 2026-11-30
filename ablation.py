import argparse
from train import train

GRID = {
    "gamma":       [0.9, 0.99, 0.999],
    "eps_decay":   [0.98, 0.995, 0.998],
    "lr":          [1e-4, 1e-3, 1e-2],
    "memory_size": [1_000, 50_000, 200_000],
    "batch_size":  [32, 64, 256],
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--double", action="store_true")
    args = p.parse_args()
    algo = "DDQN" if args.double else "DQN"

    for param, values in GRID.items():
        for v in values:
            train(args.env, args.double,
                  overrides={param: v},
                  run_name=f"{algo}-{args.env}-{param}={v}",
                  tags=["ofat", f"ofat-{param}"])