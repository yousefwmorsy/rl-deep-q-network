"""CLI wrapper for the DDQN one-factor ablations defined in experiments.py."""

import argparse

from cartpole_env.experiments import ABLATION_GRID, run_ablation, run_all_ablations


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--factor", choices=ABLATION_GRID)
    parser.add_argument("--value", type=float)
    args = parser.parse_args()

    if args.factor:
        if args.value is None:
            parser.error("--value is required with --factor")
        value = int(args.value) if args.factor in ("eps_decay", "memory_size", "batch_size") else args.value
        if value not in ABLATION_GRID[args.factor]:
            parser.error(f"{value:g} is not in ABLATION_GRID[{args.factor}]")
        run_ablation(args.factor, value)
    else:
        run_all_ablations()
