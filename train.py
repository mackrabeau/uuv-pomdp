"""Entry point for Tier-0 experiments.

Tiny-grid exact solves are routed through the solve.py driver (build the exact
belief-MDP, run value iteration, simulate the policy, log metrics). Run the
N_res near-optimality sweep with `--sweep`.

Examples:
    python train.py                       # exact solve on the default tiny grid
    python train.py --n 2 --n-res 3       # exact solve at a chosen resolution
    python train.py --sweep               # N_res near-optimality sweep (n=2, L=2)
"""

import argparse

import numpy as np

from config import POMDPConfig
import solve

np.set_printoptions(precision=4, suppress=True)


def main():
    parser = argparse.ArgumentParser(description="Tier-0 exact belief-MDP experiments.")
    parser.add_argument("--sweep", action="store_true",
                        help="run the N_res near-optimality sweep instead of a single solve")
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--num-objects", type=int, default=2)
    parser.add_argument("--detection-radius", type=int, default=1)
    parser.add_argument("--n-res", type=int, default=2)
    parser.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3],
                        help="lattice resolutions to sweep (with --sweep)")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-sim", action="store_true")
    args = parser.parse_args()

    if args.sweep:
        solve.nres_sweep(n=args.n, num_objects=args.num_objects,
                         detection_radius=args.detection_radius,
                         N_values=tuple(args.n_values), simulate=not args.no_sim,
                         num_episodes=args.episodes, horizon=args.horizon,
                         seed=args.seed)
    else:
        cfg = POMDPConfig(n=args.n, detection_radius=args.detection_radius,
                          num_objects=args.num_objects, N_res=args.n_res)
        solve.solve_and_report(cfg, simulate=not args.no_sim,
                               num_episodes=args.episodes, horizon=args.horizon,
                               seed=args.seed)


if __name__ == "__main__":
    main()
