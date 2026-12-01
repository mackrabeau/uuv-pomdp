"""Rebuild refine_runs.py episodes from their saved actions, without planning.

Replays every episode of a run folder (run.json, actions.csv) with
Episode.step_with and checks it against the saved episodes.csv (timings
ignored). Only the same code, config and seed give the same belief, so a
mismatch makes the script fail.

    python uuvsim/scripts/refine_replay.py results/refine/<tag>
"""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import uuvsim
from refine_runs import episode_row, refined_config


def load(folder, name):
    with open(os.path.join(folder, f"{name}.csv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def replay(cfg, policy, seed, actions):
    """The episode after these actions (policy is only a name here, it never plans)."""
    ep = uuvsim.Episode(cfg, "rbpf", policy, seed)
    for a in actions:
        ep.step_with(a)
    if ep.t != len(actions):
        raise RuntimeError(f"seed {seed}: the replay ended at step {ep.t} of {len(actions)}")
    return ep


def differences(new, saved):
    """Columns that differ, except timings (saved values are strings)."""
    return [c for c in saved if not c.endswith("_ms") and str(new[c]) != saved[c]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="folder written by refine_runs.py")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with open(os.path.join(args.run, "run.json"), encoding="utf-8") as fh:
        run = json.load(fh)
    saved = {(r["k"], r["policy"], r["seed"]): r for r in load(args.run, "episodes")}
    todo = load(args.run, "actions")
    # runs saved before --maps existed used independent maps
    maps = run.get("maps", "independent")
    cfgs = {k: refined_config(int(k), run["horizon"], run["world"], run["shield"], run["overrides"], maps)
            for k in {r["k"] for r in todo}}

    def check(r):
        k, policy, seed = int(r["k"]), r["policy"], int(r["seed"])
        ep = replay(cfgs[r["k"]], policy, seed, [int(a) for a in r["actions"].split()])
        return differences(episode_row(k, policy, seed, ep.log()), saved[r["k"], policy, r["seed"]])

    with ThreadPoolExecutor(max(1, args.threads)) as pool:
        done = list(pool.map(check, todo))
    bad = [(r["k"], r["policy"], r["seed"], b) for r, b in zip(todo, done) if b]
    print(f"{len(todo) - len(bad)}/{len(todo)} replays match episodes.csv (timings ignored)")
    for b in bad[:10]:
        print("  differs:", *b)
    if bad or len(todo) != len(saved):
        raise SystemExit(f"replay check failed ({len(todo)} action lists, {len(saved)} saved episodes)")


if __name__ == "__main__":
    main()
