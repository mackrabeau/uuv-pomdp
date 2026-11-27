"""When does the abstract planner choose GoHome? (paper.md §5w, tab:abstract)

GoHome wins ~32 % of planning steps in the prior world vs ~9 % in the sparse
world. This splits GoHome choices by whether the area was already cleared
(belief P_clear >= target) when the choice was made, and by whether the UUV
was already home (parked) or travelling there. Failed missions run to T and
park, so shares are also given over a fixed early window (first 200 steps).

    python uuvsim/scripts/abstract_gohome.py                # 64 seeds, both worlds
    python uuvsim/scripts/abstract_gohome.py --episodes 8   # quick
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import uuvsim
from uuvsim.setups import make_config
from uuvsim.stats import mean_ci

GO_HOME = 1
WORLDS = [("prior world", {}), ("sparse world", {"world_mines": 4, "world_objects": 8})]
VARIANTS = [("dest", "dest", {}),
            ("abstract", "abstract", {}),
            ("abstract + inspect cluster", "abstract", {"abs_inspect_cluster": True})]
SEED0 = 700_000  # paper seed block


def episode_stats(l, window):
    choice = np.asarray(l["choice"], int)[1:]          # decision at step t = 1..T_end
    cleared = np.asarray(l["cleared"], float)[:-1] > 0  # state the decision was made in
    home = np.asarray(l["in_home"], float)[:-1] > 0
    success = bool(l["complete"][-1])
    T = len(choice)
    gh = choice == GO_HOME
    pre = gh & ~cleared
    w = slice(0, min(window, T))
    # retreats: maximal runs of GoHome chosen while uncleared and away from home
    away = pre & ~home
    runs, aborted = 0, 0
    t = 0
    while t < T:
        if away[t]:
            runs += 1
            s = t
            while t < T and away[t]:
                t += 1
            if t < T and not home[t] and not gh[t]:
                aborted += 1  # switched to another macro before reaching home
        else:
            t += 1
    t_clear = int(np.argmax(cleared)) if cleared.any() else None
    return {
        "steps": T,
        "success": success,
        "gh": float(gh.mean()),
        "gh_after_clear": float((gh & cleared).mean()),
        "gh_before_clear_away": float((pre & ~home).mean()),
        "gh_before_clear_home": float((pre & home).mean()),
        "w_gh": float(gh[w].mean()),
        "w_gh_before_clear": float(pre[w].mean()),
        "retreats": runs,
        "retreats_aborted": aborted,
        "home_uncleared_steps": int((home & ~cleared).sum() - min(T, 1)),  # minus the launch step
        "return_steps": (T - t_clear) if (success and t_clear is not None) else None,
        "fail_parked_home": (not success) and bool(home[-1]) and not bool(cleared[-1]),
    }


def ci(v, scale=100.0, d=1, unit=" %"):
    v = np.asarray([x for x in v if x is not None], float) * scale
    if len(v) == 0:
        return "—"
    m, h = mean_ci(v)
    return f"{m:.{d}f} ± {h:.{d}f}{unit}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=600)
    ap.add_argument("--window", type=int, default=200)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/abstract_gohome")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(SEED0, SEED0 + args.episodes))
    md = [f"# When does abstract choose GoHome? (hunt, n=20, T={args.horizon}, {args.episodes} paired seeds, "
          f"seed block {SEED0})\n",
          "Shares are per-episode means of the share of decision steps (± 95 % CI over episodes). "
          "'before clear' = area not yet cleared in the belief when GoHome was chosen; 'parked' = UUV "
          f"already home. Early window = first {args.window} steps (failed runs park until T).\n"]
    raw = {}
    for world, wover in WORLDS:
        md.append(f"## {world}\n")
        md.append("| variant | success | GoHome, all steps | after clear | before clear, travelling | "
                  f"before clear, parked | GoHome, first {args.window} | before clear, first {args.window} | "
                  "retreats / mission | aborted retreats | return trip (steps, successes) | "
                  "failures parked home uncleared |\n|" + "---|" * 12)
        raw[world] = {}
        for name, pol, over in VARIANTS:
            cfg = make_config("hunt", [], n=20, horizon=args.horizon, **wover, **over)
            logs = uuvsim.run_batch(cfg, "rbpf", pol, seeds, threads=args.threads)
            st = [episode_stats(l, args.window) for l in logs]
            raw[world][name] = st
            fails = [s for s in st if not s["success"]]
            g = lambda k: [s[k] for s in st]
            md.append(f"| {name} | {ci(g('success'), d=0)} | {ci(g('gh'))} | {ci(g('gh_after_clear'))} | "
                      f"{ci(g('gh_before_clear_away'))} | {ci(g('gh_before_clear_home'))} | {ci(g('w_gh'))} | "
                      f"{ci(g('w_gh_before_clear'))} | {ci(g('retreats'), 1, 2, '')} | "
                      f"{ci(g('retreats_aborted'), 1, 2, '')} | {ci(g('return_steps'), 1, 0, '')} | "
                      f"{sum(s['fail_parked_home'] for s in fails)}/{len(fails)} |")
            print(f"  {world}: {name} done", flush=True)
        md.append("")
    with open(os.path.join(args.out, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(args.out, "raw.json"), "w", encoding="utf-8") as f:
        json.dump(raw, f)
    print("\n".join(md))


if __name__ == "__main__":
    main()
