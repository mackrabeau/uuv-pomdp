# uuvsim/docs: figures

The repo's only docs folder. It holds the figures that `uuvsim/README.md` and
`private/paper/paper.md` link to. The paper, its own figures and the research
notes are in a separate private repo, cloned as `private/` (git-ignored).

All figures were regenerated on 2026-11-27 from the current code (commands
below, run from the repo root; raw outputs in `results/docs_refresh/`).

| figure | shows | paper.md | command |
|---|---|---|---|
| `viewer.png` | `uuv_viz` interactive view: `dest`, clearance mission, n=20, t=90 | — | `uuv_viz --policy dest --mission 1 --lambda_move 0.5 --r 3 --slip 0.1 --stay_no_slip 1 --info shannon --shield_delta 0.02 --objects_block 0 --q 0.9,0.05,0.05 --screenshot uuvsim/docs/viewer.png --auto_steps 90` |
| `policy_comparison_n20.png` | six policies over time, sparse setup (q = 0.9/0.05/0.05, r=3, shield 0.02, no mission), 16 paired seeds | §5 registry | `python uuvsim/scripts/policy_comparison.py --set q=0.9,0.05,0.05 stay_no_slip=true shield_delta=0.02 --out results/docs_refresh/policy_comparison` |
| `filter_error_n4.png` | factored filter and RBPF (K = 10 to 1000) vs the exact belief, n=4, L=2 | §2 filters, §5b | `python uuvsim/scripts/compare_filters.py --out results/docs_refresh/filters` |
| `exact_vi_n2_water.png` | online planners vs quantized exact VI (N = 1..3), n=2, L=2 | §5a | `python uuvsim/scripts/compare_exact_vi.py --out results/docs_refresh/exact_vi` |
| `safety_uniform.png` | strike-cost sweep, uniform prior, rh / mcts, r=3, no shield | §5c | `python uuvsim/scripts/safety_tradeoff.py --policies rh mcts --tag _uniform --out results/docs_refresh/safety` |
| `safety_sparse.png` | strike-cost sweep, sparse prior, greedy / rh, r=3, no shield | §5c | `python uuvsim/scripts/safety_tradeoff.py --policies greedy rh --q 0.9 0.05 0.05 --tag _sparse --out results/docs_refresh/safety` |

The two safety plots can be redrawn without rerunning:
`python uuvsim/scripts/safety_tradeoff.py --replot results/docs_refresh/safety/safety_n20_<uniform|sparse>.json`.

Notes for reading the policy comparison: `dest` is built for the clearance
mission, and here it runs without one, so it is not at its best (see
paper.md §5q / §5x for the mission results). `mcts` stalls with the default
800 simulations (about 30 moves in 200 steps, with or without the shield;
paper.md §5k).
