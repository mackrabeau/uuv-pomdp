# uuvsim/docs: figures

The repo's only docs folder. It holds the paper's viewer images and plots of
its two small-grid validation tables. Commands run from the repo root.

## Example missions

Two runs of `dest` on a 20x20 grid (`mission` setup, no inspect): 4 mines inside
a 4x14 clearance area and 8 objects anywhere except home. They were **selected** from seeds 1-16 as
examples; they are not averages. 15 of the 16 missions succeeded (T = 600).

| figure | run |
|---|---|
| `viewer_example_good_t30.png`, `viewer_example_good_t139.png` | good run, seed 3: complete at t = 139 |
| `viewer_example_bad_t30.png`, `viewer_example_bad_t200.png` | bad run, seed 10: the belief stays split between the true position and one column off, no mine is certain enough to declare, and the mission fails |

The `uuv_viz` command is in [the main README](../README.md) (Viewer section).
Only `--seed`, `--auto_steps` and the output name change.

## Validation on small grids

| figure | shows | command |
|---|---|---|
| `filter_error_n4.png` | factored filter and RBPF (K = 10 to 1000) vs the exact belief; n=4, L=2, 50 episodes of 40 steps | `python uuvsim/scripts/compare_filters.py --episodes 50 --steps 40 --out results/docs/filters` |
| `exact_vi_n2_water.png` | quantized exact VI (N = 1 to 3) vs random; n=2, L=2, 400 paired episodes | `python uuvsim/scripts/compare_exact_vi.py --episodes 400 --policies random --out results/docs/exact_vi` |

`exact_vi_n2_water.png` was redrawn from the saved 400-episode run, keeping only
these four policies. The command above reruns it, which is slow.
