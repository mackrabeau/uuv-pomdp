# uuvsim

C++ rewrite of the UUV mine-countermeasures POMDP (single agent), built to
scale past the legacy Python solver (n ≈ 3) to n = 20 and beyond.

| piece | what it is |
|---|---|
| `core/` | model, belief filters, planners, episode runner (C++17, no dependencies) |
| `viewer/` | `uuv_viz`, a live raylib viewer: true world vs. the UUV's belief |
| `python/` | pybind11 module `uuvsim` + plotting helpers |
| `scripts/` | experiments: policy comparison, filter error, legacy validation (uses the Python solver in `../reference/`) |
| `tests/` | `uuv_tests` (correctness), `uuv_bench` (timing / quick comparisons) |

Inside `core/src/`: `model.cpp` (grid, motion, sensors, mission area),
`belief.cpp` (exact, factored and particle filters; information and safety
costs), `episode.cpp` (one run and its metrics), `evaluator.cpp` (value net).
Planners have one file each: `baselines.cpp` (random, lawnmower),
`receding_horizon.cpp` (greedy, rh), `mcts.cpp`, `destination.cpp` (dest),
`abstract.cpp` (abstract: MCTS over macro-actions such as go to a region,
clear a region, go home, relocalize, inspect).
`policy.cpp` holds what they share (shield, safe paths, sweep lanes) and the
factory that builds a planner from its name.

## What changed vs. the legacy code

The legacy solver stores the joint belief over all L^(n²)·n² states and solves
a quantized belief-MDP offline. Both grow exponentially in n. Here:

* **Beliefs.** `exact` (the full joint, used only as ground truth on tiny grids),
  `factored` (position marginal × independent cell marginals), and `rbpf`
  (Rao-Blackwellized particle filter). Given a trajectory, the map cells are
  independent, so each particle carries an exact per-cell map. The RBPF
  converges to the exact posterior as K → ∞, and every filter is exact when
  the position is known. Cost per step is O(K · |Δ| · L).
* **Planning is online.** It plans only from the current belief, using the
  paper's stage cost `λ_exp (I(π') − I(π)) + c_safe(π,u)` with
  I ∈ {H_fact, Rao}:
  * `greedy` / `rh`: exhaustive over actions to depth d, with
    observations *sampled* from G(·|π,u). This is eq. (26) truncated at
    depth d; greedy is d = 1.
  * `mcts`: Monte Carlo tree search in belief space (PFT-DPW style). It
    uses UCB over actions, progressive widening over sampled observations,
    and short frontier-seeking, safety-aware rollouts.
  * baselines `lawnmower` (boustrophedon sweep) and `random`.

  Planners work on the factored projection of the current belief, which is
  cheap to copy inside the search tree.
* **Leaf evaluation** (`--eval none|net`). Where the search stops,
  the planners add V(π), an estimate of the optimal cost-to-go:
  * `net`: a learned two-head CNN trained by `scripts/train_value_gpu.py`
    (Monte Carlo warm start, then n-step TD, 8-fold square-symmetry
    augmentation). Negative result so far: not better than rh depth 2.
    It is fully convolutional with a sum over cells, so one weights file
    serves every grid size.
* Receding horizon searches actions that are identical at a wall only once.

## Build: Windows (Visual Studio 2022 or Build Tools with "Desktop development with C++")

From a *Developer PowerShell* in the repo root:

```powershell
cmake -S uuvsim -B uuvsim/build
cmake --build uuvsim/build --config Release
uuvsim\build\Release\uuv_tests.exe
uuvsim\build\Release\uuv_viz.exe --policy mcts
```

The first configure downloads raylib 5.5 from GitHub, so git must be on PATH.

## Build: macOS / Linux

```bash
cmake -S uuvsim -B uuvsim/build -DCMAKE_BUILD_TYPE=Release
cmake --build uuvsim/build -j
./uuvsim/build/uuv_tests
./uuvsim/build/uuv_viz --policy mcts
```

macOS needs the Xcode command-line tools and `brew install cmake`. Linux
needs the X11/GL headers (`libx11-dev libxrandr-dev libxinerama-dev
libxcursor-dev libxi-dev libgl1-mesa-dev`).

## Python (experiments, plots, wandb)

```bash
pip install ./uuvsim            # builds the C++ module (MSVC / clang / gcc)
pip install wandb               # optional
python uuvsim/scripts/policy_comparison.py --episodes 16
python uuvsim/scripts/policy_comparison.py --info both --wandb
python uuvsim/scripts/compare_filters.py                # approximation error vs exact
python uuvsim/scripts/validate_legacy.py                # C++ exact == legacy Python filter (clip + water)
python uuvsim/scripts/compare_exact_vi.py               # planners vs quantized exact VI (Thm 2.3), toy grid
python uuvsim/scripts/safety_tradeoff.py --q 0.9 0.05 0.05   # strike cost vs strikes vs mapping
```

### Paper figures (track 1)

```bash
python uuvsim/scripts/paper_figures.py            # all figures + SUMMARY.md, overnight
python uuvsim/scripts/paper_figures.py --quick    # smoke test, ~5 min
python uuvsim/scripts/paper_figures.py --only f4 f5
```

### Value net on the GPU (two heads + CC-POMCP)

Windows, from a *Developer PowerShell* (Python 3.12, VS 2022 Build Tools):

```powershell
git clone -b claude/gpu-value-learning https://github.com/mackrabeau/uuv-pomdp.git
cd uuv-pomdp
py -3.12 -m venv .venv; .venv\Scripts\activate
pip install ./uuvsim wandb
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA build for the GTX 1660
python -c "import torch; print(torch.cuda.is_available())"             # must print True
wandb login
python uuvsim/scripts/train_value_gpu.py --preset 2h --wandb           # ~1.6 h training + test
python uuvsim/scripts/train_value_gpu.py --preset overnight --wandb --out models/overnight
python uuvsim/scripts/value_diagnostics.py models/gpu/value_best.bin --sizes 20 40
```

- Presets: `2h` (16 channels), `overnight` (24 channels, about 9.5 h),
  `weekend` (32 channels, about 44 h).
- `--resume` continues from `<out>/ckpt.pt` (the replay buffer restarts).
- Data generation (C++, all CPU threads) is the bottleneck. The GPU only
  trains.
- wandb logs every iteration: losses, corr vs realised returns, gate
  results. Checkpoint artifacts are uploaded sparsely (`--artifact-every`)
  plus the final net.
- `--setup sparse|sparse-block|uniform` plus `--set KEY=VALUE`.
- Use the net in a planner: `--set eval=net value_net=models/gpu/value_best.bin`,
  and add `mcts_cc=true cc_budget=0.5` for CC-POMCP (needs the two-head
  net).

```python
import uuvsim
cfg = uuvsim.Config(n=20, r=2, slip=0.1, horizon=200)
ep = uuvsim.Episode(cfg, filter="rbpf", policy="mcts", seed=1)
while not ep.done:
    ep.step()                       # releases the GIL
    print(ep.last()["hamming"])
logs = uuvsim.run_batch(cfg, "rbpf", "rh", seeds=list(range(16)), threads=8)
```

`--wandb` streams the across-episode mean of every metric at each t, with one
run per policy grouped as one experiment. `--set key=value` overrides any
`Config` field.

## Viewer

```
uuv_viz [--policy dest|mcts|rh|greedy|lawnmower|random] [--filter rbpf|factored]
  [--seed 1] [--speed 8] [--n 30 --slip 0.2 --q 0.95,0.025,0.025 ...]
        [--value_net models/value_best.bin --rh_depth 1]   # learned evaluator
```

`--q` sets the per-cell prior as `empty,mine,object`. For example,
`--q 0.95,0.025,0.025` gives about 10 mines and 10 objects on a 20x20
grid on average. Omitting `--q` keeps the default uniform prior.

| key | action |
|---|---|
| SPACE / RIGHT | play-pause / single step |
| R / N | restart / new map |
| P / F / K | cycle policy / switch filter / toggle known position |
| M | belief view: label mixture, P(mine), P(object), entropy |
| T | outline the true objects and position on the belief map |
| UP / DOWN | speed |
| S | screenshot |

Any `Config` field can be passed as `--field value`, for example `--info rao`
or `--known_position 1`.

Report figures: `--figure 1` draws only the two maps, the legends and a
one-line caption (no side panel), and `--screenshot out.png --auto_steps T`
saves step T (or the last step, if the episode ends earlier) and exits.
`--scale 2` (the default) exports at 2x the logical size, so `--width 1200`
gives 2400x1408. Other options: `--view mixture|pmine|pobject|entropy`,
`--truth 1`, `--caption 0`, `--font file.ttf`.

The paper's two example runs (images in `docs/`) use the `hunt` setup with a 6 x 16 clearance area
(rows 12-17, columns 2-17, 0-indexed), 4 mines inside it (`world_mines_in_area`)
and 10 objects anywhere except home. They were picked from seeds 1-16 (15 of 16
succeed); only the seed differs:

- good run, seed 9: `viewer_example_good_t30.png`, `viewer_example_good_t102.png`
  (`--auto_steps 30` / `102`; the mission completes at t = 102)
- bad run, seed 8: `viewer_example_bad_t30.png`, `viewer_example_bad_t200.png`
  (`--auto_steps 30` / `200`; the mission fails at T = 600)

```
uuv_viz --figure 1 --filter rbpf --policy dest --seed 9 --n 20 --horizon 600 --mission 1
  --inspect 1 --lambda_move 0.5 --r 3 --slip 0.1 --stay_no_slip 1
  --info shannon --shield_delta 0.02 --objects_block 0 --q 0.9,0.05,0.05
  --world_mines 4 --world_objects 10 --world_mines_in_area 1
  --area_r0 12 --area_r1 17 --area_c0 2 --area_c1 17
  --screenshot viewer_example_good_t30.png --auto_steps 30
```

## Safety

Besides the paper's proximity cost (λ within d_min), a **strike cost**
(`strike_mine`=300, `strike_obj`=30) charges occupying a hazard cell. The
episode starts with an **initial scan** at the launch cell (`initial_scan`),
so the first move is not blind. Strikes (on the cell) and exposure (within
d_min) are reported separately. See paper.md §2d / §5c for the trade-off:
under the uniform prior no policy is safe, because slip alone lands the UUV
on mines.

### Constraints and station keeping

* `safety_eval=exact_root` (default): the executed action's safety cost
  and strike probability are computed on the joint belief, per particle
  with its own map, not on marginals.
* `shield_delta=δ`: only actions with P(mine at the next cell) ≤ δ are
  allowed (a per-step chance constraint).
* `scripts/safety_constraints.py`: compares the shield with a Lagrangian
  constrained POMDP (budget on discounted mine strikes, multiplier tuned by
  dual ascent), with mine terms in the cost on, partly on, or off.
* `stay_no_slip=true`: the "stay" action holds position exactly.

## Boundary model

`boundary="clip"` (default) is the paper's Δ(p): offsets beyond the grid
give no reading. The clipping pattern then reveals the position whenever
n < 2r+2, so toy grids are not really SLAM. `boundary="water"` treats the
area beyond the grid as open water: every offset reads, out-of-grid cells
as label 0 through ρ. Use it for toy-grid experiments (`compare_exact_vi.py`
uses it by default; `compare_filters.py --boundary water --n 3`). The legacy
Python model has the same option (`POMDPConfig(open_water=True)`).

## Infinite grid (boundary=unknown)

`boundary="unknown"` makes the n x n grid a window on Z^2: offsets outside it
read prior (unknown) cells, and the true world is a translation-invariant hash
of (world seed, offset from the launch cell), so the world does not depend on
the window size. `uuvsim.setups.make_z2(horizon, ...)` builds the clearance
mission for it: n = 2(horizon + r) + 1 (nothing can reach within r of the edge,
so the window is exact Z^2), launch cell at the centre, clearance area given as
offsets from the launch cell, uniform agent prior, sparse true world
(`mine_density`, `object_density`). With `max_n` the window is smaller; then
check `edge_margin >= 0` in the log (the run script warns). The log also has
`area_hamming` and `area_accuracy` (map error inside the clearance area only).

    python uuvsim/scripts/z2_runs.py --smoke --out /tmp/z2_smoke
    python uuvsim/scripts/z2_runs.py --horizon 400 --seeds 16 --policies dest,lawnmower

The script prints the RBPF map memory estimate (particles x n^2 x L x 8 bytes,
twice for resampling) and refuses above `--mem_limit_gb` unless `--force`.
Heavy runs (horizon 400: n = 809) belong on the Windows desktop.

## Python planners on arbitrary beliefs

```python
planner = uuvsim.Planner(cfg, "rh", seed=0)
belief = uuvsim.Belief(uuvsim.Model(cfg), "exact", cfg.p0)
a = planner.act(belief)
```

Every comparison script reports **paired** differences: all policies run
on the same seeds, so they face the same maps and noise
(`uuvsim/python/uuvsim/stats.py`).

## Parameters

Defaults live in `core/include/uuv/config.hpp`: n=20, r=3, L=3, uniform prior,
ζ=0.1, ε=0.01, cost weights from the legacy `config.py`, β=0.98, T=200,
K=200 particles. Everything is overridable from Python, the viewer and the
bench.

Episode randomness is derived from the seed per stream (map, per-step
environment noise, filter, policy), so different policies with the same seed
face the same map and noise. The RNG is implemented in-house, so results are
bit-identical across MSVC, clang and gcc.

## Snapshots

Two example missions, selected from seeds 1-16 (15 of 16 succeed); true map on
the left of each image, belief on the right.

| good run (seed 9) | bad run (seed 8) |
|---|---|
| ![Good run at t=30](docs/viewer_example_good_t30.png) | ![Bad run at t=30](docs/viewer_example_bad_t30.png) |
| ![Good run at t=102, mission complete](docs/viewer_example_good_t102.png) | ![Bad run at t=200](docs/viewer_example_bad_t200.png) |

Validation on small grids:

| filter error vs exact (n=4) | quantized exact VI vs random (n=2) |
|---|---|
| ![Filter error](docs/filter_error_n4.png) | ![Exact VI](docs/exact_vi_n2_water.png) |

Every figure in `docs/` and the command that regenerates it: [docs/README.md](docs/README.md).
