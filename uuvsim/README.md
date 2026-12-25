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
`magnetometer.cpp` (magnetic map, dipoles, drift),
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
    augmentation). Future work, doesn't work yet: not better than rh depth 2.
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
python uuvsim/scripts/paper_figures.py            # all figures but f3 + SUMMARY.md, overnight
python uuvsim/scripts/paper_figures.py --quick    # smoke test, ~5 min
python uuvsim/scripts/paper_figures.py --only f4 f5
```

The `mission` and `hunt` setups now have a new default layout: the clearance
area is the bottom half of the grid, `r` cells in from all sides, with 4 mines
in it and 8 objects outside home (`apply_mission_defaults` in
`python/uuvsim/setups.py`). `paper_figures.py` uses the `mission` setup, so its
mission figures no longer match earlier runs by default. Explicit settings still
override the layout. Its missions only use this sparse world. f3 draws its maps
from the prior, so it only runs with `--only f3`.

The experiment scripts don't use the `inspect` action (future work). It is still in
the code, and the `hunt` setup turns it on. The `stay` action holds position without
slip in these setups and takes a normal sonar reading.

For missions, `paper_figures.py` and `abstract_eval.py` also save GOSPA map scores
and every action in `raw.json`. The mission comparison (f5) and `abstract_eval.py`
add GOSPA tables to `SUMMARY.md`. These scores are only used for evaluation.

### Python module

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

In missions, the map error graphs show the expected GOSPA error of the map (lower
is better), for the whole map and for the clearance area plus `--gospa_c` cells
(default 2, outlined in purple). `--gospa_c` is also the GOSPA cut-off, in cells.
`--gospa_every N` updates the graphs every N steps; 0 shows the expected Hamming
error instead. The viewer also shows the Hamming error when there are too many
mines or objects for GOSPA (more than 100 of either, true or expected), and
outside missions. GOSPA is only used for evaluation, not by any planner. See
`python/uuvsim/metrics.py` for the definition.

### Live view and replay

```bash
python uuvsim/scripts/refine_runs.py --live                  # watch the episodes as they run
python uuvsim/scripts/refine_replay.py results/refine/<tag>  # replay a saved run without planning
```

`--live` needs `uuv_viz` built in `uuvsim/build`. It opens the viewer on the
running episodes, and closing the viewer doesn't stop the run. To reopen it, use
the `uuv_viz --watch <folder>` command that the script prints. LEFT / RIGHT
switch episode, and A turns auto-follow on or off. M, T, S and H still work, but
the keys that control the simulation don't. To add this to another script, see
`python/uuvsim/live.py`. Build the viewer and the Python module from the same
code, or the viewer may not be able to read the episodes.

By default, `refine_runs.py` uses the same map at every k: the k = 1 map of the
seed, with each mine and object in the centre cell of its k x k block
(`Config.world_scale`). Comparisons between k are then paired by map, but the
noise still differs. `--maps independent` draws another map at every k, as before.

`refine_runs.py` saves every episode's actions. `refine_replay.py` repeats them
and checks the results against `episodes.csv`, ignoring timings. An exact match
needs the same code, settings and seeds, and may need the same compiler.

### Report figures

`--figure 1` draws only the two maps, the legends and a
one-line caption (no side panel), and `--screenshot out.png --auto_steps T`
saves step T (or the last step, if the episode ends earlier) and exits.
`--scale 2` (the default) exports at 2x the logical size, so `--width 1200`
gives 2400x1408. Other options: `--view mixture|pmine|pobject|entropy`,
`--truth 1`, `--caption 0`, `--font file.ttf`.

The two example runs (images in `docs/`) use the `mission` setup (no inspect)
and its default layout: a 4 x 14 clearance area (rows 13-16, columns 3-16,
0-indexed), 4 mines inside it (`world_mines_in_area`) and 8 objects anywhere
except home. They were picked from seeds 1-16 (15 of 16 succeed); only the seed
differs:

- good run, seed 3: `viewer_example_good_t30.png`, `viewer_example_good_t139.png`
  (`--auto_steps 30` / `139`; the mission completes at t = 139)
- bad run, seed 10: `viewer_example_bad_t30.png`, `viewer_example_bad_t200.png`
  (`--auto_steps 30` / `200`; the mission fails at T = 600)

```
uuv_viz --figure 1 --filter rbpf --policy dest --seed 3 --n 20 --horizon 600 --mission 1
  --inspect 0 --lambda_move 0.5 --r 3 --slip 0.1 --stay_no_slip 1
  --info shannon --shield_delta 0.02 --objects_block 0 --q 0.9,0.05,0.05
  --world_mines 4 --world_objects 8 --world_mines_in_area 1
  --area_r0 13 --area_r1 16 --area_c0 3 --area_c1 16
  --screenshot viewer_example_good_t30.png --auto_steps 30
```

This gives the same image, byte for byte, as replaying the run saved by
`run_batch` with the same settings and seed (checked on Windows, MSVC).

## Safety

Besides the paper's proximity cost (λ within d_min), a **strike cost**
(`strike_mine`=300, `strike_obj`=30) charges occupying a hazard cell. The
episode starts with an **initial scan** at the launch cell (`initial_scan`),
so the first move is not blind. Strikes (on the cell) and exposure (within
d_min) are reported separately. `scripts/safety_tradeoff.py` sweeps the
strike cost to show the trade-off with mapping. Under the uniform prior no
policy is safe, because slip alone lands the UUV on mines.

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

## Seabed and depth sensor

> **Work in progress.** The depth sensor is new and its observation model is
> still being designed (both switches are off by default). Known issue: the
> particle filter has no recovery step. Once every particle is in the wrong
> place, it keeps the belief where it is when the sonar edge pattern matches no
> particle (`fallbacks` in the belief), and strongly contradicting depth
> readings can hand the whole belief to a few stray particles far from the
> UUV. A re-seeding step for lost filters is planned.

`seabed=true` gives every episode a seabed (metres per cell): shallow at the
grid edge (`depth_shore`, the shore), deeper towards the middle
(`depth_deep`), with random valleys, banks and roughness (`depth_relief`).
It is drawn from its own seed stream (`seabed_seed`, derived from the episode
seed when < 0), so a seed's mines, objects and sonar noise don't change. The
field is continuous over the unit square, so the same seed gives the same
seabed on a finer grid. The agent knows the seabed (a chart).

`depth_obs=true` adds a depth reading at the UUV's own cell to every
observation. The UUV follows the seabed down to its maximum operating depth
`depth_max` and stays there over deeper water, so the reading is
`min(seabed, depth_max) + N(0, depth_sigma²)`: all cells deeper than
`depth_max` read the same. The channel is `Model::sample_depth` /
`Model::depth_likelihood`; the filters use it through `Model::pos_likelihood`.

Sparse world, default mission layout:

```
uuv_viz --policy dest --mission 1 --q 0.9,0.05,0.05 --world_mines 4 --world_objects 8 --world_mines_in_area 1 --area_r0 13 --area_r1 16 --area_c0 3 --area_c1 16 --shield_delta 0.02 --lambda_move 0.5 --horizon 600 --depth_obs 1 [--depth_max 40 --depth_sigma 1 --seabed_seed 7]
```

The viewer draws the seabed in chart colours (darker = deeper), isobaths,
soundings and, with `depth_obs`, a white line where the seabed passes
`depth_max`. Python: `Episode.seabed`, `Model.seabed`, the `depth` column of
the log, `Belief.update(..., depth=...)`.

## NV magnetometer

> **Work in progress.** Both switches are off by default. Mine moments, the
> UUV's height, the magnetic map and the drift time constant are placeholders,
> not measured values.

Two switches, separately or together, add one magnetic field-strength reading
(nT) to every observation:

* `mag_map=true`: the background field varies over the grid and the agent
  carries a map of it, so a reading says something about the position. The map
  is synthetic (`mag_map_sd` nT, typical wavelength `mag_map_scale` metres),
  one per episode seed (`mag_seed`).
  With `mag_map_err_sd` > 0 the true field differs from the agent's map by a
  smooth error of that size. The agent knows the size, and treats the error as
  fresh noise at every reading.
* `mag_mines=true`: mines and objects are induced dipoles `mag_height` metres
  below the UUV, within `mag_range` cells. A mine has moment
  `mag_moment_mine`; an object has none with probability `mag_object_none`,
  otherwise uniform up to `mag_moment_object`.

The reading is `map(p) + dipoles + drift + noise`. It uses field strength, not
the vector, because 1° of heading error alone moves the horizontal components
by about 320 nT. The slip model doesn't change: this is a position fix, not
odometry. `mag_sigma` and `mag_drift_sd` are rounded from the
[nvmag](https://github.com/mackrabeau/nvmag) sensor simulation, see
`config.hpp`. `cell_m` (5 m) only affects the magnetometer; on a k times finer
grid set it to 5/k.

The code is in `magnetometer.hpp` / `magnetometer.cpp`. Every particle tracks
the drift with a Kalman filter. Approximations:

* A reading depends on several cells, so cells are no longer independent given
  the path. Each update enumerates the labels of the `mag_exact` most relevant
  cells and leaves the others unchanged. The `rbpf` therefore doesn't converge
  to the exact belief when `mag_mines` is on; `uuv_tests` prints the error on a
  4x4 grid.
* An object's unknown strength and the UUV's place inside its cell count as
  fresh noise at every reading.
* `exact` merges the drifts of paths that meet in one state.

### Separate ranges: spot a contact, then check it

By default the sonar tells mines from objects well up close, so the
magnetometer adds little. The `mlo` setup separates the two sensors:

* `r=8`: the sonar reaches 40 m (5 m cells). Published side-scan figures are
  [30 to 50 m](https://dsiac.dtic.mil/articles/synthetic-aperture-sonar-improved-technology-for-improved-mine-hunting)
  for fine detail and
  [up to 80 m per side](https://hii.com/wp-content/uploads/2023/03/REMUS-100M-3-31-22_web.pdf)
  on a REMUS 100M.
* `sonar_class=0`: the sonar detects contacts but can't tell a mine from an
  object (`1`, the default, is the full classification of the paper's table).
* `mag_range=2`: dipoles count to 10 m. The signal of the default mine is
  clear only from a neighbouring cell or right above it.

`dest_check=true` lets `dest` choose to go next to a contact and take readings
until it knows what it is. It never has to: checks compete with every other
option.

The sonar here looks in all directions; a real side-scan has a gap below the
vehicle. Entering a mine's cell counts as a strike, so the vehicle checks from
the side.

`mine_trigger` < 1 lets it fly over instead: each step above a mine sets it off
with that probability, and the strike cost, the shield and the paths use the
reduced risk. The `mlo-over` setup is `mlo` with `mine_trigger=0.01` and no cost
for passing over objects. The 0.01 is a placeholder, no published value was
found. The shield still limits the risk per step, so with a much larger
`mine_trigger` the vehicle avoids likely mines again.

```
python uuvsim/scripts/mag_runs.py --setup mlo --boundary water --variants map both check
python uuvsim/scripts/mag_runs.py --setup mlo-over --boundary water --variants check
```

Not modelled: the vehicle's own magnetism, dropouts, tides, magnetic storms.

```
python uuvsim/scripts/mag_runs.py --boundary clip water   # off / map / mines / both
uuv_viz --policy dest --mag_map 1 --mag_mines 1 [other flags]
```

The viewer runs with the sensor but doesn't draw the magnetic map. Python:
`Episode.mag_background`, the `mag`, `mag_drift` and `mag_drift_est` columns of
the log, `Belief.update(..., mag=...)`.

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
face the same map and noise. The RNG is implemented in-house instead of using
the compiler-dependent `std::` distributions, but results may still differ
slightly between compilers (floating-point maths).

## Current experiments

Work in progress, with no results or negative results so far:

* **Infinite grid** (`scripts/z2_runs.py`): the grid as a window on an
  unbounded world (`boundary="unknown"`). Doesn't work yet, no results.
* **GPU value net** (`scripts/train_value_gpu.py`): a CNN trained on the GPU
  to estimate the cost-to-go at the planners' search leaves. Negative result:
  not better than `rh` at depth 2 without it.

## Snapshots

Two example missions, selected from seeds 1-16 (15 of 16 succeed); true map on
the left of each image, belief on the right.

| good run (seed 3) | bad run (seed 10) |
|---|---|
| ![Good run at t=30](docs/viewer_example_good_t30.png) | ![Bad run at t=30](docs/viewer_example_bad_t30.png) |
| ![Good run at t=139, mission complete](docs/viewer_example_good_t139.png) | ![Bad run at t=200](docs/viewer_example_bad_t200.png) |

Validation on small grids:

| filter error vs exact (n=4) | quantized exact VI vs random (n=2) |
|---|---|
| ![Filter error](docs/filter_error_n4.png) | ![Exact VI](docs/exact_vi_n2_water.png) |

Every figure in `docs/` and the command that regenerates it: [docs/README.md](docs/README.md).
