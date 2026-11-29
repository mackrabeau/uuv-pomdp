# uuv-pomdp

Simulation and planning code for UUV mine countermeasures, modelled as a POMDP
(active SLAM on a grid).

| path | contents |
|---|---|
| `uuvsim/` | C++ simulator, filters and planners, with Python bindings, a viewer and experiment scripts. Start with `uuvsim/README.md`. |
| `reference/` | Python solver for tiny grids (n up to about 3). Used to check `uuvsim`. Run its scripts from this folder. |

Scripts write to `results/`, which is git-ignored.

The `legacy` branch holds the original Python project. `reference/` is the
later version that `uuvsim` is checked against.
