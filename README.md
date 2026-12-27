# RL-based BSPDN sizing: code and data

This repository reproduces every figure and number of the paper.

| Folder | Content |
|---|---|
| `bspdn_paper/` | `paper_figures.ipynb` (one section per figure), `paper_lib.py`, and `out/` with the trained policy and the raw results (JSON / NPZ) |
| `bspdn_rl/` | RL environment, PPO agent, `rl_config.toml` |
| `bspdn_tiles/` | tile model of the BSPDN, `config.toml` (every electrical input and its source) |
| `bspdn_hier/` | parasitic capacitance models used by the tile model |
| `bspdn_thermal/` | package stack (`stack.py`, every layer and its source) and FEM |
| `bspdn_coupled/` | electrothermal coupling |
| `bspdn_demo/` | interactive demo: pick a cell, train or load a policy, design a random die, write its GDS (`demo.ipynb`) |

## Quick start

1. Python 3.11 or newer.
2. `pip install -r requirements.txt`
3. Obtain the GT2N PDK and place `GAA_PDK.zip` in the repository root, next to the `bspdn_*` folders.
   The PDK is not part of this repository.
4. `cd bspdn_paper` and run `jupyter notebook paper_figures.ipynb`, then *Run All*.

On the first run the PDK is extracted and the tile library is built and cached (about 0.5 GB, a few minutes).
The figures are written to `bspdn_paper/figs/` as PNG, PDF and SVG.
A full run from a fresh clone took about 3 minutes on a 4-core machine, because the long simulations
(training, the 100 unseen dies, the netlist validation) are read from `bspdn_paper/out/`.

## Rerunning the long simulations

Each cached result is recomputed when its file is deleted from `bspdn_paper/out/` (most functions also take `redo=True`):

| Result | Function in `paper_lib.py` |
|---|---|
| training of the policy | `train("main")` |
| 100 unseen dies (Fig. 9) | `unseen_benchmark("main", n=100)` |
| 50 repeated trainings (Fig. 10) | `repeatability(n_runs=50)` |
| full netlist vs model | `netlist_validation(n=50)` |
| Green's matrix | `green()` |

The repeated trainings take hours; they were run on a workstation and are stored in `bspdn_paper/out/repeat_K/`.
