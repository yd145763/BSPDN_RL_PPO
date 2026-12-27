# bspdn_paper: data figures of the paper

Open `paper_figures.ipynb` and run all cells. Change `FONT`, `LW`, `MS`, `FIGSIZE` in the first code cell to resize
every figure. Figures are written to `figs/` (PNG 600 dpi, PDF, SVG).

Folder layout (same as the other packages): put `bspdn_paper/` next to `bspdn_rl/`, `bspdn_tiles/`, `bspdn_coupled/`,
`bspdn_thermal/`, `bspdn_hier/` and `GAA_PDK.zip`. Python ≥ 3.11 with numpy, scipy, matplotlib, pandas, scikit-fem,
pyamg, gdstk.

`out/` already holds every result computed so far, so the notebook only redraws. Delete a file in `out/` (or pass
`redo=True`) to recompute it. Fig. 10 is the only long job: each retrain run is ~25 min on one core plus ~4 min of
dynamic IR, per scheme; runs already in `out/repeat_K/` and `out/repeat_S/` are kept, so the cell can be stopped and restarted. Set the environment
variable `PAPER_RUN_LONG=0` to only plot the runs that exist.

Settings for the whole paper (top of `paper_lib.py`): lidless package, board h = 10 W/m²K, lidless TIM k = 3.5 W/mK
(as in reports/lidless_tim_k35_run; bspdn_thermal/stack.py still says k = 1 and is patched in memory only). The RL code,
cost weights and training settings are unchanged (`bspdn_rl/rl_config.toml`); the lidless Green's matrix with the
k = 3.5 TIM is `out/green_lidless_tim3.5_h10.npz` and the PPO policy trained on it is `out/policy_main.npz`.

RL design options (2026-12-25): every die uses the standard keep-out around the slits, so a tile picks 1 of 12 options
(nTSV pitch × slit length × BSM width) and the observation has 32 features (`paper_lib.get_env`). The policy is
`out/policy_main.npz`. Fig. 10 runs go to `out/repeat_K/`.
