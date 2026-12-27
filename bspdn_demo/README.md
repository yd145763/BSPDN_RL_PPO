# bspdn_demo: from a GT2N cell to a 10 × 10 BSPDN die GDS

Open `demo.ipynb` and run all cells. It reads five standard cells from the GT2N PDK, lets you pick one (`CELL_ID`),
loads or trains the PPO policy for it, generates a random 10 × 10 power map (`SEED`), lets the policy design the BSPDN
of every tile, and writes the whole die as a GDS (`out/die_<cell>_seed<SEED>.gds`, open in KLayout).

Folder layout: `bspdn_demo/` next to `bspdn_paper/` (with its `out/green_lidless_tim3.5_h10.npz`), `bspdn_rl/`,
`bspdn_tiles/`, `bspdn_coupled/`, `bspdn_thermal/`, `bspdn_hier/` and `GAA_PDK.zip`. Python ≥ 3.11 with numpy, scipy,
matplotlib, pandas, gdstk, scikit-fem, pyamg.

* `out/policy_<cell>.npz`: a trained policy for each of the five cells (nand2_x1 = the paper's policy). Set `TRAIN = True`
  to train again (~7 min on 4 cores).
* The first use of a cell builds its 12 tile models (~30–60 s) and caches them in `out/lib_<cell>.pkl` (0.4–0.8 GB).
* Cells: inv_x1, nand2_x1, nor2_x1, aoi21_x1, buf_x2. Their widths divide the 100.8 µm tile together with the two-row
  height, so the die, bumps, package and Green's matrix are those of the paper. Sequential cells (dff) have no
  output-rise event in the PDK model and are not offered.
* Every cell uses the same assumed switching charge (C_L·V_DD = 1.4 fC); the cells differ in width (cell sites per tile),
  leakage, C_int and R_esr. Good for a demo, not a physical comparison of cells.
* aoi21_x1 is wide (420,000 sites per tile), so above ~145 W/cm² no option fits the cells within 88 % utilization:
  the policy cannot add nTSVs on the hottest tiles and the IR drop stays above the budget.
