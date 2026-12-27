# bspdn_thermal: steady-state thermal model of the BSPDN logic + memory package

This folder holds the thermal model of the chip designed in `../bspdn_tiles`: the 10 × 10-tile, 1.008 mm logic die
(greedy-repair design) with hybrid-bonded memory on top. Two packages are modelled, both with a heat sink:
lidded (die / TIM1 / Cu lid / TIM2 / sink) and lidless (die / TIM / sink).

All results are steady state, with the ambient at 25 °C. Nothing here was checked against a commercial solver.

## How to run (in this order)

```
python draw_package_schematics.py   # the two package schematics (figs/package_*.png)
python power.py                      # step 1: power per tile and per layer   -> out/power_layers.*
python keff.py                       # step 2: unit-cell effective k           -> out/keff.json
python run_package.py                # step 3: FEM + RC, 4 cases + sensitivity -> out/package_results.json, out/package_T_*.npz,
                                     #         and the electro-thermal iterations -> out/electrothermal.json   (~20 min, ~6 GB)
python plot_package.py               # figures of step 3
python run_submodels.py [case/spot]  # step 4: global -> tile -> region -> cell  -> out/submodels.json, figs/submodel_*
```

The scripts need numpy, scipy, matplotlib, scikit-fem and pyamg. `power.py` also imports `../bspdn_tiles`.
The GT2N ITF is read from `../GAA_PDK.zip`.

## Files

| file | content |
|---|---|
| `stack.py` | the package stack: every layer with its thickness, kz, kxy and footprint, each with its source |
| `power.py` | step 1: re-solves every tile's backside network with the domain port voltages, then splits the loss into cells, VBPR, BPR rail, nTSV, BSM, BSM-to-grid vias, global grid, bumps and package |
| `keff.py` | step 2: voxel unit cells (finite volume) for the BEOL (M0–M13 + RDL, one cell per level), FEOL + BPR (one nand2_x1 footprint), thinned Si + nTSV, BSM (BM1–BRDL), hybrid bond, µbumps and C4 |
| `femcore.py` | small scikit-fem solver on tensor hex meshes (Hex1), with anisotropic k, Robin and Dirichlet boundaries, LU or AMG-CG, and energy-balance helpers |
| `fem_package.py` | step 3a: the whole-package FEM |
| `rc_model.py` | step 3b: analytical compact resistance network with Lee–Song–Au–Moran (1995) spreading resistances |
| `electrothermal.py` | step 4b: Cu resistivity β and Lim leakage iterations, plus the runaway check |
| `submodel.py`, `run_submodels.py` | step 4: global-local sub-models with the cut-distance and energy-balance checks |
| `out/`, `figs/` | results and figures |

## Source tags

- [P]: Xie, Lyu & Wei (Purdue), ITherm 2024
- [LF]: Lau & Fan 2025, Ch. 4
- [LC]: Lau & Chiang 2026
- [L]: Lau, lidless example
- [SH]: Swaminathan & Han, Tab. 5.1
- [I]: Oprins et al. (imec), ITherm 2022
- [ITF]: GT2N ITF
- [cfg]: `bspdn_tiles/config.toml`
- [uc]: the unit-cell solves of step 2
- est.: my estimate, not taken from any reference

## Step 1: power map

| source | where it goes | total |
|---|---|---|
| cells (switching + leakage) | logic FEOL | 528.7 mW (leakage 13.8 mW at 25 °C) |
| BPR rails + VBPR | logic FEOL + BPR | 0.72 mW |
| nTSVs | thinned Si | 0.18 mW |
| BM1 straps / BSM-to-grid vias / global grid | BSM layer | 4.28 / 3.11 / 1.45 mW |
| µbumps | µbump layer | 0.20 mW |
| package planes | substrate, under the die | 0.59 mW |
| **total** | | **539.2 mW** |

Checks:
- The on-die sum is 9.739 mW, the same as the 9.74 mW in `bspdn_tiles/out/heatmaps.json`.
- Supply power minus all the sinks comes to 1e-13 W.

The figure is `figs/power_layers.png`.

## Step 2: effective conductivity (W/mK)

Metal conductivities come from the ITF sheet resistance by Wiedemann–Franz. This gives M0 41, M6 95, M13 284, BPR (Ru) 105 and gate 16 W/mK, which carries the size effect of imec Fig. 9.

Dielectrics:
- SiO₂: 1.4 [I]
- low-k: 0.3 (est.)
- spacer: 1.5 (est.)

Front-BEOL routing density is 40 % with vias at 10 % of crossings (est.).

| layer | t (µm) | kz | kxy |
|---|---|---|---|
| logic BEOL (GT2N M0–RDL; memory BEOL assumed equal) | 2.40 [ITF] | 1.19 | 28.3 |
| logic FEOL + BPR | 0.18 [ITF] | 4.65 | 8.9 |
| memory FEOL (no BPR) | 0.09 | 3.45 | 5.5 |
| thinned Si + Mo slit nTSV (all six templates) | 0.30 [cfg] | 54.8–55.0 | 53.1–54.8 |
| BSM, BM1–BRDL (P12.6 / P50.4) | 1.70 [ITF] | 0.59 / 0.58 | 17.3 / 17.1 |
| Cu hybrid bond (pads d 0.5 µm at 1 µm, est.) | 1.0 | 78.6 | 2.1 |
| µbumps (d 25 µm at 50 µm) / C4 (d 75 µm at 150 µm) | 15 / 50 | 15.1 | 6.0 |

The nTSVs are Mo-filled slits (40 × 420 / 840 nm along the rails, 0.30 µm deep, Zhao et al., IEEE TED 2024; model in `../bspdn_tiles/bspdn_tiles/ntsv.py`). They cover only 0.2–1.4 % of the area, and the size-limited Mo (about 58 W/mK by Wiedemann–Franz) is close to the 55 W/mK of the thinned Si, so they do not change its conductivity; the SiO₂ liner even lowers kxy slightly. `keff.tsi_ntsv_table()` makes these entries from `config.toml`. The stored package and sub-model outputs of this folder (`out/package_*`, `out/submodels.json`, figures) are from the earlier round-nTSV run; `../bspdn_coupled` has the slit results. The BSM sits in low-k dielectric with very few vias, so it is the weakest layer on the downward path.

## Step 3: whole package, FEM vs RC

Mesh and checks:
- The FEM has about 109k nodes (lidded) on a tensor hex mesh with 3 elements per tile.
- The energy balance closes to 3e-10 W in every case.

Boundary conditions:
- The top of the sink base is held by R_ca = 0.3 K/W.
- The board is either h = 10 W/m²K or R_ext = 20 K/W.

| case | FEOL max (°C) | FEOL mean, FEM | FEOL mean, RC | to sink | to board | down the die, then back up* |
|---|---|---|---|---|---|---|
| lidded, h 10 | 38.2 | 34.1 | 32.6 | 99.9 % | 0.1 % | 26.5 % via the lid feet |
| lidded, R_ext 20 | 37.6 | 33.6 | 32.1 | 87.2 % | 12.8 % | 17.4 % via the lid feet |
| lidless, h 10 | 56.4 | 52.3 | 53.2 | 99.2 % | 0.8 % | 9.1 % via the air gap |
| lidless, R_ext 20 | 46.3 | 42.1 | 42.5 | 60.3 % | 39.7 % | — |
| lidded, h 10, BEOL 10 µm [P] | 43.4 | 37.1 | 34.3 | | | |

\* This heat leaves the die downward through the BSM and µbumps, spreads in the substrate, and rises to the sink through the lid feet (lidded) or the air under the sink (lidless). It is already counted in "to sink".

What the results show:
- **The TIM dominates.** On the hottest tile the TIM1 drop is 6.0 K in the lidded package. In the lidless package the TIM (k = 1) drop is 24.5 K. The two BEOLs add about 2.3 K each.
- **The board only matters with R_ext = 20 K/W.** With h = 10 W/m²K over a 4 × 4 mm substrate, the board path is about 6250 K/W and carries almost nothing.
- **The lid feet form a third path.** For a 1 mm die, the substrate-to-lid-foot path through the adhesive carries 17–27 % of the heat. The RC model includes this path as a third node, but overestimates it, which is why the RC is 1.5 K below the FEM for the lidded package. For the lidless package the RC is within 0.9 K.
- **BEOL thickness is a big sensitivity.** The GT2N BEOL is 2.4 µm. Using the generic 10 µm [P] instead raises the peak by 5.2 K.

Figures:
- `figs/cross_sections.png`: every layer and the heat sink, all four cases
- `figs/cross_section_die_*.png`: zoom on the die region
- `figs/vertical_profiles.png`
- `figs/feol_tile_maps.png`
- `figs/fem_vs_rc.png`

## Step 4: global-local sub-models (Lau & Chiang 2026, Sec. 8.6.2.1)

Each level gets Dirichlet temperatures on all six faces, interpolated from its parent.

Spots:
- hottest tile (6,2), which is also the worst IR-drop tile
- typical tile (2,4)
- edge tile (6,0)
- the hottest tile of the lidless package

The levels are tile, then region, then cell. Below the tile level, the region model has explicit Ru rails, nTSVs and BM1 straps, and the cell model has the full 6 nm voxel FEOL with power in the nanosheets.

| check | result |
|---|---|
| energy balance (heat through the cut faces vs power inside) | within 3e-9 relative at every level |
| tile cut distance (halo 0 / 25 / 50 µm) | peak 38.144 / 38.102 / 38.102 °C: converged by 25 µm, and a 0 µm cut is 43 mK off |
| region cut distance (halo 1.3 vs 1.9 µm) | peak changes by 3 mK |
| cell cut distance (3 vs 5 cells) | self-heating 6.3 vs 7.5 mK |

What the zoom adds:
- **Tile level:** using region-resolution power moves the hottest-tile peak to the tile's top edge (toward the hotter neighbour). The local tile mean is 0.08 K above the global one.
- **Region and cell levels:** they add only mK. At the hottest tile, the region varies by about 20 mK. The nTSV columns are about 10–15 mK cooler, because heat leaks down through them. Cell self-heating is 5–8 mK at the hottest spot and below 1 mK at the typical spot, since one cell dissipates only 33 nW.
- So at this power density, the tile-level map is the temperature that matters.

## Step 4b: electro-thermal

The models:
- Metal losses scale as R(T) with β = 0.0039 /K (Todri-Sanial & Tan, Eq. 8.8). The same β is applied to Ru and W (est.).
- Leakage uses Lim (2013) Ch. 10, I_sub ∝ exp(−Vth/(n V_θ))(1 − exp(−Vdd/V_θ)), calibrated to the PDK leakage at 25 °C. Vth = 0.25 V and n = 1.5 are estimates; with them, leakage is 2.96× at 85 °C.

| case | power, iteration 0 → converged | leakage | PDN on die | FEOL max change | loop gain |
|---|---|---|---|---|---|
| lidded, h 10 | 539.2 → 542.6 mW | 13.8 → 16.8 mW | 9.74 → 10.10 mW | +0.06 K | 0.006 |
| lidless, h 10 | 539.2 → 550.6 mW | 13.8 → 24.1 mW | 9.74 → 10.81 mW | +0.59 K | 0.021 |

Both cases converge in 2 iterations: the third changes the result by less than 1 mK. The loop gain is far below 1, so there is no thermal runaway (Lim's criterion).

## Assumptions to revisit

- **Package sizes (est.):**
  - interposer 2 × 2 mm
  - substrate and lid 4 × 4 mm
  - lid foot ring 0.4 mm wide
  - sink base 6 × 6 × 2 mm Al
  - TIM1 50 µm
  - memory Si 100 µm
  - lid adhesive k = 1.5
- **Other estimated k values:** substrate kz 1, kxy 30; interposer BEOL kz 2, kxy 64.
- **Thinned Si:** modelled as Si at 0.5 µm, as in the config. The GT2N ITF puts SiO₂ (BM1_diel) under the BPR. This only affects the minor downward path.
- **BSM and thinned-Si k in the global model:** the P12.6 values are used for every tile. The six templates differ by less than 2 %.
- **Memory:** it has no power yet, but it is fully in the heat path, with a BEOL taken equal to the logic BEOL.
