# bspdn_tiles: nTSV template layout, IR-drop pipeline and RL environment

Choose one of six nTSV templates (3 pitches × 2 Mo slit sizes) for every tile of an n × n power map. The goal is the fewest and cheapest
nTSVs such that every tile meets the IR-drop budget and still fits the cells its logic needs. Each layout is drawn first, and the
circuit is extracted from that drawing, so the layout and the netlist always agree.

Run: open `bspdn_tiles_workflow.ipynb` and run all cells. It needs Python ≥ 3.11 with numpy, scipy, matplotlib and gdstk.
Gymnasium is optional. ngspice on the PATH is needed only for the ngspice checks (`RUN_SPICE`). The PDK is read from
`../GAA_PDK.zip` and cached in `out/pdk_*.pkl`.

## Files

| file | what it does |
|---|---|
| `config.toml` | every input and assumption: domain and tiles, PDK and cell, nTSV (pitches, slit widths and lengths, depth, etch slope, liner, Mo ρ with size effect, landing, KOZ margin, overlay), BSM, global grid, package, activity, power map, budgets, cost weights, simulation |
| `bspdn_tiles/config.py` | loads the TOML; `check_grid` validates or snaps the tile, the nTSV pitches, the grid and bump pitches to the row / slot / CPP grid; `scaled()` makes the small validation configuration |
| `bspdn_tiles/pdk.py` | GT2N data in one object: SITE (row height, CPP), the cell's LEF size and pins, ITF BPR / VBPR / BV0, and the cell's C_int, R_esr, leakage and switching charge (via `../bspdn_hier/gt2n_pdk.py`) |
| `bspdn_tiles/ntsv.py` | one slit nTSV (Zhao et al., IEEE TED 2024): taper, size-effect Mo resistivity, R_fill + calibrated backside landing, liner C, fill k, equivalent diameter |
| `bspdn_tiles/templates.py` | the 6 templates (pitch × slit size, `make_template` for any single one); R_tsv, liner C, rectangular KOZ, stagger, sanity checks (spacing, BM1 clearance and overlay margin) |
| `bspdn_tiles/geometry.py` | abstract layout of a tile: rails, cell slots with KOZ removal, TSV columns, regions, BSM, global grid, bumps; `extract()` gives the numbers, `region_table()` gives which cells sit between which nTSVs |
| `bspdn_tiles/layout.py` | GDS (gdstk; cells as array references) of a tile or the whole domain, PNG overview and zoom. `[pdk] use_pdk_gds = true` in config.toml places the original GT2N cell layout from the PDK GDS instead of the abstract rectangles (tile layers then move to the PDK layer numbers, see `layout.LAYERS_PDK_EXTRA` / `layer_map`) |
| `bspdn_tiles/circuit.py` | one element list → flat SPICE, hierarchical SPICE (one `.subckt` per region, ports = shared nodes) and a Python sparse MNA (DC, transient); ngspice runner |
| `bspdn_tiles/tilenet.py` | the full tile netlist from the geometry (`rail_model` full or half / 4-port), and the fast reduced tile model (`characterize`) that is exact at DC |
| `bspdn_tiles/powermap.py` | synthetic or file power map, cell demand, current waveforms, load-step scenario |
| `bspdn_tiles/domain.py` | joins the tiles through the shared grid ports, adds the bumps and package; static solve and dynamic transient; per-cell drop maps |
| `bspdn_tiles/validate.py` | full netlist against the reduced model and ngspice: tiles (flat, hierarchical, 4-port) and a 2 × 2 domain (static, transient, rail stitching) |
| `bspdn_tiles/evaluate.py` | metrics and cost of an assignment; baselines: uniform, greedy-hot, greedy-repair (static or static + dynamic) |
| `bspdn_tiles/env.py` | gym-style `TemplateEnv` (sequential or edit mode) and a random-policy check |
| `bspdn_tiles_workflow.ipynb` | the whole flow, in order |
| `out/` | GDS (`gds/`), SPICE decks (`spice/`), figures (`figs/`), `summary.json` |

## Order of the notebook
1. Load `config.toml`, read the PDK, check and snap the grid (1 mm, 10×10 tiles → 1.008 mm, 100.8 µm tiles, pitches 12.6 / 25.2 / 50.4 µm).
2. Build the six templates (R_tsv, KOZ, stagger).
3. Draw each template's tile, write the GDS and PNG.
4. Extract from the drawing: cells after KOZ, nTSV count, KOZ area, BPR / BSM / grid lengths, cells per region.
5. Write the full netlist (flat and hierarchical) at validation scale, and check the flat deck, the hierarchical deck, the 4-port deck and the reduced model against each other with ngspice.
6. Pre-characterize the six full-size templates (reduced, exact at DC; a few seconds).
7. Power map → demand (cells) and current per tile; utilization per template.
8. Check the domain model on a 2 × 2 full netlist (static exact; transient; the tile-edge cut).
9. Static IR maps and cost of the baselines (uniform ×6, greedy-hot, greedy-repair).
10. Dynamic IR (load step + clock ripple), and greedy-repair with the dynamic budget; domain GDS.
11. RL environment check.
12. `out/summary.json`.

## The nTSV is a Mo-filled slit (Zhao et al., IEEE TED 2024)
Following P. Zhao et al., "Backside Power Delivery With Relaxed Overlay for Backside Patterning Using Extreme Wafer
Thinning and Molybdenum-Filled Slit Nano Through Silicon Vias", IEEE TED 71(12), 2024, every nTSV is a rectangular slit,
not a round via:

| quantity | value | source |
|---|---|---|
| slit (Mo, BPR end) | 40 nm across the rail × 420 nm along it (840 nm = the second size) | paper Sec. II (40 × 420 nm, length tunable) |
| orientation | long axis along the BPR rail, orthogonal to the BM1 straps | paper Fig. 8 |
| depth (BPR floor → BSM1) = thinned Si | 0.30 µm | paper Sec. II (~300 nm below the BPR floor, Si thinned to the ESL) |
| etch slope | 88° (both directions) | paper Sec. IV-B, Fig. 10 |
| liner / barrier | SiO₂ 5 nm (assumed: not given) / none (barrier-free Mo) | paper Sec. II |
| Mo resistivity | ρ_bulk 5.3 µΩ·cm × (1 + 3.6 λ/w), λ = 11.2 nm → 11.6 µΩ·cm at the 34 nm BPR | fit to paper Fig. 9b |
| R per slit | 5.30 Ω (40 × 420), 2.60 Ω (40 × 840): R_fill over the taper + backside landing ρ_c / A_bot, ρ_c = 0.0141 Ω·µm² | calibrated to the 5.3 Ω of paper Fig. 10a |
| keep-out | `koz = "rect"` with `koz_margin_um` = 0.05 (chosen): slit + liner grown by 50 nm, 0.53 × 0.15 µm (40 × 420) / 0.95 × 0.15 µm (40 × 840), 8 % / 14 % cell loss at 12.6 µm pitch; `koz = "none"`: no cell lost (slit below the BPR trench) | margin is an assumption |
| stagger | l_out/2 + W_BM1/2 + BM1 space, so the opposite-net strap clears the slit end | layout rule |
| BM1 overlay margin | (l_bot − W_BM1)/2 = 87 nm per side for the 224 nm strap; warning below 70 nm | paper: 100 nm designed, < 70 nm measured |

Template names are `P<pitch>_w<width nm>L<length nm>`, e.g. `P12.60_w40L420`. An RL agent can build any single template with
`templates.make_template(cfg, idx, pitch, w_um, l_um)`; the slit sizes of the standard set are `config.toml [ntsv]
slit_widths_nm × slit_lengths_nm`. The GDS draws each slit as a sub-cell with the Mo slit (41/1, 41/2), its liner footprint
(41/10), the narrow backside end (41/11, 41/12) and the KOZ outline (42/0).

With `koz = "rect"`, the scaled validation (`validate.validate_tiles`) skips a template whose scaled pitch (1.26 µm at
scale 0.1) leaves a region without cells, and the 2 × 2 validation domain uses templates 2, 5, 3, 4.

## Modelling choices to know
* **nTSVs.** There is an nTSV on every BPR rail at every TSV column, so a pitch is the distance between columns along the rail.
  Vdd and Vss nTSVs are staggered by `s`. The BSM straps run along y through each column, and a template-independent global grid
  (BM4 along x, BRDL along y) joins the tiles and the bumps.
* **Tile edges.** The BPR rails are cut at the left and right tile edges, which lie midway between two TSV columns. The rails on
  the top and bottom edges are shared half and half between the two tiles. Both choices are exact by symmetry when the
  neighbouring tiles are identical. Otherwise the error stays in the half-region next to the edge, and `validate_domain` measures it.
* **Dynamic analysis.** It is quasi-static inside a tile: the cell voltages follow the port voltages and the instantaneous current.
  This resolves the package and grid droop but not the ps-scale ripple of single cells, and it reads slightly high (conservative)
  against the full netlist.
* **Current.** One cell type is used everywhere. A tile's current is spread uniformly over its placed cells, and its demand is
  `P / P_cell(α_nominal)`.

## Parasitic capacitances (added)
`config.toml [parasitics]` switches on the paper-based capacitances of `../bspdn_hier/parasitics.py` (each model cites its
source there): gate-to-BPR coupling in the cell C_int (Liu et al. TED 2025), BPR-BPR, BSM-BSM and global-grid coupling (Hwang
et al., conformal mapping), nTSV MOS capacitance (Bandyopadhyay et al. 2011) and nTSV-to-nTSV coupling through Si (Satheesh &
Salman 2013). They are stamped in the full tile netlist and summed into C_tile of the reduced model. `parasitics.enable = false`
gives the earlier estimates. `python run_parasitics_compare.py` compares both (`out/parasitics_compare.json`).
