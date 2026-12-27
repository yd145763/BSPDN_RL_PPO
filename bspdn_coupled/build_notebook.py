"""Writes bspdn_coupled.ipynb (the notebook is generated from this file so that its cells stay readable in a diff).
usage: python build_notebook.py"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
C = []
import sys
sys.path.insert(0, HERE)
from notebook_zh import decorate, references_cell        # Chinese text and references under every markdown cell
md = lambda s: C.append(nbf.v4.new_markdown_cell(decorate(s.strip("\n"))))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# BSPDN electro-thermal flow: layout → IR drop and power → temperature → feedback

The notebook runs the full flow in three steps:

1. **Electrical at 25 °C.** Cell → region → tile → chip: layout and nTSV template per tile, (optional) GDS, cell
   area density and utilisation, static and dynamic IR drop, and the power map (heat per thermal layer). Sections 1–5.
2. **Thermal.** The package (compact RC and FEM, lidded and lidless), then the top-down zoom from the package to the
   hottest tile, the region between two nTSV columns, and 3 × 3 cells. Sections 6–6b.
3. **Feedback.** R(T) and leakage(T) go back into the electrical solve, which is re-run, then the package again, for
   two loops (`N_LOOPS`). The zoom is then repeated on the **converged** temperatures (hottest, typical and edge tile),
   and the IR drop is reported at the operating temperature. Sections 8–8b.

Sections 7, 9 and 10 are the analyses around the loop (correlations, nTSV sweep, capacitance). Section by section:

| step | what happens | code |
|---|---|---|
| 1 | config, PDK, grid snap, the nTSV templates, layout, reduced tile models | `../bspdn_tiles` |
| 2 | (optional) SPICE checks of the tile and domain models | `bspdn_tiles/validate.py`, `RUN_SPICE` |
| 3 | chip design (template per tile), static and dynamic IR drop | `bspdn_tiles/domain.py`, `evaluate.py` |
| 4 | heat per thermal layer: cells, BPR/VBPR, nTSV, BSM, grid, bumps, package | `coupled.electrical` (= `bspdn_thermal/power.py` for any design) |
| 5 | effective k of the thinned Si + nTSV and of the BSM, **per template** | `coupled.keff_table` (unit cells of `bspdn_thermal/keff.py`) |
| 6 | package thermal solve: RC (seconds) and FEM (about 1 min per case), lidded / lidless | `coupled.RCThermal`, `coupled.FEMThermal` |
| 6b | zoom at the 25 °C power map: package → tile → region → cell | `coupled.zoom` (sub-models of `bspdn_thermal/submodel.py`) |
| 7 | what correlates with temperature, and why | |
| 8 | electro-thermal feedback: R(T) and leakage(T) back into the IR drop, two loops | `coupled.electrothermal` |
| 8b | zoom at the converged temperatures, IR drop at operating temperature | `coupled.zoom` |
| 9 | nTSV pitch and slit-size sweep: temperature, IR drop and PDN loss | `coupled.sweep` |
| 10 | capacitance and transients: why only the average power heats the die | `coupled.column_transient`, `supply_power_vs_cap` |
| 11 | summary | `out/coupled_summary.json` |

**How the two sides are linked.**
* **Power → temperature (strong).** The cell power (switching + leakage) and the PDN I²R loss are the heat sources.
* **Geometry → temperature (weak here).** The nTSV pitch and slit size change the k of the thinned Si and, through the BM1
  strap density, the k of the BSM. That only matters for heat that leaves downward, toward the board.
* **Temperature → electrical (feedback).** Hot metal has more resistance (β = 0.0039 /K), so the IR drop and the I²R loss
  grow. Leakage also grows, by about 3× at 85 °C.
* **Capacitance and SPICE transients → temperature (none).** The thermal time constants are µs to s, while switching is ns,
  so only the average power matters. Section 10 checks this.

Nothing in `../bspdn_tiles` or `../bspdn_thermal` is changed. Run the cells in order. With the default flags the whole
notebook takes about 25 minutes on a 4-core PC and peaks at about 9 GB of RAM (the cell-level sub-model is the
largest). The FEM cases and the zoom are the slow part; `RUN_ZOOM = False` brings it back to about 10 minutes and 3.5 GB.
""")

code(r"""
# ---- flags ---------------------------------------------------------------------------------------------------------
RUN_SPICE    = False   # ngspice checks of section 2 (needs ngspice on the PATH; the python-only checks run with it)
RUN_FEM      = True    # package FEM (about 1 min and 3 GB per case). False: RC model only
RUN_FEM_SWEEP = True   # FEM check of the sweep for 2 templates in the lidless / R_ext 20 K/W package (about 2 min)
RUN_GREEDY   = False   # True: re-run greedy repair (static + dynamic, about 1-2 min); False: the saved design
RUN_EXTENDED = True    # extended sweep: 5 pitches x 3 slit lengths (about 3 min; outside the six real templates)
RUN_CAP_CHECK = True   # three 150 ns load-step transients with the total on-die capacitance scaled (about 1 min)
WRITE_GDS    = False   # True: tile GDS files, one per template (a few MB each), into out/gds (needs gdstk)
N_LOOPS      = 2       # electro-thermal feedback loops after the 25 C pass (step 3)
RUN_ZOOM     = True    # zoom package -> tile -> region -> cell (needs RUN_FEM; about 2 min per spot, peak ~9 GB)
ZOOM_AT_25C  = True    # also zoom the hottest tile of the 25 C pass (before feedback), for the before / after comparison
ZOOM_CHECKS  = False   # cut-distance checks at every level (tile halo 0/25/50 um, region halo x1.5, cell 5x3): ~3x the time

import os, sys, json, time, gc
import numpy as np
import matplotlib.pyplot as plt
HERE = os.path.abspath("")
sys.path.insert(0, HERE)
import coupled as cp                         # puts ../bspdn_tiles, ../bspdn_thermal and ../bspdn_hier on sys.path
from bspdn_tiles import layout as bl, validate as bv, evaluate as be, powermap as pm, templates as bt
OUT, FIG = cp.OUT, cp.FIG
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2})
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # fixed order
CASES = [("lidded", "h10"), ("lidded", "rext20"), ("lidless", "h10"), ("lidless", "rext20"), ("lidless", "rext1")]
CASE_LABEL = {"lidded_h10": "lidded, board h 10", "lidded_rext20": "lidded, R_ext 20 K/W", "lidless_h10": "lidless, board h 10",
              "lidless_rext20": "lidless, R_ext 20 K/W", "lidless_rext1": "lidless, R_ext 1 K/W (what-if)"}
CASE_COLOR = {f"{v}_{b}": SERIES[k] for k, (v, b) in enumerate(CASES)}
SUMMARY = {}
T_START = time.time()
""")

md(r"""
## 1. Electrical set-up: config, PDK, grid, templates, layout, GDS and cell density
*Step 1, electrical at 25 °C: the cell and the tile.*
Every input is in `../bspdn_tiles/config.toml`. The PDK is read from `../GAA_PDK.zip` and cached in
`../bspdn_tiles/out/pdk_*.pkl`. `cp.Ctx()` loads it, snaps the grid, builds the six templates (3 pitches × 2 Mo slit sizes), draws
every tile and characterizes the reduced tile models, which are exact at DC.

* **The nTSV is a Mo-filled slit** (Zhao et al., IEEE TED 2024): 40 nm wide across the rail, 420 nm (or 840 nm) long
  along it, self-aligned on top of the BPR and orthogonal to the BM1 straps, 0.30 µm deep with an 88° etch taper,
  SiO₂ liner, no barrier. Its resistance uses the size-effect Mo resistivity of the paper (Fig. 9b) and a backside
  landing resistance calibrated to the measured 5.3 Ω of the 40 × 420 nm slit (Fig. 10a). The model is
  `../bspdn_tiles/bspdn_tiles/ntsv.py`; every number is in `config.toml [ntsv]`.
* **Layout and GDS.** Each template is drawn as a tile (rows, cells, slit nTSVs on the rails with their rectangular
  keep-out zone, BPR, BSM, global grid, bumps). With `WRITE_GDS = True` every tile is written to
  `out/gds/TILE_<template>.gds`, with the Mo slit, its liner footprint, its narrow backside end and the KOZ outline on
  separate layers.
* **Cell area density.** The table gives, per template, the sites, the cells that fit after the KOZ, the KOZ loss and
  the cell area density (cells × cell area / tile area). Section 3 then gives the **utilisation** of the chip design: the
  cells each tile needs for its power, divided by the cells its template fits, against the limit in the config.
""")
code(r"""
ctx = cp.Ctx()
cfg, pdk, der, tmpls = ctx.cfg, ctx.pdk, ctx.der, ctx.tmpls
print(der.summary())
print(f"\n{'template':15s} {'pitch':>6s} {'slit nm':>8s} {'R_tsv':>7s} {'KOZ um':>11s} {'nTSV/tile':>10s} {'sites':>8s} {'cells/tile':>11s} {'KOZ loss':>8s} {'cell density':>12s}")
geo_tab = {}
for t, g in zip(tmpls, ctx.geoms):
    e = g.extract()
    dens = e["cells"] * pdk.cell_w * pdk.row_h / e["tile_um"] ** 2
    geo_tab[t.name] = dict(ntsv=e["ntsv"], sites=e["sites"], cells=e["cells"], koz_loss_pct=e["cell_loss_pct"], cell_area_density=dens,
                           slit_w_nm=t.width * 1e3, slit_l_nm=t.length * 1e3, r_tsv_ohm=t.r_tsv, warnings=bt.check_template(t, der, cfg))
    for wmsg in bt.check_template(t, der, cfg):
        print("   WARN", wmsg)
    print(f"{t.name:15s} {t.pitch:6.2f} {t.width * 1e3:3.0f}x{t.length * 1e3:<4.0f} {t.r_tsv:7.2f} {2 * t.koz_x:5.3f}x{2 * t.koz_y:5.3f} {e['ntsv']:10.0f} {e['sites']:8d} {e['cells']:11d} "
          f"{e['cell_loss_pct']:7.2f}% {dens * 100:11.2f}%")
print(f"cell {pdk.cell_w:.3f} x {pdk.row_h:.3f} um; cell area density = cells x cell area / tile area")
SUMMARY["layout"] = geo_tab
fig, axs = plt.subplots(2, 3, figsize=(12, 8))
for ax, g in zip(axs.ravel(), ctx.geoms):
    bl.plot_tile(g, cfg, ax)
fig.suptitle("one tile per template: slit nTSV columns (red Vdd, blue Vss) with KOZ band, global grid, bumps", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "tiles_overview.png"), dpi=120); plt.show()
if WRITE_GDS:
    os.makedirs(os.path.join(OUT, "gds"), exist_ok=True)
    for t, g in zip(tmpls, ctx.geoms):
        fn = os.path.join(OUT, "gds", f"TILE_{t.name}.gds")
        bl.write_tile_gds(g, pdk, cfg, fn)
        print(f"wrote {os.path.relpath(fn, HERE)} ({os.path.getsize(fn) / 1e6:.1f} MB)")
else:
    print("WRITE_GDS = False: no GDS written (set it to True to write out/gds/TILE_<template>.gds)")
""")

md(r"""
## 2. (Optional) checks of the electrical model against ngspice
The full tile netlist is checked against the reduced model and, with `RUN_SPICE = True`, against ngspice (flat,
hierarchical and 4-port decks). This is the same check as section 5 of `bspdn_tiles_workflow.ipynb`. With
`RUN_SPICE = False` the cell is skipped, because the models were already validated there.
""")
code(r"""
if RUN_SPICE:
    t0 = time.time()
    val_tiles = bv.validate_tiles(cfg, pdk, run_spice=True, verbose=False)
    bv.compare_modes(val_tiles)
    print(f"({time.time() - t0:.0f} s)")
else:
    print("RUN_SPICE = False: skipped (see bspdn_tiles_workflow.ipynb, sections 5 and 8, for the validated results)")
""")

md(r"""
## 3. The chip design, its cell utilisation and its IR drop
*Step 1, electrical at 25 °C: region, tile and chip.* The domain solve joins the 100 tiles, the global grid, the bumps and the
package, with every tile's reduced model (which holds its regions and cells).
The design is the dynamic greedy-repair assignment of `bspdn_tiles_workflow.ipynb` (saved in
`../bspdn_tiles/out/summary.json`), the same chip as in `../bspdn_thermal`. `RUN_GREEDY = True` re-runs the search.

**With the Mo slits this design is not feasible.** The 50 nm keep-out rectangle of a 40 × 420 nm slit, with the Vdd and Vss
slits staggered, blocks 8 % of the cell sites at the 12.6 µm pitch (6 % for the round r 50 nm nTSV). The hottest tile
then needs 0.886 of the sites it has, over the 0.88 limit, so the search moves it to the 25.2 µm pitch, and that tile
breaks the IR budgets (43.8 mV static, 92 mV dynamic). The same chip with the round design's pitches meets the IR budgets
(22.8 / 59.2 mV) but not the utilisation limit. `config.toml [ntsv] koz = "none"` (the slit under the BPR blocks no
cell) or a utilisation limit of 0.89 makes it feasible again.
""")
code(r"""
P = ctx.P
A = cp.design_assignment(ctx, "greedy" if RUN_GREEDY else "summary")
m_dyn = ctx.ev.evaluate(A, dynamic=True)
print(f"design: {m_dyn['ntsv']:.0f} nTSVs, worst static {m_dyn['worst_static_mV']:.2f} mV (budget {cfg.constraints.ir_budget_static_mV}), "
      f"worst dynamic {m_dyn['worst_dynamic_mV']:.1f} mV (budget {cfg.constraints.ir_budget_dynamic_mV}), feasible {m_dyn['feasible']}")
from matplotlib.colors import ListedColormap
cmapT = ListedColormap(["#0e3d7e", "#6aabf1", "#008a17", "#7fd38a", "#b3261e", "#f2a09a"][:len(tmpls)])
area_mm2 = (der.tile_um * 1e-3) ** 2
umax = cfg.constraints.max_utilization
print(f"cell utilisation (cells needed / cells that fit): max {m_dyn['max_util']:.3f}, mean {m_dyn['util'].mean():.3f}, limit {umax}; "
      f"{m_dyn['cells_req']:.0f} cells needed, {m_dyn['cells_fit']} fit")
fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
im = axs[3].imshow(m_dyn["util"], origin="lower", cmap="viridis", vmin=0, vmax=1); axs[3].set_title(f"cell utilisation (limit {umax})"); fig.colorbar(im, ax=axs[3])
im = axs[0].imshow(P / area_mm2, origin="lower", cmap="magma"); axs[0].set_title("power density (W/mm²)"); fig.colorbar(im, ax=axs[0])
im = axs[1].imshow(A, origin="lower", cmap=cmapT, vmin=-0.5, vmax=len(tmpls) - 0.5); axs[1].set_title("template per tile")
cb = fig.colorbar(im, ax=axs[1], ticks=range(len(tmpls))); cb.ax.set_yticklabels(ctx.names, fontsize=7)
im = axs[2].imshow(m_dyn["static_worst"], origin="lower", cmap="inferno"); axs[2].set_title("worst static IR drop per tile (mV)"); fig.colorbar(im, ax=axs[2])
for ax in axs: ax.grid(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "design.png"), dpi=120); plt.show()
SUMMARY["design"] = dict(assignment=A.tolist(), ntsv=m_dyn["ntsv"], worst_static_mV=m_dyn["worst_static_mV"],
                         worst_dynamic_mV=m_dyn["worst_dynamic_mV"], max_util=m_dyn["max_util"])
""")

md(r"""
## 4. Heat per thermal layer (the power map)
*Step 1, electrical at 25 °C: the power map that goes to the thermal step.*
`cp.electrical` re-solves every tile's full backside network with the port voltages of the static domain solution, and
puts each loss into the thermal layer where it happens:

| source | thermal layer |
|---|---|
| cells (switching + leakage), BPR rails, VBPR | logic FEOL + BPR |
| nTSVs | thinned Si + nTSV |
| BM1 straps, BSM-to-grid vias, global grid (BM4 / BRDL) | BSM |
| micro-bumps | micro-bump layer |
| package planes | substrate |

The check against `../bspdn_thermal/out/power_layers.npz`, written by `power.py` for the same design, must give zero.
""")
code(r"""
t0 = time.time()
E0 = cp.electrical(ctx, A)
print(f"({time.time() - t0:.0f} s)  cells {E0['P_cells_W'] * 1e3:.1f} mW (leakage {E0['P_leak_W'] * 1e3:.2f} mW at 25 C), "
      f"PDN on die {E0['loss_on_die_mW']:.3f} mW, bumps {E0['loss_bumps_mW']:.3f} mW, package {E0['loss_pkg_mW']:.3f} mW, "
      f"supply - sinks = {E0['energy_check_mW']:.1e} mW")
for k in ("vbpr", "rail", "ntsv", "bsm", "via_bsm_grid", "grid"):
    print(f"   {k:14s} {E0[k].sum() * 1e3:8.3f} mW")
ref = os.path.join(cp.THERMAL, "out", "power_layers.npz")
if os.path.exists(ref) and not RUN_GREEDY:
    R = np.load(ref)
    print("largest difference to bspdn_thermal/power.py:",
          max(float(np.abs(E0[k] - R[k]).max()) for k in ("cells", "rail", "ntsv", "bsm", "via_bsm_grid", "grid", "bump_tile")), "W")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (arr, tt, cm) in zip(axs, [(E0["cells"] / area_mm2, "cell power (W/mm²)", "magma"),
                                   (E0["pdn_tile"] * 1e6, "PDN I²R loss on die (µW per tile)", "magma"),
                                   (E0["pdn_tile"] / E0["cells"] * 100, "PDN loss / cell power (%)", "viridis")]):
    im = ax.imshow(arr, origin="lower", cmap=cm); ax.set_title(tt); fig.colorbar(im, ax=ax); ax.grid(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "power_maps.png"), dpi=120); plt.show()
SUMMARY["power"] = {k: E0[k] for k in ("P_cells_W", "P_leak_W", "loss_on_die_mW", "loss_bumps_mW", "loss_pkg_mW", "P_supply_W", "energy_check_mW")}
""")
md(r"""
The PDN loss is only about 2 % of the cell power. So even a large change in the PDN (more or fewer nTSVs) can change the
heat by at most a few mW out of 539 mW.
""")

md(r"""
## 5. Effective conductivity of the two template-dependent layers
Only two layers of the stack depend on the nTSV template:
* **Thinned Si + nTSV (0.30 µm, the slit depth).** The unit cell is the real template geometry: pitch × 2 rows, with
  the Vdd slit and the staggered Vss slit along their rails, each the mean Mo cross-section over the taper inside its
  SiO₂ liner (`keff.slit_cell`). The Mo k comes from the size-effect resistivity by Wiedemann–Franz (about 58 W/mK, close
  to the 55 W/mK of the thinned Si).
* **BSM, BM1–BRDL (1.7 µm).** One BM1 strap pair per TSV column, so the column pitch sets the metal density and the
  number of via stacks to BM4. The unit cells take 15–45 s each and are cached in `out/keff_templates.json`.

Every other layer is the same as in `../bspdn_thermal/out/keff.json`.
""")
code(r"""
t0 = time.time()
tab = cp.keff_table(ctx)
print(f"({time.time() - t0:.0f} s)\n{'template':15s} {'Si+nTSV kz':>10s} {'kxy':>7s} {'fill %':>7s} {'BSM kz':>7s} {'kxy':>7s}")
for n, d in tab.items():
    print(f"{n:15s} {d['tsi']['kz']:10.2f} {d['tsi']['kxy']:7.2f} {d['tsi']['f_fill'] * 100:7.3f} {d['bsm']['kz']:7.3f} {d['bsm']['kxy']:7.2f}")
ke = cp.st.load_keff()
L = cp.st.build("lidded")
A_die = (2 * cp.st.DIE_HALF * 1e-6) ** 2
print("\n1-D vertical resistance of each die layer over the 1 mm² die (K/W):")
for l in L:
    if l["half"] == cp.st.DIE_HALF:
        print(f"   {l['name']:26s} t {l['t']:7.2f} um  kz {l['kz']:7.2f}  R {l['t'] * 1e-6 / (l['kz'] * A_die):7.3f}")
""")
md(r"""
**Reading.** Even the densest template puts only about 1.4 % of Mo in the thinned Si, and the size-limited Mo (about
58 W/mK) conducts heat about as well as the thinned Si (55 W/mK), so its kz stays at 54.8–55.0 W/mK; the SiO₂ liner even
lowers it slightly. This layer is 0.30 µm thick, so its resistance is about 0.005 K/W either way. The BSM is the weak layer on the
downward path (about 2.9 K/W), because it is mostly low-k dielectric. Its kz depends on the column pitch, but only from 0.58
to 0.59 W/mK. That is why the nTSVs themselves cannot move the temperature much in this stack. Section 9 tests a design
change that would.
""")

md(r"""
## 6. Package thermal solve: RC and FEM
*Step 2, thermal: the package.*
Both models are those of `../bspdn_thermal` (stack in `stack.py`, compact network in `rc_model.py`, FEM mesh and boundary
conditions in `fem_package.py`). The changes here are as follows:
* every tile gets the thinned-Si and BSM k of its own template. The FEM does this per element, and the RC model uses the
  die average;
* the FEM uses AMG-CG instead of LU. That takes about 25 s and 3 GB, instead of 4.5 min and 8 GB, and gives the same
  temperatures to within 1 mK;
* there is one extra what-if board, **R_ext = 1 K/W**: a cold plate under the board (dual-sided cooling). It is the case
  where the downward path, and so the nTSVs, could matter most.

The electro-thermal iterations of section 8 (step 3) reuse each FEM factorisation, so they run inside this loop for the
h 10 cases, and each FEM is freed before the next case to keep the memory at about 3 GB. Iteration 0 of that loop *is* the
step-2 package solve at the 25 °C power map. After the 25 °C solve and after the last loop, a small snapshot (stack, mesh
lines, temperature grid and the power that produced it) is kept, so the zoom of sections 6b and 8b can run after the
3 GB solver is freed.
""")
code(r"""
src0 = cp.sources(E0)
kmean = cp.mean_keff(tab, ctx.names, A)
TH, ET, SNAP = {}, {}, {}
ET_CASES = [("lidded", "h10"), ("lidless", "h10")]
def keep_snapshot(key):
    def hook(k, th, E_op, src, Tl):
        if k == 0 or k == N_LOOPS:
            SNAP.setdefault(key, {})[k] = cp.snapshot(th, E_op, src, A, tab, ctx.names, label=f"{key} " + ("25 C power" if k == 0 else f"loop {k}"))
    return hook
for v, b in CASES:
    key = f"{v}_{b}"
    r = cp.RCThermal(v, b, keff=kmean).solve(src0)
    TH[key] = dict(rc_T_mean=r["T_feol_mean"], rc_down=1 - r["up_fraction"], R_up=r["R_up"], R_down=r["R_down"])
    print(f"{key:15s} RC: FEOL mean {r['T_feol_mean']:6.2f} C, {100 * (1 - r['up_fraction']):5.1f} % of the heat to the board", flush=True)
for v, b in CASES:
    key = f"{v}_{b}"
    if not RUN_FEM or b == "rext1":
        if not RUN_FEM and (v, b) in ET_CASES:
            ET[key] = cp.electrothermal(ctx, A, cp.RCThermal(v, b, keff=kmean), n_iter=N_LOOPS, E0=E0, verbose=False)
        continue
    t0 = time.time()
    pk = cp.fem(v, b, A, tab, ctx.names)
    r = pk.solve(src0)
    TH[key].update(fem_T_mean=r["T_feol_mean"], fem_T_max=r["T_feol_max"], fem_down=1 - r["up_fraction"],
                   energy_balance_W=r["energy_balance_W"], T_tile=r["Tl"]["feol"])
    print(f"{key:15s} FEM: FEOL max {r['T_feol_max']:6.2f} C, mean {r['T_feol_mean']:6.2f} C, to board {100 * (1 - r['up_fraction']):5.1f} %, "
          f"energy balance {r['energy_balance_W']:.1e} W  ({time.time() - t0:.0f} s)", flush=True)
    if (v, b) in ET_CASES:
        print("  electro-thermal iterations (it 0 = 25 C electrical, it 1..N_LOOPS = feedback loops):")
        ET[key] = cp.electrothermal(ctx, A, pk, n_iter=N_LOOPS, E0=E0, on_solve=keep_snapshot(key))
    del pk
import gc; gc.collect()
SUMMARY["thermal"] = TH
""")
code(r"""
print(f"{'case':32s} {'FEM max':>8s} {'FEM mean':>9s} {'RC mean':>8s} {'to board':>9s}   (C, C, C, %)")
for key, d in TH.items():
    print(f"{CASE_LABEL[key]:32s} {d.get('fem_T_max', np.nan):8.2f} {d.get('fem_T_mean', np.nan):9.2f} {d['rc_T_mean']:8.2f} "
          f"{100 * d.get('fem_down', d['rc_down']):9.1f}")
fem_keys = [k for k in TH if "T_tile" in TH[k]]
if fem_keys:
    fig, axs = plt.subplots(1, len(fem_keys), figsize=(3.4 * len(fem_keys), 3.3))
    axs = np.atleast_1d(axs)
    for ax, k in zip(axs, fem_keys):
        im = ax.imshow(TH[k]["T_tile"], origin="lower", cmap="inferno"); ax.set_title(CASE_LABEL[k] + "\nFEOL tile mean (C)", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046); ax.grid(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "feol_tile_T.png"), dpi=120); plt.show()
""")

md(r"""
## 6b. Zoom at the 25 °C power map: package → tile → region → cell
*Step 2, thermal: the zoom.* The package FEM has 3 elements per tile, so it gives the tile temperatures but not what
happens inside a tile. The zoom cuts finer local models out of their parent and puts the parent temperature on every
cut face (global-local sub-modelling, Lau & Chiang 2026, Sec. 8.6.2.1). It is the code of `../bspdn_thermal/submodel.py`,
driven here by the coupled package result and the coupled power:

| level | box | what is explicit | heat |
|---|---|---|---|
| tile | 100.8 µm tile + 50 µm halo | homogenised layers, with the tile's own template k | cell power at region resolution for the worst-IR tile (heat maps of `bspdn_tiles`), uniform elsewhere |
| region | two nTSV columns × 16 rows + halo | Ru BPR rails, Mo slit nTSVs (with liner, along the rails), BM1 straps, the BSM levels of the tile's column pitch | rail loss along the rails, nTSV and strap I²R |
| cell | 3 × 3 nand2_x1 around the hot spot | full FEOL voxels (6 nm): BPR, VBPR, gates, contacts, nanosheets | cell power in the nanosheets |

Each level checks its energy balance (heat out through the cut faces = power inside). With `ZOOM_CHECKS = True` the
cut-distance study of `run_submodels.py` is repeated as well. This pass uses the package at the 25 °C power map
(iteration 0), hottest tile only. Section 8b repeats every spot on the converged temperatures.
""")
code(r"""
ZOOM0, SPOTS = {}, {}
if RUN_ZOOM and SNAP:
    SPOTS = cp.zoom_spots(SNAP["lidded_h10"][N_LOOPS].T_tile if "lidded_h10" in SNAP else next(iter(SNAP.values()))[N_LOOPS].T_tile)
    print("zoom spots (from the converged lidded package):", SPOTS)
    if ZOOM_AT_25C:
        for key in SNAP:
            z = cp.zoom(ctx, SNAP[key][0], SPOTS["hottest"], tab, checks=ZOOM_CHECKS)
            ZOOM0[f"{key}/hottest"] = z
            cp.plot_zoom(z, SNAP[key][0], os.path.join(FIG, f"zoom25_{key}_hottest.png"),
                         f"{CASE_LABEL[key]}, 25 °C power map: hottest tile {SPOTS['hottest']} ({z['template']}), T (°C)"); plt.show()
            gc.collect()
        for r in cp.zoom_table(ZOOM0):
            print(f"{r['key']:22s} package tile mean {r['T_package_tile_mean']:7.3f}  tile max {r['T_tile_max']:7.3f}  "
                  f"region max {r['T_region_max']:7.3f}  cell max {r['T_cell_max']:7.3f} C  (cell self-heating {r['self_heating_mK']:.1f} mK)")
    else:
        print("ZOOM_AT_25C = False: the zoom runs once, on the converged temperatures (section 8b)")
else:
    print("RUN_ZOOM = False or RUN_FEM = False: no zoom (it needs the package FEM)")
""")

md(r"""
## 7. What correlates with temperature
Each dot below is one tile of the FEM solution (lidded, board h 10). The three panels test three candidates.
* **Power density** is the cause, and the temperature follows it (r ≈ 0.94). What is left after a linear fit is about
  0.3 K of spread from neighbour heating and the die edge.
* **IR drop hardly correlates** (r ≈ 0.3, and only through one tile). The design gives the hot tiles the dense
  templates, so most tiles end up with a similar drop. The worst IR tile (6, 2) is also the hottest tile only because it
  has the most power (and, with the slits, the 25.2 µm pitch, see section 3).
* **PDN loss correlates** (r ≈ 0.75), but as a symptom: it grows with the tile current squared. It is less than 2 % of the
  heat.
* **The template** (colour) follows the power, because the design put the dense templates on the hot tiles. It does not
  cause the temperature.

The bar chart below compares the size of each lever.
""")
code(r"""
key = "lidded_h10" if "T_tile" in TH.get("lidded_h10", {}) else None
if key:
    Tt = TH[key]["T_tile"]
    pd_ = (P / area_mm2).ravel(); ir = m_dyn["static_worst"].ravel(); ls = (E0["pdn_tile"] * 1e6).ravel(); tt = Tt.ravel()
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (x, lab) in zip(axs, [(pd_, "tile power density (W/mm²)"), (ir, "worst static IR drop (mV)"), (ls, "PDN loss on die (µW per tile)")]):
        for a, nm in enumerate(ctx.names):
            sel = A.ravel() == a
            if sel.any():
                ax.scatter(x[sel], tt[sel], s=28, color=SERIES[a], edgecolor="white", linewidth=0.8, label=nm)
        rr = np.corrcoef(x, tt)[0, 1]
        ax.set_xlabel(lab); ax.set_title(f"Pearson r = {rr:.3f}", fontsize=9)
    axs[0].set_ylabel("FEOL tile temperature (C)"); axs[0].legend(fontsize=7, title="template", title_fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "correlations.png"), dpi=120); plt.show()
    # partial check: does the template explain anything once power density is accounted for?
    X = np.c_[np.ones_like(pd_), pd_]
    res_ = tt - X @ np.linalg.lstsq(X, tt, rcond=None)[0]
    print(f"after a linear fit on power density, the residual spread is {res_.std() * 1e3:.0f} mK "
          f"(neighbour heating and the die edge, not the template)")
""")
md(r"""
The size of each lever is computed below with the compact model. Each bar is the change of the die-mean FEOL temperature
when one input moves as stated, with everything else fixed:
* **power +10 %**: every cell's activity is 10 % higher;
* **densest ↔ sparsest template**: all tiles P12.60_w40L840 instead of all P50.40_w40L420, with the k change and the PDN loss
  change (section 9 has the full sweep);
* **R(T) + leakage(T) feedback**: the converged electro-thermal result minus the result at 25 °C (run for the h 10 cases
  only, so the R_ext 20 bars are empty);
* **total on-die capacitance ×0.01**: section 10. The average power changes by less than 0.02 %, which is 0.0 K.
""")
code(r"""
def rc_T(v, b, src, keff):
    return cp.RCThermal(v, b, keff=keff).solve(src)["T_feol_mean"]
levers = {}
i_dense = max(range(len(ctx.tmpls)), key=lambda a: (-ctx.tmpls[a].pitch, ctx.tmpls[a].area))      # densest pitch, largest slit
i_sparse = min(range(len(ctx.tmpls)), key=lambda a: (-ctx.tmpls[a].pitch, ctx.tmpls[a].area))     # sparsest pitch, smallest slit
E_d = cp.electrical(ctx, be.uniform(ctx.ev, i_dense)); E_s = cp.electrical(ctx, be.uniform(ctx.ev, i_sparse))
for v, b in CASES[:4]:
    key = f"{v}_{b}"
    base = rc_T(v, b, src0, kmean)
    hot = rc_T(v, b, {k: x * 1.1 for k, x in src0.items()}, kmean)
    nd, ns = ctx.names[i_dense], ctx.names[i_sparse]
    td = rc_T(v, b, cp.sources(E_d), dict(tsi=tab[nd]["tsi"], bsm=tab[nd]["bsm"]))
    ts = rc_T(v, b, cp.sources(E_s), dict(tsi=tab[ns]["tsi"], bsm=tab[ns]["bsm"]))
    fb = (ET[key]["history"][-1]["T_feol_mean_C"] - ET[key]["history"][0]["T_feol_mean_C"]) if key in ET else np.nan
    levers[key] = {"power +10 %": hot - base, "densest vs sparsest template": ts - td, "R(T) + leakage(T) feedback": fb, "on-die capacitance x0.01": 0.0}
names_l = list(next(iter(levers.values())).keys())
fig, ax = plt.subplots(figsize=(9, 3.6))
w = 0.2
for q, (key, d) in enumerate(levers.items()):
    ax.barh(np.arange(len(names_l)) + (q - 1.5) * w, [d[n] for n in names_l], w * 0.9, color=CASE_COLOR[key], label=CASE_LABEL[key])
ax.set_yticks(range(len(names_l))); ax.set_yticklabels(names_l); ax.invert_yaxis()
ax.set_xlabel("change of the FEOL mean temperature (K)"); ax.legend(fontsize=7, loc="lower right"); ax.set_title("size of each lever (compact model)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "levers.png"), dpi=120); plt.show()
for key, d in levers.items():
    print(f"{CASE_LABEL[key]:28s} " + "  ".join(f"{n}: {x:+.3f} K" for n, x in d.items()))
SUMMARY["levers_K"] = levers
""")

md(r"""
## 8. Electro-thermal feedback into the IR drop
*Step 3, feedback.* Iteration 0 is the 25 °C electrical result of step 1 with its package temperature (step 2). Each of
the `N_LOOPS` = 2 loops after it does the following:
1. it raises each tile's leakage to its FEOL temperature (Lim 2013, calibrated to the PDK leakage at 25 °C), which raises
   the tile current;
2. it re-solves the IR drop and every PDN loss at that power map;
3. it scales every drop and every metal loss by R(T)/R₀ = 1 + β (T − 25 °C), with each loss at the temperature of its own
   layer;
4. it solves the temperature again.

This differs from `bspdn_thermal/electrothermal.py`, which scaled the losses at fixed current and did not report the
IR drop. The IR budget of the electrical flow (25 mV) was set at 25 °C. The question here is whether the design still
meets it at its operating temperature.
""")
code(r"""
budget = cfg.constraints.ir_budget_static_mV
fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
for key, r in ET.items():
    h = r["history"]
    it = [x["iteration"] for x in h]
    axs[0].plot(it, [x["T_feol_max_C"] for x in h], "-o", ms=5, color=CASE_COLOR[key], label=CASE_LABEL[key])
    axs[1].plot(it, [x["worst_IR_mV"] for x in h], "-o", ms=5, color=CASE_COLOR[key], label=CASE_LABEL[key])
    print(f"{CASE_LABEL[key]}: power {h[0]['P_total_W'] * 1e3:.1f} -> {h[-1]['P_total_W'] * 1e3:.1f} mW, leakage {h[0]['leakage_W'] * 1e3:.2f} -> "
          f"{h[-1]['leakage_W'] * 1e3:.2f} mW, PDN on die {h[0]['pdn_on_die_mW']:.2f} -> {h[-1]['pdn_on_die_mW']:.2f} mW, "
          f"FEOL max {h[0]['T_feol_max_C']:.2f} -> {h[-1]['T_feol_max_C']:.2f} C, worst IR {h[0]['worst_IR_mV']:.2f} -> {h[-1]['worst_IR_mV']:.2f} mV "
          f"(budget {budget}), loop gain {r['loop_gain']:.3f}, runaway {r['runaway']}")
axs[1].axhline(budget, color="#666666", ls="--", lw=1); axs[1].text(0, budget, " static budget", va="bottom", fontsize=7, color="#666666")
axs[0].set_xlabel("iteration"); axs[0].set_ylabel("FEOL max (C)"); axs[1].set_xlabel("iteration"); axs[1].set_ylabel("worst static IR drop (mV)")
axs[0].legend(fontsize=7)
k_hot = max(ET, key=lambda k: ET[k]["history"][-1]["T_feol_max_C"])
inc = ET[k_hot]["history"][-1]["drop"] - ET[k_hot]["history"][0]["drop"]
im = axs[2].imshow(inc, origin="lower", cmap="magma"); axs[2].set_title(f"IR drop increase, {CASE_LABEL[k_hot]} (mV)", fontsize=8)
fig.colorbar(im, ax=axs[2]); axs[2].grid(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "electrothermal.png"), dpi=120); plt.show()
SUMMARY["electrothermal"] = {k: dict(loop_gain=r["loop_gain"], runaway=r["runaway"],
                                     history=[{q: x for q, x in h.items() if q not in ("drop", "Tl_feol")} for h in r["history"]])
                             for k, r in ET.items()}
""")
md(r"""
**Reading.** The loop gain is far below 1, so there is no thermal runaway, and two loops converge (the second loop
changes the FEOL peak by less than 1 mK). The feedback
matters more for the **IR drop** than for the temperature. The leakage current and β·ΔT together raise the worst drop by
about 5 % in the lidded package (43.8 → 46.0 mV) and about 13 % in the lidless one (43.8 → 49.5 mV). With the slits the
design is already over the 25 mV budget at 25 °C in its hottest tile (section 3); with the round nTSVs it was sized to
23.0 mV and went over the budget only in the lidless package (26.0 mV). To check the budget where it matters, the template search could
check the budget at the operating temperature: multiply the drop by 1 + β (T_tile − 25 °C) inside `evaluate.py`, or
lower the 25 °C budget by that factor.
""")

md(r"""
## 8b. Zoom at the converged temperatures, and the IR drop at operating temperature
*Step 3, result.* The zoom of section 6b is repeated on the package solution of the last loop, with the power of the last
loop (leakage at temperature, every metal loss at its R(T)): the hottest, a typical and an edge tile of the lidded
package (the edge tile at tile level only, as in `run_submodels.py`) and the hottest tile of the lidless one. The cell
after it gives the IR drop of every tile at its operating temperature next to the 25 °C value.
""")
code(r"""
ZOOM = {}
if RUN_ZOOM and SNAP:
    runs = [("lidded_h10", sp) for sp in ("hottest", "typical", "edge")] + [("lidless_h10", "hottest")]
    for key, sp in runs:
        if key not in SNAP:
            continue
        snap = SNAP[key][N_LOOPS]
        z = cp.zoom(ctx, snap, SPOTS[sp], tab, levels=("tile",) if sp == "edge" else ("tile", "region", "cell"), checks=ZOOM_CHECKS)
        ZOOM[f"{key}/{sp}"] = z
        cp.plot_zoom(z, snap, os.path.join(FIG, f"zoom_{key}_{sp}.png"),
                     f"{CASE_LABEL[key]}, converged (loop {N_LOOPS}): {sp} tile {SPOTS[sp]} ({z['template']}), T (°C)"); plt.show()
        gc.collect()
    print(f"\n{'case / spot':24s} {'tile':>7s} {'template':>12s} {'package':>8s} {'tile max':>9s} {'region max':>11s} {'rail max':>9s} {'cell max':>9s} {'self-heat':>10s}")
    for r in cp.zoom_table(ZOOM):
        print(f"{r['key']:24s} {str(r['tile']):>7s} {r['template']:>12s} {r['T_package_tile_mean']:8.3f} {r['T_tile_max']:9.3f} "
              f"{r['T_region_max']:11.3f} {r['T_rail_max']:9.3f} {r['T_cell_max']:9.3f} {r['self_heating_mK']:7.1f} mK")
    for k0, z0 in ZOOM0.items():
        if k0 in ZOOM:
            z1 = ZOOM[k0]
            print(f"{k0}: feedback raises the cell channel max by {(z1['cell']['T_channel_max_C'] - z0['cell']['T_channel_max_C']) * 1e3:+.0f} mK "
                  f"({z0['cell']['T_channel_max_C']:.3f} -> {z1['cell']['T_channel_max_C']:.3f} C)")
    bad = [(k, lv, c["energy_balance_rel"]) for k, z in ZOOM.items() for lv in ("tile_checks", "region_checks", "cell_checks") for c in z.get(lv, [])
           if abs(c["energy_balance_rel"]) > 1e-6]
    print("energy balance of every sub-model within 1e-6:", not bad, bad if bad else "")
    if ZOOM_CHECKS:
        for k, z in ZOOM.items():
            print(k, "cut distance: tile max", [round(c["T_max_C"], 4) for c in z["tile_checks"]],
                  "region max", [round(c["T_device_max_C"], 4) for c in z.get("region_checks", [])],
                  "cell max", [round(c["T_channel_max_C"], 4) for c in z.get("cell_checks", [])])
else:
    print("RUN_ZOOM = False or RUN_FEM = False: no zoom")
SUMMARY["zoom_25C"] = {k: {q: v for q, v in z.items() if q != "_views"} for k, z in ZOOM0.items()}
SUMMARY["zoom_converged"] = {k: {q: v for q, v in z.items() if q != "_views"} for k, z in ZOOM.items()}
SUMMARY["zoom_spots"] = {k: list(v) for k, v in SPOTS.items()}
""")
code(r"""
# IR drop at operating temperature (last loop) next to the 25 C drop of step 1
keys = [k for k in ("lidded_h10", "lidless_h10") if k in ET]
fig, axs = plt.subplots(1, 1 + len(keys), figsize=(4.3 * (1 + len(keys)), 3.6))
d0 = ET[keys[0]]["history"][0]["drop"]
vmax = max(ET[k]["history"][-1]["drop"].max() for k in keys)
panels = [(d0, "worst static IR drop at 25 °C (mV)")] + [(ET[k]["history"][-1]["drop"], f"at operating T, {CASE_LABEL[k]} (mV)") for k in keys]
for ax, (Z, tt) in zip(axs, panels):
    im = ax.imshow(Z, origin="lower", cmap="inferno", vmin=0, vmax=vmax); ax.set_title(tt, fontsize=8); fig.colorbar(im, ax=ax); ax.grid(False)
    if (Z > budget).any():
        ax.contour(Z, levels=[budget], colors="cyan", linewidths=1)
fig.suptitle(f"cyan: the {budget} mV static budget", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "ir_operating.png"), dpi=120); plt.show()
print(f"{'case':24s} {'worst IR 25 C':>14s} {'worst IR at T':>14s} {'mean IR at T':>13s} {'tiles over budget':>18s} {'FEOL max':>9s}")
SUMMARY["ir_operating"] = {}
for k in keys:
    h0, h1 = ET[k]["history"][0], ET[k]["history"][-1]
    nover = int((h1["drop"] > budget).sum())
    print(f"{CASE_LABEL[k]:24s} {h0['worst_IR_mV']:11.2f} mV {h1['worst_IR_mV']:11.2f} mV {h1['mean_IR_mV']:10.2f} mV {nover:18d} {h1['T_feol_max_C']:7.2f} C")
    SUMMARY["ir_operating"][k] = dict(worst_IR_25C_mV=h0["worst_IR_mV"], worst_IR_op_mV=h1["worst_IR_mV"], mean_IR_op_mV=h1["mean_IR_mV"],
                                      tiles_over_budget=nover, budget_mV=budget, T_feol_max_C=h1["T_feol_max_C"], drop_op_mV=h1["drop"])
""")
md(r"""
**Reading.** The zoom confirms the package FEM. Inside the hottest tile, the cell power at region resolution adds about
0.5 K over the tile mean. The region with the explicit rails, slits and straps is about 80 mK above its parent: the hottest
tile now has the 25.2 µm pitch, so its BPR segments are twice as long and carry the rail loss that the homogenised tile
spreads out. One cell heats itself by only about 8 mK: 33 nW in a 0.018 µm² footprint spreads at once into the Si and the BPR. So the
per-tile temperature that the feedback uses for R(T) and leakage is the right one, and the hot spot of the die is a
tile-scale effect of the power map, not a cell-scale one. The IR drop at operating temperature is the number to hold
against the budget.
""")

md(r"""
## 9. nTSV pitch and slit-size sweep
Every tile gets the same template, so this sweep isolates the template's effect. Each row reports the following:
* **electrical**: the nTSV count, the worst and mean static IR drop, the PDN loss on die, and the cell utilisation;
* **thermal**: the RC FEOL mean temperature in every package case, with that template's keff;
* **what-if (dashed)**: every nTSV continues as a via stack of the same (slit) cross-section through the BSM to the grid. These
  are thermal vias that the present PDN does not have. They raise the BSM kz in proportion to the nTSV area fraction.

The uniform sparse templates break the IR budget on the hot tiles. That is expected: this is a sensitivity study, not a
design.

One modelling fact explains most of the thermal result. The cells are current sources set by the power map, so the supply
power, Vdd × I, is the same for every template. A lower PDN loss does not remove heat. It moves heat from the backside
metal into the cells. A real cell draws less power at a lower voltage, so a larger drop would lower the heat a little,
but that is a second-order effect.
""")
code(r"""
t0 = time.time()
rows = cp.sweep(ctx, tab, CASES)
print(f"({time.time() - t0:.0f} s)")
base = {f"{v}_{b}": rows[0][f"T_{v}_{b}"] for v, b in CASES}
print(f"\n{'template':15s} {'nTSV':>8s} {'IR max':>7s} {'PDN mW':>7s} {'util':>5s} " + " ".join(f"{k[:14]:>15s}" for k in base))
for r in rows:
    print(f"{r['template']:15s} {r['ntsv']:8.0f} {r['worst_IR_mV']:7.2f} {r['pdn_on_die_mW']:7.2f} {r['max_util']:5.3f} " +
          " ".join(f"{(r[f'T_{k}'] - base[k]) * 1e3:+11.1f} mK" for k in base))
xs = np.arange(len(rows)); labs = [f"{r['template']}\n{r['ntsv'] / 1e3:.0f}k nTSV" for r in rows]
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for k in base:
    y = np.array([r[f"T_{k}"] for r in rows]); yv = np.array([r[f"Tvia_{k}"] for r in rows])
    axs[0].plot(xs, (y - y[0]) * 1e3, "-o", ms=6, color=CASE_COLOR[k], label=CASE_LABEL[k])
    axs[0].plot(xs, (yv - y[0]) * 1e3, "--", color=CASE_COLOR[k], lw=1.5)
axs[0].set_ylabel(f"FEOL mean minus {rows[0]['template']}, present PDN (mK)")
axs[0].set_title("temperature (solid: present PDN, dashed: + thermal vias)", fontsize=8); axs[0].legend(fontsize=6)
axs[1].bar(xs, [r["worst_IR_mV"] for r in rows], 0.6, color=SERIES[0]); axs[1].axhline(budget, color="#666666", ls="--", lw=1)
axs[1].text(xs[-1], budget, "budget", fontsize=7, color="#666666", va="bottom", ha="right")
axs[2].bar(xs, [r["pdn_on_die_mW"] for r in rows], 0.6, color=SERIES[1])
for ax, yl in ((axs[1], "worst static IR drop (mV)"), (axs[2], "PDN loss on die (mW)")):
    ax.set_ylabel(yl)
for ax in axs:
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sweep_templates.png"), dpi=120); plt.show()
SUMMARY["sweep_templates"] = rows
""")
md(r"""
**FEM check of the sweep.** The compact model has one node for the die. The FEM below repeats the densest and the sparsest
uniform template in the lidless package with R_ext = 20 K/W, which is the case with the strongest real downward path.
The FEM resolves the per-tile power, the lateral spreading and the lid-free air gap. The sign of the result is worth a
look. The dense template has the *hotter* FEOL peak, by a few tens of mK. Its lower PDN loss leaves more of the same
supply power in the cells, at the FEOL, instead of in the BSM below it.
""")
code(r"""
if RUN_FEM and RUN_FEM_SWEEP:
    fs = {}
    for nm in (ctx.names[i_dense], ctx.names[i_sparse]):
        a = ctx.index(nm); Au = be.uniform(ctx.ev, a)
        Eu = cp.electrical(ctx, Au)
        t0 = time.time()
        pk = cp.fem("lidless", "rext20", Au, tab, ctx.names); r = pk.solve(cp.sources(Eu)); del pk; gc.collect()
        fs[nm] = dict(T_max=r["T_feol_max"], T_mean=r["T_feol_mean"], P_W=r["P_W"], down=1 - r["up_fraction"])
        print(f"{nm:15s} FEM lidless/R_ext 20: FEOL max {r['T_feol_max']:.3f} C, mean {r['T_feol_mean']:.3f} C, power {r['P_W'] * 1e3:.2f} mW, "
              f"to board {100 * fs[nm]['down']:.1f} %  ({time.time() - t0:.0f} s)", flush=True)
    d = fs[ctx.names[i_sparse]]["T_max"] - fs[ctx.names[i_dense]]["T_max"]
    print(f"densest instead of sparsest template: FEOL max {-d * 1e3:+.0f} mK (FEM)")
    SUMMARY["sweep_fem_lidless_rext20"] = fs
else:
    print("RUN_FEM_SWEEP = False: skipped")
""")

md(r"""
### Extended sweep: 5 pitches × 3 slit lengths
This sweep goes outside the six real templates, from 3.15 µm to 50.4 µm pitch and over Mo slit lengths of 420, 630 and
840 nm at the paper's 40 nm width, to show where the nTSVs would start to matter. Rules of `templates.check_template`
that a template breaks (spacing, BM1 overlay margin) and the utilisation limit (0.88) are marked in the table. The
thermal side uses the RC model.
""")
code(r"""
if RUN_EXTENDED:
    t0 = time.time()
    ctx_x = cp.Ctx({"ntsv.pitches_um": [3.15, 6.3, 12.5, 25.0, 50.0], "ntsv.slit_widths_nm": [40.0],
                    "ntsv.slit_lengths_nm": [420.0, 630.0, 840.0]}, verbose=False)
    tab_x = cp.keff_table(ctx_x)
    rows_x = cp.sweep(ctx_x, tab_x, CASES, verbose=False)
    print(f"({time.time() - t0:.0f} s)")
    pit = sorted({r["pitch_um"] for r in rows_x}); rad = sorted({r["length_nm"] for r in rows_x})      # slit lengths (nm)
    grid = lambda key: np.array([[next(r[key] for r in rows_x if r["pitch_um"] == p and r["length_nm"] == q) for p in pit] for q in rad])
    ref_T = {f"{v}_{b}": grid(f"T_{v}_{b}")[0, -1] for v, b in CASES}       # sparsest, smallest
    print(f"{'template':15s} {'nTSV':>9s} {'IR max':>7s} {'PDN mW':>7s} {'util':>6s} {'BSM kz':>7s} {'dT lidless/20':>13s} {'dT +vias':>9s} {'dT R_ext 1':>10s}  flags")
    for r in rows_x:
        fl = ("util>0.88 " if r["max_util"] > cfg.constraints.max_utilization else "") + ("rules" if r["warnings"] else "")
        print(f"{r['template']:15s} {r['ntsv']:9.0f} {r['worst_IR_mV']:7.2f} {r['pdn_on_die_mW']:7.2f} {r['max_util']:6.3f} {r['kz_bsm']:7.3f} "
              f"{(r['T_lidless_rext20'] - ref_T['lidless_rext20']) * 1e3:+10.0f} mK {(r['Tvia_lidless_rext20'] - ref_T['lidless_rext20']) * 1e3:+6.0f} mK "
              f"{(r['T_lidless_rext1'] - ref_T['lidless_rext1']) * 1e3:+7.0f} mK  {fl}")
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
    panels = [(grid("worst_IR_mV"), "worst static IR drop (mV)", "inferno"),
              (grid("pdn_on_die_mW"), "PDN loss on die (mW)", "magma"),
              ((grid("T_lidless_rext20") - ref_T["lidless_rext20"]) * 1e3, "ΔT lidless, R_ext 20 (mK)", "viridis_r"),
              ((grid("Tvia_lidless_rext1") - ref_T["lidless_rext1"]) * 1e3, "ΔT + thermal vias, R_ext 1 (mK)", "viridis_r")]
    for ax, (Z, tt, cm) in zip(axs, panels):
        im = ax.imshow(Z, origin="lower", cmap=cm, aspect="auto"); ax.set_title(tt, fontsize=8); fig.colorbar(im, ax=ax); ax.grid(False)
        ax.set_xticks(range(len(pit))); ax.set_xticklabels([f"{p:g}" for p in pit]); ax.set_yticks(range(len(rad))); ax.set_yticklabels([f"{q:.0f}" for q in rad])
        ax.set_xlabel("nTSV pitch (µm)"); ax.set_ylabel("slit length (nm), width 40 nm")
        for (i, j), z in np.ndenumerate(Z):
            rgb = np.array(im.cmap(im.norm(z))[:3]); lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.text(j, i, f"{z:.0f}" if abs(z) >= 10 else f"{z:.1f}", ha="center", va="center", fontsize=7, color="white" if lum < 0.5 else "#191919")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "sweep_extended.png"), dpi=120); plt.show()
    SUMMARY["sweep_extended"] = rows_x
    del ctx_x; gc.collect()
else:
    print("RUN_EXTENDED = False: skipped")
""")
md(r"""
**Reading of the sweep.**
* **Electrical.** The pitch is the big lever. Halving it roughly halves the IR drop and cuts the BSM and rail losses. The
  slit length barely matters: 5.3 Ω (420 nm) or 2.6 Ω (840 nm) is small next to the rail and BSM resistance, and the
  nTSV loss is only about 0.06 mW. A longer slit costs cells through the KOZ (8 → 14 % at 12.6 µm).
* **Thermal, present PDN.** From 50.4 µm down to 3.15 µm pitch, the die-mean FEOL temperature changes by less than 30 mK,
  even in the package where 40 % of the heat goes to the board. The nTSVs are a tiny fraction of a layer that is already
  thin and conductive, and the BSM dielectric below them is the bottleneck. The PDN loss falls from 20 to 2 mW, but the
  total heat stays the same (see above), so this only moves heat between layers.
* **Thermal, with thermal vias through the BSM (what-if).** This raises the BSM kz by the nTSV area fraction and so lowers
  the downward resistance. It helps only when the board path is strong (R_ext = 1 K/W, dual-sided cooling), and even then
  by a fraction of a kelvin, because the micro-bumps, the interposer and the substrate remain in series. The 27–30 % cooling
  that imec reports for dense TSV arrays applies to stacks where the heat must cross the TSV layer to reach the sink, for
  example backside cooling or a stacked die. In this package the sink is on the memory side. With thermal vias, the slit
  length matters as much as the pitch, because the effect scales with the via area fraction.
""")

md(r"""
## 10. Capacitance and transients: why only the average power heats the die
Three checks.
1. **Thermal time constants.** A 1-D column through the package under the hottest tile is heated with a step of the tile's
   power density. Lateral spreading is ignored, which is exact while the diffusion length is shorter than the tile, up to
   about 10 µs. At 30 ns, the length of the load-step simulation, the FEOL has warmed by about 0.07 K, out of a 13 K steady
   rise. The package itself settles in tens of ms to seconds (heat-sink base C × R_ca ≈ 0.05 s, plus the sink fins,
   which are not modelled).
2. **Clock ripple.** A sinusoidal heat flux at 1 GHz with amplitude equal to the full power density of the hottest tile
   gives a swing of q / (e √ω) at the surface, where e = √(kρc) is the effusivity of Si. That is about 2 mK, an upper
   bound.
3. **The total on-die capacitance does not change the average power.** Here the capacitance is the Vdd–Vss capacitance
   that is already on the die: the cells' C_int, the BPR, BSM and grid coupling, and the nTSV MOS capacitance. No
   deliberate decoupling capacitor is added, and the optional package capacitance `c_pkg` stays off (0) as in the config.
   The load-step transient of the chip (bspdn_tiles `Domain.dynamic`) is run with this total capacitance at ×1, ×0.1 and ×0.01. The dynamic drop changes by about 8×. The supply power averaged over
   the last 100 ns changes by less than 0.02 %, because the cells are current sources and the capacitors only store and
   return charge. The energy they can hold back, C·VDD·ΔV, is a few nJ, which is less than 10⁻⁵ of the energy over one
   thermal time constant.
""")
code(r"""
Tt_ref = TH.get("lidded_h10", {}).get("T_tile")
i0, j0 = np.unravel_index(np.argmax(P), P.shape)
q_hot = P[i0, j0] / (der.tile_um * 1e-6) ** 2
t, dT, dTs, tau = cp.column_transient("lidded", "h10", q_flux=q_hot, t_end=10.0)
fig, ax = plt.subplots(figsize=(8, 3.6))
valid = (t > 0) & (t <= 1e-5)
ax.semilogx(t[valid], dT[valid] * 1e3, color=SERIES[0], label="1-D column under the hottest tile (valid to ~10 µs)")
ax.set_xlim(1e-10, 1.0)
ax.axvspan(1e-5, 1.0, color="#efefef", lw=0, zorder=0)
ax.text(3e-5, 0.2, "lateral spreading and the package\nset the rest of the rise (ms to s)", fontsize=7, color="#666666")
for tm, lab in ((1e-9, "1 GHz clock period"), (30e-9, "30 ns load-step run")):
    ax.axvline(tm, color="#666666", ls=":", lw=1); ax.text(tm * 1.15, 0.2, lab, fontsize=7, rotation=90, va="bottom", color="#666666")
if Tt_ref is not None:
    ax.axhline((Tt_ref[i0, j0] - cp.st.T_AMB) * 1e3, color=SERIES[1], ls="--", lw=1.5, label="steady rise of that tile, FEM")
ax.set_yscale("log"); ax.set_ylim(0.1, 3e4); ax.set_xlabel("time after a power step (s)"); ax.set_ylabel("FEOL temperature rise (mK)")
ax.legend(fontsize=7, loc="upper left"); fig.tight_layout(); fig.savefig(os.path.join(FIG, "thermal_step.png"), dpi=120); plt.show()
for tm in (1e-9, 30e-9, 1e-6, 1e-5):
    print(f"rise {tm * 1e9:8.0f} ns after the step: {np.interp(tm, t, dT) * 1e3:8.3f} mK")
print(f"package-level time constant (lumped, est.): sink base {2.42e6 * 72e-9:.2f} J/K x R_ca {cp.st.R_CA} K/W = "
      f"{2.42e6 * 72e-9 * cp.st.R_CA:.2f} s; Cu lid {3.45e6 * 32e-9:.2f} J/K")
print(f"1 GHz ripple bound at {q_hot / 1e6:.2f} W/mm²: {cp.ripple_amplitude(q_hot, 1e9) * 1e3:.2f} mK; "
      f"at the 183 MHz package resonance: {cp.ripple_amplitude(q_hot, 183e6) * 1e3:.2f} mK")
if RUN_CAP_CHECK:
    t0 = time.time()
    caps = cp.supply_power_vs_cap(ctx, A)
    print(f"\n({time.time() - t0:.0f} s)  {'C scale':>7s} {'C total':>9s} {'P avg 50-150 ns':>16s} {'worst dyn drop':>15s} {'C·VDD·ΔV':>9s}")
    for c in caps:
        print(f"{'':6s} x{c['cap_scale']:<5g} {c['c_tile_total_nF']:7.2f} nF {c['P_avg_W'] * 1e3:13.3f} mW {c['worst_dynamic_mV']:12.1f} mV {c['E_cap_bound_nJ']:7.2f} nJ")
    spread = (max(c["P_avg_W"] for c in caps) - min(c["P_avg_W"] for c in caps)) / caps[0]["P_avg_W"]
    print(f"spread of the average power: {spread * 100:.3f} %  ->  {spread * (TH['lidded_h10'].get('fem_T_max', TH['lidded_h10']['rc_T_mean']) - 25) * 1e3:.1f} mK")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for q, c in enumerate(caps):
        ax.plot(c["t"] * 1e9, c["p"] * 1e3, color=SERIES[q], lw=1.2, label=f"total on-die C x{c['cap_scale']:g}: mean {c['P_avg_W'] * 1e3:.2f} mW")
    ax.axvspan(50, 150, color="#efefef", lw=0, zorder=0)
    ax.set_xlabel("time (ns)"); ax.set_ylabel("supply power (mW)"); ax.legend(fontsize=7); ax.set_title("same average power, very different ripple", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cap_power.png"), dpi=120); plt.show()
    SUMMARY["cap_check"] = [{k: v for k, v in c.items() if k not in ("t", "p")} for c in caps]
""")

md(r"""
## 11. Summary
""")
code(r"""
json.dump(cp.jsonable(SUMMARY), open(os.path.join(OUT, "coupled_summary.json"), "w"), indent=1, default=float)
print("THE FLOW IN ONE TABLE")
print(f"step 1, electrical at 25 C: {E0['P_cells_W'] * 1e3:.1f} mW cells, PDN loss on die {E0['loss_on_die_mW']:.2f} mW, "
      f"worst static IR {m_dyn['worst_static_mV']:.2f} mV, worst dynamic {m_dyn['worst_dynamic_mV']:.1f} mV, max utilisation {m_dyn['max_util']:.3f}")
for k in ("lidded_h10", "lidless_h10"):
    if k not in ET:
        continue
    h0, h1 = ET[k]["history"][0], ET[k]["history"][-1]
    print(f"{CASE_LABEL[k]}:")
    print(f"   step 2 (25 C power): FEOL max {h0['T_feol_max_C']:.2f} C, mean {h0['T_feol_mean_C']:.2f} C")
    z0 = ZOOM0.get(f"{k}/hottest")
    if z0:
        print(f"   step 2 zoom, hottest tile: tile {z0['tile']['T_max_C']:.2f}, region {z0['region']['T_device_max_C']:.2f}, cell {z0['cell']['T_channel_max_C']:.2f} C")
    print(f"   step 3 ({N_LOOPS} loops): FEOL max {h1['T_feol_max_C']:.2f} C, power {h0['P_total_W'] * 1e3:.1f} -> {h1['P_total_W'] * 1e3:.1f} mW, "
          f"worst IR {h0['worst_IR_mV']:.2f} -> {h1['worst_IR_mV']:.2f} mV (budget {budget})")
    z = ZOOM.get(f"{k}/hottest")
    if z:
        print(f"   step 3 zoom, hottest tile: tile {z['tile']['T_max_C']:.2f}, region {z['region']['T_device_max_C']:.2f}, cell {z['cell']['T_channel_max_C']:.2f} C")
print(f"written out/coupled_summary.json; whole notebook {(time.time() - T_START) / 60:.1f} min")
""")
md(r"""
**What moves the temperature, in order.**
1. **Power:** the cell activity, Vdd, frequency and leakage. Temperature rise is proportional to power.
2. **The package:** TIM, lid or lidless, and board path. These set the K/W that multiplies the power.
3. **Electro-thermal feedback:** +0.06 K (lidded) and +0.6 K (lidless), with no runaway. It matters more for the
   **IR drop**, which grows by about 5 % (lidded) and 13 % (lidless) on top of the budget the slit design already misses.
4. **The nTSV pitch and slit size:** below 30 mK for the die mean, even with a strong board path. They are an electrical lever, not a thermal
   one, in this stack. They would become a thermal lever only with thermal vias through the BSM and a cold plate on the
   board side.
5. **The total on-die capacitance and SPICE transients:** no effect on temperature, because only the average power counts.

**Files.** The `out/` folder holds `coupled_summary.json` and `keff_templates.json` (the keff cache), and `out/gds` the
tile GDS files when `WRITE_GDS = True`. The `figs/` folder holds every figure, with the zoom maps as `zoom25_*.png`
(25 °C pass) and `zoom_*.png` (converged).
""")

C.append(nbf.v4.new_markdown_cell(references_cell()))
nb = nbf.v4.new_notebook(); nb["cells"] = C
nb["metadata"]["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
nbf.write(nb, os.path.join(HERE, "bspdn_coupled.ipynb"))
print("wrote bspdn_coupled.ipynb,", len(C), "cells")
