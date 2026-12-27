# BSPDN electro-thermal flow: electrical at 25 °C → thermal (package and zoom) → feedback

*Write-up of `bspdn_coupled.ipynb`. Numbers are from the run in the notebook (default flags). Reference numbers [n] are
listed at the end. Chinese version: `WRITEUP_ZH.md`.*

## 0. What is modelled and why the flow has three steps

The chip is a 1.008 mm × 1.008 mm logic die in the GT2N gate-all-around (nanosheet) PDK, split into 10 × 10 tiles of
100.8 µm. Power is delivered from the back side (BSPDN): package → C4 → interposer → micro-bumps → backside metal (BSM,
BM1–BRDL) → nano-TSVs (nTSVs) through the thinned Si → buried power rails (BPR, Ru) → VBPR → the cells. Each tile uses one
of six nTSV templates (column pitch 12.6 / 25.2 / 50.4 µm × Mo slit 40 × 420 / 40 × 840 nm [26]). The die is stacked face-to-face with a
memory die by Cu hybrid bonding, and sits in either a lidded or a lidless package [4], [7], [10], [23].

The electrical and thermal problems are coupled both ways [2, Fig. 8.4]:

* power (cells and PDN I²R loss) is the heat source of the thermal problem;
* temperature raises every metal resistance, ρ(T) = ρ₀[1 + β(T − T₀)] with β = 0.0039 /K [2, Eq. 8.8], and raises the
  subthreshold leakage exponentially [3, Sec. 10.3.3], which changes both the IR drop and the power.

So the flow is:

| step | what | sections of the notebook |
|---|---|---|
| 1 | electrical at 25 °C: cell → region → tile → chip, IR drop and power map | 1–5 |
| 2 | thermal: package (RC and FEM, lidded and lidless), then zoom package → tile → region → cell | 6, 6b |
| 3 | feedback: R(T) and leakage(T) → re-run electrical → package, two loops; zoom and IR drop at operating temperature | 8, 8b |

Sections 7, 9 and 10 are analyses around the loop: what correlates with temperature, the nTSV pitch / slit-size sweep, and
why the total on-die capacitance and transients do not change the temperature.

---

## 1. Step 1 – electrical at 25 °C

### 1.1 Cell level

* **Cell and grid.** One cell type, nand2_x1 (SVT, TT), from the GT2N PDK (`GAA_PDK.zip`): cell height 0.144 µm (one
  row), CPP 0.042 µm, cell width 0.126 µm. The BPR runs under every row boundary and alternates Vdd / Vss [12], [13].
  The tile is snapped to 700 rows × 800 slots = 100.8 µm, and the pitches to whole slot counts (12.6 / 25.2 / 50.4 µm).
* **Cell electrical model.** The cell is a current sink at the end of its VBPR, with a current set by the power map:
  N_req = P_tile / P_cell(α), where P_cell is the PDK switching + leakage power at the nominal activity. The PDK leakage at
  25 °C gives 13.7 mW for the whole chip.
* **Cell parasitics.** The gate-to-BPR coupling in the cell's internal capacitance follows Liu et al. [14]; it matters
  only for the dynamic drop, not for the heat (Sec. 10).

### 1.2 Region and tile level

* **Template.** An nTSV sits on every BPR rail at every column. Vdd and Vss nTSVs are staggered by s. Each nTSV is a
  rectangular slit filled with ALD Mo, as in Zhao et al. [26]: 40 nm wide, 420 or 840 nm long along the BPR rail, 0.30 µm
  deep (the thinned-Si thickness), 88° taper (bottom 19 × 399 nm for the 420 nm slit), SiO₂ liner 5 nm (assumed; [26] gives
  no value) and no barrier. The Mo resistivity includes the size effect, ρ = 5.3e-8 Ω·m × (1 + 3.6 × 11.2 nm / w), fitted to
  [26, Fig. 9b]; the bottom contact resistivity is calibrated so that the 40 × 420 nm slit gives the measured 5.3 Ω
  [26, Fig. 10a]. R_tsv = 5.3 Ω (40 × 420) or 2.6 Ω (40 × 840). The keep-out zone (KOZ) is the slit's footprint plus a
  50 nm margin on each side (a rectangle, 0.53 × 0.15 µm or 0.95 × 0.15 µm) and removes the cell sites it touches
  [12], [13], [24]. The stagger s is set so the slit end clears the opposite-net BM1 strap (0.383 / 0.593 µm).
* **Layout and GDS.** Every template is drawn as a tile: rows, placed cells, nTSV columns with their KOZ, BPR, BM1 straps,
  the global grid (BM4 / BRDL) and the bumps. With `WRITE_GDS = True` each tile is written to `out/gds/TILE_<template>.gds`.
* **Cell area density.** Cells × cell area / tile area, after the KOZ:

  | template | nTSV per tile | cells per tile | KOZ loss | cell area density |
  |---|---|---|---|---|
  | P12.60_w40L420 | 5600 | 515 200 | 8.0 % | 92.0 % |
  | P12.60_w40L840 | 5600 | 481 600 | 14.0 % | 86.0 % |
  | P25.20_w40L420 | 2800 | 537 600 | 4.0 % | 96.0 % |
  | P25.20_w40L840 | 2800 | 520 800 | 7.0 % | 93.0 % |
  | P50.40_w40L420 | 1400 | 548 800 | 2.0 % | 98.0 % |
  | P50.40_w40L840 | 1400 | 540 400 | 3.5 % | 96.5 % |

* **Region network.** Between two nTSV columns, each BPR segment is a resistive ladder with the cells as taps; the BM1
  straps and the vias to the global grid are explicit. The full tile netlist (flat and hierarchical SPICE) is reduced to a
  port model that is exact at DC and was checked against ngspice (`bspdn_tiles`, sections 5 and 8) [18], [19], [22].
* **Parasitic capacitance.** BPR–BPR, BSM–BSM and grid coupling (conformal mapping, [15]), the nTSV MOS capacitance [16]
  and nTSV–nTSV coupling through the Si [17] are stamped into the tile model and summed into C_tile. They set the dynamic
  drop (load step and clock ripple) [18], [20].

### 1.3 Chip level

* **Domain.** The 100 tile models are joined through the global grid, the micro-bumps (50.4 µm pitch) and the package
  (R and L of the planes), and solved statically and dynamically (load step) [5], [21].
* **Design.** Each tile's template is chosen by greedy repair against a static budget (25 mV) and a dynamic budget
  (60 mV); the dense templates go to the hot tiles.
* **Cell utilisation.** Cells needed / cells that fit, per tile, against the 0.88 limit: max **0.876**, mean 0.255.
* **IR drop at 25 °C.** Worst static **43.78 mV** (budget 25), worst dynamic **92.1 mV** (budget 60). **The design is
  infeasible.** The hottest tiles need the 12.6 µm pitch to meet the budget, but with the slit KOZ a P12.60 tile holds 8 %
  (40 × 420) or 14 % (40 × 840) fewer cells, and the hottest tile would need 0.886 of what fits, just over the 0.88 limit.
  The greedy repair therefore falls back to 25.2 µm there, and the drop doubles. For comparison, the same chip with the
  round-nTSV design mapped to slits (P12.60_w40L420 on the hot tiles) gives 22.82 mV static and 59.2 mV dynamic at a
  utilisation of 0.886; with no KOZ (`koz = "none"`) it gives 22.76 / 58.6 mV at 0.815 and is feasible. Either dropping the
  KOZ for slits (the slit is narrower than a cell row is tall) or raising the utilisation limit to 0.89 recovers a
  feasible design. All numbers below are for the infeasible greedy design, as the notebook runs it.

### 1.4 The power map (heat per thermal layer)

`coupled.electrical` re-solves every tile's full backside network at the port voltages of the domain solution, and puts
each I²R loss into the layer where it is dissipated:

| source | thermal layer | power |
|---|---|---|
| cells (switching + leakage) | logic FEOL | 528.0 mW (leakage 13.7 mW) |
| BPR rails + VBPR | logic FEOL / BPR | 0.81 mW |
| nTSVs | thinned Si + nTSV | 0.06 mW |
| BM1 straps / BSM-to-grid vias / global grid | BSM | 4.66 / 3.39 / 1.54 mW |
| micro-bumps | micro-bump layer | 0.20 mW |
| package planes | substrate | 0.59 mW |
| **total** | | **539.2 mW** |

Supply power minus all sinks closes to < 1e-10 W. The PDN loss on die is 10.46 mW, 2.0 % of the cell power (9.74 mW with the round nTSVs; the nTSV loss itself falls from 0.18 to 0.06 mW, the rest rises because the hot tiles now use a 25.2 µm pitch), which is in
line with the PDN-power comparison of BSPDN against FSPDN in [5, Fig. 10].

---

## 2. Step 2 – thermal

### 2.1 Effective conductivities

Metal conductivities come from the ITF sheet resistances (with their size effect) by Wiedemann–Franz, k = L₀T/ρ, as in
the size-dependent values of [4, Fig. 9]. Each layer of the die is homogenised from a voxel unit cell of its real geometry
(the multiscale idea of [6, Fig. 3] and the BSPDN unit cell of [5, Fig. 14]). Two layers depend on the nTSV template:

* **thinned Si + nTSV (0.30 µm):** kz = 54.8–55.0 W/mK. The slits are 0.17–1.4 % of the area, and Mo at this width
  (k ≈ 58 W/mK by Wiedemann–Franz) conducts about as well as the thinned Si, so the slits hardly change the layer;
* **BSM (1.7 µm, BM1–BRDL):** kz = 0.58–0.59 W/mK. It is mostly low-k dielectric, so it is the weakest layer on the
  downward path (≈ 2.8 K/W over the die).

### 2.2 Package: compact RC and FEM

Two package variants [4, Fig. 7], [7], [10, Ch. 4, Ch. 8], [11, Tab. 5.1], [23]:

* **lidded:** die → TIM1 → Cu lid → TIM2 → Al heat-sink base, with the lid feet glued to the substrate;
* **lidless:** die → TIM (k = 1) → sink base directly.

The board side is either h = 10 W/m²K or R_ext = 20 K/W; R_ext = 1 K/W (a cold plate under the board, dual-sided cooling
[7]) is a what-if. The sink top sees R_ca = 0.3 K/W.

* **RC model:** one node per layer stack (sink path, board path, and the lid-foot / air-gap path as a third branch).
* **FEM:** scikit-fem, trilinear hexahedra on a tensor mesh, 3 elements per tile, about 109 k nodes (lidded), with the
  thinned-Si and BSM k of each tile's own template. It is solved by AMG-preconditioned CG (about 30–50 s, 3 GB); the energy
  balance closes to 1e-11 W.

Results at the 25 °C power map:

| case | FEOL max (FEM) | FEOL mean (FEM) | FEOL mean (RC) | to board |
|---|---|---|---|---|
| lidded, h 10 | **38.17 °C** | 34.10 °C | 32.57 °C | 0.1 % |
| lidded, R_ext 20 | 37.65 °C | 33.57 °C | 32.13 °C | 12.8 % |
| lidless, h 10 | **56.36 °C** | 52.27 °C | 53.15 °C | 0.8 % |
| lidless, R_ext 20 | 46.33 °C | 42.15 °C | 42.48 °C | 39.7 % |

The TIM dominates (6.0 K lidded, 24.5 K lidless on the hottest tile). The hottest tile is (6, 2), which is also the
worst-IR tile, because it has the most power.

### 2.3 Top-down zoom: package → tile → region → cell

The package FEM gives tile temperatures, not what happens inside a tile. The zoom is global-local sub-modelling with
specific boundary constraints (SBC) [1, Sec. 8.6.2.1]: a finer local model is cut out of its parent, and the parent's
temperature is interpolated onto all six cut faces as a Dirichlet condition. The multiscale strategy is the same as in
[6, Fig. 3] and [8], [9] (device-level self-heating under BSPDN).

| level | box | explicit | heat |
|---|---|---|---|
| tile | 100.8 µm tile + 50 µm halo | homogenised layers with the tile's own template k | cell power at region resolution for the worst-IR tile (`bspdn_tiles` heat maps), uniform elsewhere |
| region | two nTSV columns × 16 rows + halo | Ru BPR rails, Mo slit nTSVs with SiO₂ liner, BM1 straps, BSM levels of the tile's pitch | rail loss along the rails, nTSV and strap I²R |
| cell | 3 × 3 nand2_x1 around the hot spot | full FEOL voxels (6 nm): BPR, VBPR, gates, contacts, nanosheets | cell power in the nanosheets |

Checks at every level (as recommended in [1]):

* energy balance: heat leaving through the cut faces = power inside, to < 1e-6 relative (≈ 1e-11 in the run);
* cut distance (`ZOOM_CHECKS = True`; numbers from the standalone `bspdn_thermal` study of the same tile): tile halo 0 / 25 / 50 µm → peak 38.144 / 38.102 / 38.102 °C (converged by 25 µm),
  region halo ×1.5 → 3 mK, cell box 3×3 → 5×3 → 6.3 → 7.5 mK self-heating;
* agreement with the standalone `bspdn_thermal/run_submodels.py`: identical to 1 mK (checked with the round nTSVs; the
  stored `bspdn_thermal` outputs are still from that run).

Zoom of the hottest tile (6, 2) at the 25 °C power map:

| case | package tile mean | tile max | region device max | cell channel max | cell self-heating |
|---|---|---|---|---|---|
| lidded, h 10 | 37.58 °C | 38.10 °C | 38.18 °C | 38.18 °C | 7.9 mK |
| lidless, h 10 | 55.76 °C | 56.29 °C | 56.37 °C | 56.37 °C | 6.4 mK |

---

## 3. Step 3 – feedback

### 3.1 Models

* **Resistance:** every metal loss and every drop of a tile is scaled by R(T)/R₀ = 1 + β(T − 25 °C), with β = 0.0039 /K
  [2, Eq. 8.8–8.9], each loss at the temperature of its own layer (FEOL for BPR / VBPR, thinned Si for the nTSVs, BSM for
  the straps, vias and grid, micro-bump layer for the bumps). The same β is used for Ru and Mo (est.).
* **Leakage:** I_sub = k·W·e^(−Vth/(n·V_θ))·(1 − e^(−Vdd/V_θ)) with V_θ = kT/q [3, Sec. 10.3.3], calibrated to the PDK
  leakage at 25 °C; Vth = 0.25 V and n = 1.5 (est.) give ×2.96 at 85 °C. The extra leakage raises the tile current, so the
  domain IR drop is **re-solved** at the hot power map (not just scaled).
* **Loop:** iteration 0 = step 1 + step 2. Each loop: leakage(T) → electrical re-solve → R(T) scaling → heat per layer →
  package FEM (warm-started). Two loops, as in the electro-thermal flow of [2, Fig. 8.4] and the leakage–temperature
  iteration of [3]. Thermal runaway is checked with the loop gain R_th·dP/dT (< 1 means stable) [3].

### 3.2 Results

| case | power | leakage | PDN on die | FEOL max | worst IR drop | loop gain |
|---|---|---|---|---|---|---|
| lidded, h 10 | 539.2 → 542.6 mW | 13.7 → 16.6 mW | 10.46 → 10.97 mW | 38.17 → **38.23 °C** | 43.78 → **46.05 mV** | 0.006 |
| lidless, h 10 | 539.2 → 550.7 mW | 13.7 → 23.9 mW | 10.46 → 12.04 mW | 56.36 → **56.96 °C** | 43.78 → **49.45 mV** | 0.021 |

The second loop changes the FEOL peak by < 1 mK (lidded) and 20 mK (lidless), so two loops are enough. There is no
runaway.

### 3.3 Zoom at the converged temperatures

| case / spot | tile | template | package tile mean | tile max | region max | cell max | self-heating |
|---|---|---|---|---|---|---|---|
| lidded / hottest | (6, 2) | P25.20_w40L840 | 37.65 °C | 38.17 °C | 38.24 °C | 38.24 °C | 7.9 mK |
| lidded / typical | (4, 4) | P50.40_w40L420 | 33.94 °C | 34.24 °C | 34.09 °C | 34.09 °C | 0.2 mK |
| lidded / edge | (6, 0) | P25.20_w40L420 | 34.23 °C | 34.95 °C | – | – | – |
| lidless / hottest | (6, 2) | P25.20_w40L840 | 56.36 °C | 56.89 °C | 56.97 °C | 56.97 °C | 6.3 mK |

The feedback raises the hottest cell by +68 mK (lidded) and +603 mK (lidless).

### 3.4 IR drop at operating temperature

| case | worst IR at 25 °C | worst IR at operating T | mean IR at T | tiles over the 25 mV budget |
|---|---|---|---|---|
| lidded, h 10 | 43.78 mV | 46.05 mV | 14.29 mV | **2** |
| lidless, h 10 | 43.78 mV | 49.45 mV | 15.53 mV | **2** |

This design is already over the budget at 25 °C (section 1.3), and the operating temperature adds 5 % (lidded) and 13 %
(lidless). With the round nTSVs, which met the budget at 25 °C, it was 23.00 → 24.19 mV (lidded) and 23.00 → 25.99 mV
(lidless), so the lidless package broke the budget through the feedback alone. The fix is to check the budget at the operating temperature inside the template search (multiply the
drop by 1 + β(T_tile − 25 °C) in `evaluate.py`), or to lower the 25 °C budget by that factor (about 5 % lidded, 13 %
lidless).

---

## 4. What the results say

1. **The hot spot is a tile-scale effect of the power map.** Inside the hottest tile, region-resolution power adds about
   0.5 K over the tile mean. The explicit rails, nTSVs and straps add about 80 mK at region level in the hottest tile,
   because it now uses the 25.2 µm pitch and its longer rail segments dissipate more (with the round nTSVs at 12.6 µm it
   was a few mK), and a cell heats itself by 6–8 mK (33 nW in 0.018 µm²). So the per-tile temperature used for R(T) and leakage is the right one. This
   agrees with the small device-level self-heating under BSPDN at low power density reported in [8], [9].
2. **The package sets the K/W.** Lidded vs lidless is 18 K at the peak; the TIM is the largest single resistance, as in
   [4], [7], [10].
3. **The feedback matters more for the IR drop than for the temperature.** +0.06 K / +0.6 K, but +5 % / +13 % IR drop
   (with the round nTSVs that was enough to break the budget in the lidless package).
4. **nTSV pitch and slit size are an electrical lever, not a thermal one, in this stack** (section 9): < 10 mK on the die
   mean and 40 mK on the peak, because the nTSVs are a tiny fraction of an already thin, conductive layer and the BSM dielectric below is the
   bottleneck. They would matter thermally only with thermal vias through the BSM and a strong board-side path [6], [7].
5. **The total on-die capacitance and transients do not change the temperature** (section 10): thermal time constants
   are µs to s against ns switching, so only the average power counts. The capacitance here is the Vdd–Vss capacitance
   already on the die (cell C_int, BPR / BSM / grid coupling, nTSV MOS); no deliberate decoupling capacitor is added, and
   the optional package capacitance `c_pkg` is off. Scaling it ×1 / ×0.1 / ×0.01 changes the dynamic drop by about 8× but
   the average power by < 0.02 %.

## 5. Assumptions to keep in mind

* Package dimensions, TIM thicknesses, substrate k, lid adhesive k and the memory-die BEOL are estimates (marked "est." in
  `bspdn_thermal`).
* Leakage Vth and n are estimates; leakage(T) uses one temperature per tile.
* R(T) uses one temperature per tile and layer; the die spans 4–5 K, so the error is ~0.1 % of the drop.
* The cell power at region resolution for the zoom comes from the 25 °C heat maps of `bspdn_tiles`, scaled to the tile
  power of each pass.
* One cell type everywhere; the memory die has no power yet.
* nTSV: the 5 nm SiO₂ liner is assumed ([26] does not give it); the Mo size effect and the contact resistivity are fitted
  to [26]; the slit KOZ margin (50 nm) is a design choice and decides whether the design is feasible (section 1.3).

## References

[1] J. Lau and K.-N. Chiang, *Cu-Interconnects, Glass, and AI-Assisted Simulation for Chiplets and Heterogeneous
Integration*, Springer, 2026, Ch. 8, Sec. 8.6.2 "Local-Global Simulation Technology", Sec. 8.6.2.1 "Specific Boundary
Constraints (SBC)" (sub-modelling).
[2] A. Todri-Sanial and C. S. Tan (eds.), *Physical Design for 3D Integrated Circuits*, CRC Press, 2016, Ch. 8
(A. Todri-Sanial, "Design Methodology for 3D Power Delivery Networks"), Eq. 8.8–8.9 (ρ(T)), Fig. 8.4 (electro-thermal
iterative process).
[3] S. K. Lim, *Design for High Performance, Low Power, and Reliable 3D Integrated Circuits*, Springer, 2013, Ch. 10,
Sec. 10.3.3 "Leakage Power Modeling" (leakage(T), leakage–temperature iteration, thermal-runaway criterion).
[4] H. Oprins et al. (imec), "Package level thermal analysis of backside power delivery network (BS-PDN) configurations,"
ITherm 2022, Fig. 7 (package-level FE unit cell), Fig. 9 (size-dependent k of Cu, Ru and W).
[5] R. Chen et al. (imec), "Power, Performance, Area and Thermal Analysis of 2D and 3D ICs at A14 Node Designed with
Back-side Power Delivery Network," IEDM 2022, Figs. 6–8 (IR drop), Fig. 10 (PDN power), Figs. 14–15 (FE unit cell and
boundary conditions).
[6] F. Xie and T. Wei, "Exploring Efficient Thermal Management Solutions for Backside Power Delivery Network (BSPDN)
Systems Using Multiscale Modeling," IEEE Trans. CPMT, vol. 15, no. 6, 2025, Fig. 3 (multiscale modelling strategy).
[7] F. Xie, S. Lyu and T. Wei, "Thermal Analysis of Dual-sided Cooling for Backside Power Delivery Networks (BSPDN) on 2.5D
Glass/Silicon Interposer Package," ITherm 2024.
[8] S. Chen et al., "Thermal Impacts of Backside Power Delivery Networks on GAAFET Technology," IEEE Trans. Electron
Devices, vol. 72, no. 7, 2025, Fig. 6 (analytical thermal model calibrated against SPICE).
[9] P. Zhao et al., "Self-Heating Effect of Device-Circuit with Back-side Power Delivery Network beyond 3nm Node," IRPS 2024.
[10] J. Lau and X. Fan, *Hybrid Bonding, Advanced Substrates, Failure Mechanisms, and Thermal Management for Chiplets and
Heterogeneous Integration*, Springer, 2025, Ch. 4 (package geometry, TIM), Ch. 8 "Thermal Management in Microelectronics
Systems".
[11] M. Swaminathan and K. J. Han, *Design and Modeling for 3D ICs and Interposers*, World Scientific, 2013, Ch. 5 "Power
Distribution, Return Path Discontinuities and Thermal Management", Tab. 5.1.
[12] J.-S. Yoon et al., "Performance, Power, and Area of Standard Cells in Sub 3 nm Node Using Buried Power Rail," IEEE
Trans. Electron Devices, vol. 69, no. 3, 2022.
[13] H. Kükner et al. (imec), "High-Density Standard Cell Libraries with Backside Power Options in A14 Nanosheet Node."
[14] H. Liu et al., "Modeling the Parasitic Capacitance of Nanosheet FETs With Backside Power Delivery Network," IEEE Trans.
Electron Devices, vol. 72, no. 9, 2025.
[15] C. Hwang, J. Kim, J. Fan, J. Kim and J. L. Drewniak, "Modeling of On-Chip Power Distribution Network," book
chapter 5.
[16] T. Bandyopadhyay et al., "Rigorous Electrical Modeling of Through Silicon Vias (TSVs) With MOS Capacitance Effects,"
IEEE Trans. CPMT, vol. 1, no. 6, 2011.
[17] S. M. Satheesh and E. Salman, "Effect of TSV fabrication technology on power distribution in 3D ICs," GLSVLSI 2013.
[18] M. Popovich, A. V. Mezhiba and E. G. Friedman, *Power Distribution Networks with On-Chip Decoupling Capacitors*,
Springer, 2008.
[19] R. Chaudhry, R. Panda, T. Edwards and D. Blaauw, "Design and analysis of power distribution networks with accurate
RLC models."
[20] M. Jung, S. Panth and S. K. Lim, "A study of TSV variation impact on power supply noise."
[21] T. Lu et al., "TSV-Based 3-D ICs: Design Methods and Tools," IEEE Trans. CAD, vol. 36, no. 10, 2017.
[22] R. Bairamkulov and E. G. Friedman, *Graphs in VLSI*, Springer, 2023.
[23] J. H. Lau, *Semiconductor Advanced Packaging*, Springer, 2021.
[24] "Beyond Backside Power: Backside Signal Routing as Technology Booster for Standard-Cell Scaling," IEEE J. Exploratory
Solid-State Computational Devices and Circuits, 2025.
[25] GT2N gate-all-around PDK (`GAA_PDK.zip`): cell library and ITF (layer thicknesses, sheet resistances).
[26] P. Zhao, L. Witters, A. Jourdain, M. Stucchi et al. (imec, ASM), "Backside Power Delivery With Relaxed Overlay for
Backside Patterning Using Extreme Wafer Thinning and Molybdenum-Filled Slit Nano Through Silicon Vias," IEEE Trans.
Electron Devices, 71(12), 7963–7969, 2024 (slit 40 × 420 nm, Sec. II, Fig. 8; Mo ρ Fig. 9b; nTSV 5.3 Ω Fig. 10a).
