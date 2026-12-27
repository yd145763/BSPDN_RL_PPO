# 5x5-region tile: flat vs hierarchical IR drop (reference experiment)

Run: `python run_tile5x5.py [path/to/GAA_PDK.zip]` (needs ngspice on PATH; caches cell models in `models.pkl`). About 10 s in total.

**Tile.** 5 rows x 5 regions, 5 cells per region (125 cells, GT2N w31_svt, tt, 0.7 V, from `gt2n_pdk`). Every cell sits in a 0.63 um slot, so the
region is 3.19 um and the tile is 15.96 x 0.72 um. There are 6 BPR rails (Vdd/Vss alternating, inner rails shared by two rows) and an
nTSV on every rail at every region boundary (6 x 6 = 36 nTSVs, each counted once). The BSM runs along x under each rail, with y straps between
same-polarity rails at each tap column. The ideal supply connects only at 4 corner bumps per net (1 ohm each, an assumption). Wire, via, TSV and
cap values are `bspdn_hier.Wires()`.

**Models.** A is the flat netlist, written out element by element. B is hierarchical: each region is a full `region_subckt` (one node per cell),
and nTSVs, BSM and bumps live only at tile level. C is hierarchical and reduced: each region has 4 tap ports and 1 lumped node per rail.
D runs each region in its own SPICE deck, with its own nTSVs to ideal Vdd/Vss (25 runs).

**Activity.** In the uniform case, every region runs aligned (every gate toggles each cycle). In the hotspot case, a 2x2 block of regions
(rows 2-3, cols 2-3) runs aligned and the rest are random at 5 %. Metrics are taken over the last of 3 x 1 ns cycles, with dt = 1 ps.
Static drop = Vdd - mean(V), which equals the DC drop of the average current. Swing = max(V) - min(V) peak-to-peak.

## Results (errors are model minus flat, per cell, in mV)

| case | model | runtime | static err max / mean | swing err max / mean |
|---|---|---|---|---|
| uniform | A flat (ref: static max 4.74, mean 3.04; swing max 42.9, mean 23.7) | 1.0 s | - | - |
| uniform | B hier full | 1.0 s | 0.000 / 0.000 | 0.000 / 0.000 |
| uniform | C hier reduced | 0.5 s | 3.58 / 1.26 | 35.1 / 10.5 |
| uniform | D region alone | 0.6 s (25 runs) | 4.48 / 2.91 (under) | 28.1 / 15.3 (under) |
| hotspot | A flat (ref: static max 1.26, mean 0.40; swing max 31.3, mean 6.2) | 0.9 s | - | - |
| hotspot | B hier full | 1.0 s | 0.000 / 0.000 | 0.000 / 0.000 |
| hotspot | C hier reduced | 0.4 s | 1.37 / 0.20 | 36.8 / 4.1 |
| hotspot | D region alone | 0.7 s (25 runs) | 1.03 / 0.35 (under) | 9.4 / 3.7 (under) |

Per-region (worst cell of each region) errors and signed means are in `summary.json`. Per-cell metric arrays are in `metrics.npz`.

## Reading

* B = A to numerical precision. The partitioning is exact when each nTSV and BSM segment sits only at tile level, and when the shared
  rail halves (2R each) are tied at every cell node. This confirms the bookkeeping: there are no duplicated TSVs and no missing rail.
* D (region alone, with ideal supply at its own TSVs) misses almost all of the static drop, about 95-99 %. In this tile the drop is set by the BSM
  grid and bump path that the regions share, not by the region's own BPR. D also underestimates the swing, and in the hotspot case
  it misses the coupling from the hot block into the quiet neighbours. D duplicates TSVs (100 against 36).
* C (one node per region) gets the region-level static drop roughly right in the hotspot case (mean 0.2 mV) but cannot resolve the
  per-cell swing. It spreads the summed current of 5 cells over one lumped VBPR, which overestimates the swing of quiet cells and
  misplaces the peak. Its runtime gain is only about 2x at this size.
* Runtimes are dominated by ngspice start-up at this size, so they say nothing about scaling.
