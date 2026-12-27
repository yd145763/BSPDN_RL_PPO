"""
bspdn_hier.py -- hierarchical BSPDN power-grid model:  cell  ->  cell region  ->  tile  ->  (chip)

  cell    : gt2n_pdk.CellModel  (C_int + R_esr + I(t) + leakage, width from LEF)
  region  : the cells in ONE row between two consecutive nTSV taps (gt2_6t_tapbspdn cells).  Contains the two buried power rails
            (BPR, Vdd + Vss) cut into segments at every cell position, one VBPR via per cell and rail, every cell model at its real
            x position, and the wire capacitances of the BPR pair (rail-to-rail) and of the BPR to the device layer above it.
            Ports: the two tap landings of each rail  (a_L, a_R, b_L, b_R).  The nTSVs and the backside metal (BSM) are NOT in the
            region: they are shared by neighbouring regions and rows, so they belong to the tile (no double counting).
            Written as an ngspice .subckt, either FULL (one node per cell) or BANDED (cells lumped into K distance bands).
  tile    : n_rows x n_cols regions + the nTSV at every tap + the BSM line under every rail + the feed from the pad.
            Adjacent rows share a rail (Vdd, Vss, Vdd, ...); a region of a row with a shared rail carries that rail with twice
            the resistance (half the rail per row), and the two rows meet at every tap.  `build_tile_flat` builds the same tile
            without the region split (one rail, cells of both rows on it) to check that approximation.
  chip    : tiles + backside grid + bumps + package (next step; see the write-up).

Simulation: ngspice, through the command line if `ngspice` is on the PATH, else through PySpice's shared library.
"""
from __future__ import annotations
import os, shutil, subprocess, tempfile, time
from dataclasses import dataclass, field, replace
import numpy as np

UM = 1e-6


# ============================================================================================================
# parameters of the interconnect (GT2N values; see PARAM_SOURCES for where each comes from)
# ============================================================================================================
import parasitics as px


@dataclass(frozen=True)
class Wires:
    vdd: float = 0.7
    r_bpr_per_um: float = 0.7778 / 0.032      # ITF BPR RPSQ 0.7778 ohm/sq, tech-LEF width 32 nm  -> 24.3 ohm/um
    r_vbpr: float = 32.0                      # ITF VBPR RPV, one via per cell and rail
    r_ntsv: float = 5.3                       # one Mo slit nTSV BM1 -> BPR, 40 x 420 nm (Zhao et al. TED 2024 Fig. 10a, measured)
    r_bsm_per_um: float = 2.0                 # backside metal line under each rail (v6 notebook value)
    # Vdd-Vss BPR coupling per um of row: Hwang et al. ch. 5 conformal mapping, ITF BPR w 32 nm, t 90 nm, row pitch 144 nm
    # (s = 112 nm = ITF BPR SMIN), BPR_diel ER 3.9  -> 0.050 fF/um
    c_bpr_pair_per_um: float = px.coplanar_pair_c_per_um(0.032, 0.144 - 0.032, 0.090, 3.9)
    # BPR to the device layer above: now inside the cell as the gate-to-BPR coupling of Liu et al. 2025 (gt2n_pdk, bpc='BPR'),
    # so 0 here to avoid counting it twice.  Set it > 0 only with GT2N(..., bpc=None).
    c_bpr_dev_per_um: float = 0.0
    # BSM line under each rail (BM1, ITF t 112 nm, BM1_diel ER 3.9), minimum width 56 nm at the 144 nm rail pitch: Hwang et al.
    c_bsm_pair_per_um: float = px.coplanar_pair_c_per_um(0.056, 0.144 - 0.056, 0.112, 3.9)
    # nTSV geometry for the nTSV MOS capacitance (Bandyopadhyay et al.) and the nTSV-to-nTSV coupling (Satheesh & Salman);
    # same assumptions as bspdn_tiles/config.toml [ntsv] / [parasitics]
    # slit nTSV (Zhao et al., TED 2024): 40 x 420 nm Mo at the BPR end, 88 deg taper over 0.30 um -> mean 29.5 x 409.5 nm
    ntsv_width_um: float = 0.0295             # mean Mo width across the rail (bspdn_tiles.ntsv.Slit.w_mean)
    ntsv_length_um: float = 0.4095            # mean Mo length along the rail (Slit.l_mean)
    ntsv_liner_nm: float = 5.0
    ntsv_depth_um: float = 0.30
    ntsv_env: str = "si"                      # "si": through thinned p-Si (MOS + substrate); "oxide": via in oxide (GT2N ITF);
                                              # "none": only the lumped c_ntsv_pair (the old model)
    si_na_cm3: float = 1e16
    fill_phi_m: float = 4.6                   # Mo fill work function
    c_ntsv_pair: float = 0.0                  # old lumped estimate (0.01 fF), replaced by the nTSV pair network; kept at 0
    tap_width_um: float = 0.042               # gt2_6t_tapbspdn, LEF

    def ntsv_pair(self, pitch_um, share_a=1.0, share_b=1.0):
        return px.ntsv_pair(self.ntsv_width_um, self.ntsv_length_um, self.ntsv_liner_nm, self.ntsv_depth_um, pitch_um, self.vdd,
                            self.ntsv_env, self.si_na_cm3, self.fill_phi_m, share_a, share_b, shape="slit")


PARAM_SOURCES = {
    "r_bpr_per_um": "PDK (ITF RPSQ / tech-LEF width)",
    "r_vbpr": "PDK (ITF VBPR RPV)",
    "r_ntsv": "Zhao et al., IEEE TED 2024, Fig. 10a: Mo-filled slit nTSV (40 x 420 nm) Kelvin resistance 5.3 ohm",
    "r_bsm_per_um": "v6 notebook assumption",
    "c_bpr_pair_per_um": "Hwang et al., Modeling of On-Chip PDN (ch. 5), eqs. 5.8, 5.9, 5.11; ITF BPR geometry",
    "c_bpr_dev_per_um": "moved into the cell: Liu et al., TED 2025 (gate-to-BPR, 14.1 % of Cgs_para)",
    "c_bsm_pair_per_um": "Hwang et al. eqs. 5.8, 5.9, 5.11; ITF BM1 (min width assumed)",
    "ntsv pair": "Bandyopadhyay et al., TCPMT 2011 (MOS C) + Satheesh & Salman, GLSVLSI 2013 eqs. 6-8 (C_si, R_si)",
    "tap_width_um": "PDK (LEF)",
}


# ============================================================================================================
# a placed region
# ============================================================================================================
@dataclass
class Placed:
    name: str
    x_um: float          # centre of the cell, measured from the centre of the left tap
    model: object        # gt2n_pdk.CellModel


@dataclass
class Region:
    cells: list                           # list[Placed]
    length_um: float                      # tap centre to tap centre
    w: Wires = field(default_factory=Wires)

    @property
    def n_cells(self):
        return len(self.cells)

    def summary(self):
        c = sum(p.model.c_int_F for p in self.cells)
        return dict(cells=self.n_cells, length_um=self.length_um, c_cells_fF=c * 1e15,
                    c_bpr_pair_fF=self.w.c_bpr_pair_per_um * self.length_um * 1e15,
                    c_bpr_dev_fF=2 * self.w.c_bpr_dev_per_um * self.length_um * 1e15)


DEFAULT_MIX = {          # cell mix of a "typical" logic block (assumption; replace with the mix of your netlist)
    "inv_x1": 0.14, "inv_x2": 0.06, "inv_x4": 0.03, "buf_x1": 0.05, "buf_x2": 0.03,
    "nand2_x1": 0.14, "nor2_x1": 0.08, "aoi21_x1": 0.07, "oai21_x1": 0.07, "aoi22_x1": 0.04, "oai22_x1": 0.03,
    "nand3_x1": 0.04, "xor2_x1": 0.03, "mux2_x1": 0.03, "and2_x1": 0.03, "or2_x1": 0.02,
    "dffasync_x1": 0.08,
}


def make_region(models: dict, n_cells=None, length_um=None, mix=None, w=Wires(), seed=0, fill="filler"):
    """Random row of cells drawn from `mix` between two tap cells.  Give n_cells (length follows) or length_um (filled exactly:
    cells are added while they fit and the remainder is filled with filler cells)."""
    mix = mix or DEFAULT_MIX
    rng = np.random.default_rng(seed)
    names, p = list(mix), np.array(list(mix.values()), float)
    p /= p.sum()
    seq, used = [], 0.0
    room = None if length_um is None else length_um - w.tap_width_um
    while True:
        nm = names[rng.choice(len(names), p=p)]
        wd = models[nm].width_um
        if room is None:
            if len(seq) >= n_cells:
                break
        elif used + wd > room + 1e-9:
            break
        seq.append(nm); used += wd
    if room is not None:                     # fill to the exact length with fillers spread along the row
        fw = models[fill].width_um
        nfill = int(round((room - used) / fw))
        for _ in range(nfill):
            seq.insert(int(rng.integers(0, len(seq) + 1)), fill)
        used += nfill * fw
    x = w.tap_width_um / 2
    cells = []
    for nm in seq:
        wd = models[nm].width_um
        cells.append(Placed(nm, x + wd / 2, models[nm])); x += wd
    return Region(cells, x + w.tap_width_um / 2, w)


# ============================================================================================================
# switching activity -> piecewise-linear current of every cell
# ============================================================================================================
def _tri(t0, w, q):
    """Triangle of charge q starting at t0 with base w: breakpoints (t, i)."""
    pk = 2 * q / w
    return [(t0, 0.0), (t0 + w / 2, pk), (t0 + w, 0.0)]


def activity(region: Region, T=1e-9, n_cycles=3, alpha=0.1, alpha_ff=0.2, load_F=2.0e-15, slew_ps=15.76,
             mode="random", seed=1, t_window=(0.02, 0.6), t_first=50e-12):
    """Event list per cell -> list of PWL arrays (t, i) of the switching current (leakage NOT included: it is a separate DC source).
    mode 'random' : each combinational output toggles with probability alpha per cycle at a random time in t_window * T
                    (logic depth spreads the events); flops toggle Q with probability alpha_ff right after the clock edge.
    mode 'aligned': every combinational cell toggles in every cycle, right after the clock edge (worst case, like the v6 notebook)."""
    rng = np.random.default_rng(seed)
    vdd = region.w.vdd
    out = []
    for pc in region.cells:
        ev = pc.model.events(vdd, slew_ps=slew_ps, load_F=load_F)
        pts = []
        if not ev:
            out.append(None); continue
        state = int(rng.integers(0, 2))
        clocked = "clk" in ev
        for k in range(n_cycles):
            t_edge = t_first + k * T
            if clocked:
                q, td, tw = ev["clk"]
                pts += _tri(t_edge, tw, 0.5 * q) + _tri(t_edge + T / 2, tw, 0.5 * q)     # clock rise and fall
                if rng.random() < alpha_ff:
                    state ^= 1
                    q, td, tw = ev["out_rise" if state else "out_fall"]
                    pts += _tri(t_edge + td - tw / 2, tw, q) if q > 0 else []
            else:
                go = True if mode == "aligned" else (rng.random() < alpha)
                if go:
                    state ^= 1
                    q, td, tw = ev["out_rise" if state else "out_fall"]
                    t_in = t_edge + (t_window[0] * T if mode == "aligned" else rng.uniform(*t_window) * T)
                    if q > 0:
                        pts += _tri(t_in + td - tw / 2, tw, q)
        out.append(_merge_pwl([pts]) if pts else None)
    return out


def _merge_pwl(lists):
    """Sum of several sets of triangles (each a list of (t, i) with zero at the ends) -> one PWL on the union of breakpoints."""
    tris = []
    for pts in lists:
        if pts is None:
            continue
        if isinstance(pts, tuple):           # already merged (t, i)
            tris.append(pts); continue
        for j in range(0, len(pts), 3):
            tt = np.array([pts[j][0], pts[j + 1][0], pts[j + 2][0]])
            ii = np.array([pts[j][1], pts[j + 1][1], pts[j + 2][1]])
            tris.append((tt, ii))
    if not tris:
        return None
    tb = np.unique(np.concatenate([t for t, _ in tris]))
    tot = np.zeros_like(tb)
    for t, i in tris:
        tot += np.interp(tb, t, i, left=0.0, right=0.0)
    tb = np.concatenate([[0.0], tb]) if tb[0] > 0 else tb
    tot = np.concatenate([[0.0], tot]) if len(tot) < len(tb) else tot
    tb, keep = np.unique(tb, return_index=True)
    return tb, tot[keep]


def _pwl_str(pw):
    t, i = pw
    t = np.maximum(t, 0.0)
    return "PWL(" + " ".join(f"{a:.6e} {b:.6e}" for a, b in zip(t, i)) + ")"


# ============================================================================================================
# netlists
# ============================================================================================================
def _cell_branch(lines, tag, na, nb, c, r_esr, i_leak, pwl):
    if c > 0:
        lines.append(f"Rq{tag} {na} q{tag} {max(r_esr, 1e-3):.6g}")
        lines.append(f"Cd{tag} q{tag} {nb} {c:.6e}")
    if pwl is not None:
        lines.append(f"Is{tag} {na} {nb} DC {i_leak:.6e} {_pwl_str((pwl[0], pwl[1] + i_leak))}")
    elif i_leak > 0:
        lines.append(f"Il{tag} {na} {nb} DC {i_leak:.6e}")


def row_cap_per_um(w: Wires, sa=1.0, sb=1.0):
    """Vdd-Vss wire capacitance of one row per um: BPR pair coupling + the device-layer coupling of each rail, a rail shared by
    two rows giving half of it to each row."""
    return w.c_bpr_pair_per_um + w.c_bpr_dev_per_um * (1.0 / sa + 1.0 / sb)


def region_subckt(region: Region, name="REG", currents=None, bands=None, r_share_a=1.0, r_share_b=1.0, wires_c=True, leak=True,
                  grid="centroid", expose=False):
    """ngspice .subckt of a region.  Ports: aL aR bL bR (Vdd rail left / right tap, Vss rail left / right tap).
    bands=None: full model (one BPR node per cell).  bands=K: cells lumped into K equal-length bands (reduced model).
    grid 'centroid': a band node sits at the mean position of its cells.  grid 'fixed': band k sits at (k + 1/2) L / K in every
    region, so regions of neighbouring rows put their band nodes at the same x and can be tied along a shared rail.
    expose=True adds the band nodes as ports (a0..a{K-1} b0..b{K-1}) for that tie.
    currents: list of PWL per cell (from activity()), or None for AC / DC-leakage only.
    r_share_a / r_share_b: multiply the rail resistance (2.0 when the rail is shared with the neighbouring row: each row's
    region carries half of the rail, and the two halves are tied at the taps and at the exposed band nodes)."""
    w = region.w
    L = region.length_um
    cur = currents or [None] * region.n_cells
    groups = []                                     # (x, [cell indices])
    if bands is None:
        groups = [(pc.x_um, [i]) for i, pc in enumerate(region.cells)]
    else:
        edges = np.linspace(0, L, bands + 1)
        for k in range(bands):
            idx = [i for i, pc in enumerate(region.cells) if edges[k] <= pc.x_um < edges[k + 1] or (k == bands - 1 and pc.x_um == L)]
            if grid == "fixed":
                groups.append((float(0.5 * (edges[k] + edges[k + 1])), idx))
            elif idx:
                groups.append((float(np.mean([region.cells[i].x_um for i in idx])), idx))
    extra = (" " + " ".join(f"a{k}" for k in range(len(groups))) + " " + " ".join(f"b{k}" for k in range(len(groups)))) if expose else ""
    lines = [f".subckt {name} aL aR bL bR{extra}"]
    xs = [0.0] + [g[0] for g in groups] + [L]
    na = ["aL"] + [f"a{k}" for k in range(len(groups))] + ["aR"]
    nb = ["bL"] + [f"b{k}" for k in range(len(groups))] + ["bR"]
    for k in range(len(xs) - 1):
        dx = max(xs[k + 1] - xs[k], 1e-6)
        lines.append(f"Rra{k} {na[k]} {na[k + 1]} {w.r_bpr_per_um * dx * r_share_a:.6g}")
        lines.append(f"Rrb{k} {nb[k]} {nb[k + 1]} {w.r_bpr_per_um * dx * r_share_b:.6g}")
    # wire capacitance of the rails: each node takes half of its two neighbouring segments (ports keep their half)
    if wires_c:
        cpu = row_cap_per_um(w, r_share_a, r_share_b)
        for k in range(len(xs)):
            left = (xs[k] - xs[k - 1]) / 2 if k > 0 else 0.0
            right = (xs[k + 1] - xs[k]) / 2 if k < len(xs) - 1 else 0.0
            c = cpu * (left + right)
            if c > 0:
                lines.append(f"Cw{k} {na[k]} {nb[k]} {c:.6e}")
    for k, (x, idx) in enumerate(groups):
        if not idx:
            continue
        ms = [region.cells[i].model for i in idx]
        n = len(idx)
        lines.append(f"Rva{k} a{k} ca{k} {w.r_vbpr / n:.6g}")
        lines.append(f"Rvb{k} b{k} cb{k} {w.r_vbpr / n:.6g}")
        C = sum(m.c_int_F for m in ms)
        r_esr = (sum(m.r_esr_ohm * m.c_int_F ** 2 for m in ms) / C ** 2) if C > 0 else 0.0
        ileak = sum(m.i_leak_A for m in ms) if leak else 0.0
        pw = _merge_pwl([cur[i] for i in idx]) if any(cur[i] is not None for i in idx) else None
        _cell_branch(lines, k, f"ca{k}", f"cb{k}", C, r_esr, ileak, pw)
    lines.append(f".ends {name}")
    return "\n".join(lines), groups


CAP_INTERNAL = ("Cd",)                                   # cell C_int (device C + gate-to-BPR coupling)
CAP_EXTERNAL = ("Cw", "Cbs", "Cma", "Csi", "Cmb", "Ctt")  # BPR-BPR rail caps, BSM-BSM, nTSV pair network


def apply_cap_mode(netlist: str, mode="all"):
    """Keep only the capacitors of the chosen kind in a netlist written by this package (flat or with .subckt):
    'all', 'external' (no cell C_int), 'internal' (only cell C_int), 'none' (no capacitors)."""
    drop = {"all": (), "external": CAP_INTERNAL, "internal": CAP_EXTERNAL, "none": CAP_INTERNAL + CAP_EXTERNAL}[mode]
    if not drop:
        return netlist
    return "\n".join(l for l in netlist.splitlines() if not (l[:1] == "C" and l.split()[0].startswith(drop)))


def worst_cell_index(region: Region):
    """Cell with the largest DC resistance to the taps (rail path), the place to watch."""
    x = np.array([pc.x_um for pc in region.cells])
    d = np.minimum(x, region.length_um - x)
    return int(np.argmax(d * (1 - d / region.length_um)))      # parallel path: x (L - x) / L


# ============================================================================================================
# running ngspice
# ============================================================================================================
def run_ngspice(deck: str, outputs: list, workdir=None, keep=False):
    """Run an ngspice deck whose .control block writes `wrdata <file> ...` for every file in `outputs`.
    Returns {file: (header list, 2-D array)} and the run time.  Uses the ngspice executable when present, else PySpice's
    shared ngspice (set NGSPICE_LIBRARY_PATH if PySpice cannot find it)."""
    wd = workdir or tempfile.mkdtemp(prefix="bspdn_")
    path = os.path.join(wd, "deck.cir")
    with open(path, "w", encoding="utf-8") as f:
        f.write(deck)
    t0 = time.time()
    exe = shutil.which("ngspice")
    if exe:
        r = subprocess.run([exe, "-b", "deck.cir"], cwd=wd, capture_output=True, text=True)
        log = r.stdout + r.stderr
    else:
        from PySpice.Spice.NgSpice.Shared import NgSpiceShared
        ns = NgSpiceShared.new_instance()
        cwd = os.getcwd()
        try:
            os.chdir(wd); ns.exec_command("source deck.cir"); log = ""
        finally:
            os.chdir(cwd)
    dt = time.time() - t0
    res = {}
    for o in outputs:
        p = os.path.join(wd, o)
        if not os.path.exists(p):
            raise RuntimeError(f"ngspice produced no {o}.  Log:\n{log[-3000:]}")
        with open(p, encoding="utf-8", errors="replace") as f:
            hdr = f.readline().split()
        res[o] = (hdr, np.loadtxt(p, skiprows=1, ndmin=2))
    if not keep and workdir is None:
        shutil.rmtree(wd, ignore_errors=True)
    return res, dt


_OPTS = "set wr_singlescale\nset wr_vecnames\noption numdgt=10\n"


# ============================================================================================================
# region-level analyses (region fed through one nTSV at each tap from ideal Vdd / Vss)
# ============================================================================================================
def _region_testbench(region, sub, w, ac=False):
    L = [sub, f"Xr aL aR bL bR REG"]
    L += [f"Rta1 tA aL {w.r_ntsv}", f"Rta2 tA aR {w.r_ntsv}", f"Rtb1 tB bL {w.r_ntsv}", f"Rtb2 tB bR {w.r_ntsv}"]
    if ac:
        L += ["Vsb tB 0 0", "Iac 0 tA DC 0 AC 1", "Rdc tA 0 1e9"]
    else:
        L += [f"Vsa tA 0 {w.vdd}", "Vsb tB 0 0"]
    return L


def region_impedance(region: Region, bands=None, f=(1e6, 1e12, 20)):
    """Z(f) seen from the nTSV ends (Vdd taps tied, Vss taps tied, 1 A AC between them, cell current sources open).
    Returns f, Z (complex) at the taps and the transfer impedance to the worst cell's Vdd-Vss nodes."""
    sub, groups = region_subckt(region, bands=bands, leak=False)
    wi = worst_cell_index(region)
    k = next(k for k, (_, idx) in enumerate(groups) if wi in idx)
    deck = "* region Z(f)\n" + "\n".join(_region_testbench(region, sub, region.w, ac=True)) + "\n.control\n" + _OPTS
    deck += f"ac dec {f[2]} {f[0]} {f[1]}\n"
    deck += f"wrdata z.txt real(v(tA)) imag(v(tA)) real(v(xr.ca{k})-v(xr.cb{k})) imag(v(xr.ca{k})-v(xr.cb{k}))\n.endc\n.end\n"
    res, dt = run_ngspice(deck, ["z.txt"])
    d = res["z.txt"][1]
    return d[:, 0], d[:, 1] + 1j * d[:, 2], d[:, 3] + 1j * d[:, 4], dt


def region_transient(region: Region, currents, bands=None, T=1e-9, n_cycles=3, dt_step=0.5e-12):
    """Transient of the region with the cell currents.  Returns t, V (groups x time: V(ca)-V(cb) of every cell or band),
    the groups (x, cell indices), the supply current and the run time."""
    sub, groups = region_subckt(region, bands=bands, currents=currents)
    deck = "* region transient\n" + "\n".join(_region_testbench(region, sub, region.w)) + "\n.control\n" + _OPTS
    deck += f"tran {dt_step} {n_cycles * T}\n"
    expr = " ".join(f"v(xr.ca{k})-v(xr.cb{k})" for k in range(len(groups)))
    deck += f"wrdata tr.txt {expr} i(vsa)\n.endc\n.end\n"
    res, dt = run_ngspice(deck, ["tr.txt"])
    d = res["tr.txt"][1]
    return d[:, 0], d[:, 1:-1].T, groups, -d[:, -1], dt


def band_average(V_full, groups_full, groups_banded):
    """Average the full model's cell waveforms over the cells of each band, to compare with the band nodes of the reduced model."""
    pos = {g[1][0]: k for k, g in enumerate(groups_full)}
    return np.array([V_full[[pos[i] for i in idx]].mean(axis=0) for _, idx in groups_banded])


# ============================================================================================================
# tile
# ============================================================================================================
@dataclass
class Tile:
    regions: list            # regions[row][col]; all regions of one column have the same length (taps line up)
    w: Wires = field(default_factory=Wires)

    @property
    def n_rows(self):
        return len(self.regions)

    @property
    def n_cols(self):
        return len(self.regions[0])

    def col_len(self, j):
        return self.regions[0][j].length_um


def make_tile(models, n_rows=4, n_cols=5, region_len_um=8.0, mix=None, w=Wires(), seed=0):
    regs = [[make_region(models, length_um=region_len_um, mix=mix, w=w, seed=seed + 100 * r + c) for c in range(n_cols)]
            for r in range(n_rows)]
    L0 = regs[0][0].length_um
    for row in regs:
        for rg in row:
            assert abs(rg.length_um - L0) < 1e-6, "regions of a column must have equal length"
    return Tile(regs, w)


def _rail_type(p):
    return "a" if p % 2 == 0 else "b"           # rails alternate Vdd (a), Vss (b), Vdd, ...


def ntsv_pair_lines(L, w: Wires, tag, p, n_p, n_q, n_rails, pitch_um):
    """Coupling network between the nTSV of rail p (node n_p) and the one of rail p+1 (node n_q), opposite nets.
    Each nTSV gives 1/2 of its MOS capacitance to each of its two opposite-net neighbours (all of it at an edge rail)."""
    vdd_first = _rail_type(p) == "a"
    sh = lambda q: 1.0 if q in (0, n_rails - 1) else 0.5
    sa, sb = (sh(p), sh(p + 1)) if vdd_first else (sh(p + 1), sh(p))
    pair = w.ntsv_pair(pitch_um, sa, sb)
    na, nb = (n_p, n_q) if vdd_first else (n_q, n_p)
    if w.ntsv_env == "none":                  # old lumped estimate
        if w.c_ntsv_pair > 0:
            L.append(f"Ctt{tag} {na} {nb} {w.c_ntsv_pair:.6e}")
        return
    px.stamp_ntsv_pair(lambda nm, a, b, v: L.append(f"{nm} {a} {b} {v:.6g}"),
                       lambda nm, a, b, v: L.append(f"{nm} {a} {b} {v:.6e}"), tag, na, nb, pair)


def _tile_backside(tile: Tile):
    """Pads, BSM lines and nTSVs of every rail.  Rail p, tap j node: r{p}_{j}.  Returns netlist lines."""
    w = tile.w
    L = []
    nr = tile.n_rows + 1
    for p in range(nr):
        x = _rail_type(p)
        pad = "pa" if x == "a" else "pb"
        seg = tile.col_len(0)
        L.append(f"Rbf{p} {pad} t{p}_0 {w.r_bsm_per_um * seg:.6g}")
        L.append(f"Rnt{p}_0 t{p}_0 r{p}_0 {w.r_ntsv:.6g}")
        for j in range(1, tile.n_cols + 1):
            L.append(f"Rbs{p}_{j} t{p}_{j - 1} t{p}_{j} {w.r_bsm_per_um * tile.col_len(j - 1):.6g}")
            L.append(f"Rnt{p}_{j} t{p}_{j} r{p}_{j} {w.r_ntsv:.6g}")
    for p in range(nr - 1):                      # BSM coupling + nTSV pair network between neighbouring rails at every tap
        for j in range(tile.n_cols + 1):
            seg = tile.col_len(min(j, tile.n_cols - 1))
            L.append(f"Cbs{p}_{j} t{p}_{j} t{p + 1}_{j} {w.c_bsm_pair_per_um * seg:.6e}")
            ntsv_pair_lines(L, w, f"{p}_{j}", p, f"r{p}_{j}", f"r{p + 1}_{j}", nr, 0.144)
    L += [f"Vpa pa 0 {w.vdd}", "Vpb pb 0 0"]
    return L


def build_tile(tile: Tile, currents=None, bands=8):
    """Hierarchical tile: one region .subckt per region (K bands on a fixed grid), placed between the tap nodes of its two rails.
    A rail shared by two rows is carried half by each row's region; the halves are tied at the taps and at every band node, so
    together they are the full rail again (only the lumping of cells into bands is an approximation).
    bands='cell': one band per CPP-sized slot (about one node per cell) = the unreduced hierarchical model."""
    L, probes = [], {}
    nr = tile.n_rows + 1
    for r in range(tile.n_rows):
        for c in range(tile.n_cols):
            rg = tile.regions[r][c]
            K = int(round(rg.length_um / 0.084)) if bands == "cell" else int(bands)
            pa, pb = (r, r + 1) if _rail_type(r) == "a" else (r + 1, r)
            sa = 2.0 if 0 < pa < nr - 1 else 1.0             # inner rails are shared by two rows
            sb = 2.0 if 0 < pb < nr - 1 else 1.0
            cur = currents[r][c] if currents else None
            sub, groups = region_subckt(rg, name=f"REG{r}_{c}", currents=cur, bands=K, r_share_a=sa, r_share_b=sb,
                                        grid="fixed", expose=True)
            L.append(sub)
            ga = " ".join(f"g{pa}_{c}_{k}" for k in range(K))
            gb = " ".join(f"g{pb}_{c}_{k}" for k in range(K))
            L.append(f"X{r}_{c} r{pa}_{c} r{pa}_{c + 1} r{pb}_{c} r{pb}_{c + 1} {ga} {gb} REG{r}_{c}")
            wi = worst_cell_index(rg)
            k = next(k for k, (_, idx) in enumerate(groups) if wi in idx)
            probes[(r, c)] = (f"x{r}_{c}.ca{k}", f"x{r}_{c}.cb{k}")
    L += _tile_backside(tile)
    return "\n".join(L), probes


def build_tile_flat(tile: Tile, currents=None):
    """Reference: the same tile with ONE resistor chain per rail and the cells of both rows on it (no region split)."""
    w = tile.w
    L, probes = [], {}
    nr = tile.n_rows + 1
    # node positions per rail: taps + every cell of every row that uses the rail
    xs = {p: set() for p in range(nr)}
    x0 = np.cumsum([0.0] + [tile.col_len(j) for j in range(tile.n_cols)])
    for p in range(nr):
        xs[p].update(np.round(x0, 9))
    for r in range(tile.n_rows):
        for c in range(tile.n_cols):
            for pc in tile.regions[r][c].cells:
                for p in (r, r + 1):
                    xs[p].add(round(x0[c] + pc.x_um, 9))
    nid = {}
    for p in range(nr):
        xx = sorted(xs[p])
        for k, x in enumerate(xx):
            j = np.where(np.isclose(x0, x))[0]
            nid[(p, x)] = f"r{p}_{j[0]}" if len(j) else f"n{p}_{k}"
        for k in range(len(xx) - 1):
            L.append(f"R{p}_{k} {nid[(p, xx[k])]} {nid[(p, xx[k + 1])]} {w.r_bpr_per_um * (xx[k + 1] - xx[k]):.6g}")
    for r in range(tile.n_rows):
        pa, pb = (r, r + 1) if _rail_type(r) == "a" else (r + 1, r)
        sa = 2.0 if 0 < pa < nr - 1 else 1.0
        sb = 2.0 if 0 < pb < nr - 1 else 1.0
        for c in range(tile.n_cols):
            rg = tile.regions[r][c]
            cur = currents[r][c] if currents else [None] * rg.n_cells
            # rail wire caps of this row: per cell span between its two rails
            for i, pc in enumerate(rg.cells):
                x = round(x0[c] + pc.x_um, 9)
                a, b = nid[(pa, x)], nid[(pb, x)]
                tag = f"{r}_{c}_{i}"
                cw = row_cap_per_um(w, sa, sb) * pc.model.width_um
                L.append(f"Cw{tag} {a} {b} {cw:.6e}")
                L.append(f"Rva{tag} {a} ca{tag} {w.r_vbpr}")
                L.append(f"Rvb{tag} {b} cb{tag} {w.r_vbpr}")
                m = pc.model
                _cell_branch(L, tag, f"ca{tag}", f"cb{tag}", m.c_int_F, m.r_esr_ohm, m.i_leak_A, cur[i])
            # tap halves
            ct = row_cap_per_um(w, sa, sb) * w.tap_width_um / 2
            L.append(f"CwtL{r}_{c} r{pa}_{c} r{pb}_{c} {ct:.6e}")
            L.append(f"CwtR{r}_{c} r{pa}_{c + 1} r{pb}_{c + 1} {ct:.6e}")
            wi = worst_cell_index(rg)
            probes[(r, c)] = (f"ca{r}_{c}_{wi}", f"cb{r}_{c}_{wi}")
    L += _tile_backside(tile)
    return "\n".join(L), probes


def tile_transient(netlist, probes, T=1e-9, n_cycles=3, dt_step=1e-12):
    """Transient of a tile netlist; returns t, dict (row, col) -> worst-cell supply waveform, supply current, run time."""
    keys = sorted(probes)
    expr = " ".join(f"v({probes[k][0]})-v({probes[k][1]})" for k in keys)
    deck = "* tile\n" + netlist + "\n.control\n" + _OPTS + f"tran {dt_step} {n_cycles * T}\nwrdata tile.txt {expr} i(vpa)\n.endc\n.end\n"
    res, dt = run_ngspice(deck, ["tile.txt"])
    d = res["tile.txt"][1]
    t = d[:, 0]
    out = {k: d[:, 1 + i] for i, k in enumerate(keys)}           # wr_singlescale: one time column, then the vectors
    return t, out, -d[:, -1], dt


def count_elements(netlist):
    """(circuit elements, circuit nodes) of a netlist, counting every instance of a .subckt."""
    subs, cur, top = {}, None, []
    for l in netlist.splitlines():
        tok = l.split()
        if not tok:
            continue
        if tok[0].lower() == ".subckt":
            cur = tok[1]; subs[cur] = (tok[2:], [])
        elif tok[0].lower() == ".ends":
            cur = None
        elif tok[0][0] in "RCIVX":
            (subs[cur][1] if cur else top).append(tok)
    n_el, nodes = 0, set()
    for tok in top:
        if tok[0][0] == "X":
            pins, body = subs[tok[-1]]
            n_el += len(body)
            pm = dict(zip(pins, tok[1:-1]))
            for b in body:
                nodes.update(pm.get(n, tok[0] + "." + n) for n in b[1:3])
        else:
            n_el += 1; nodes.update(tok[1:3])
    nodes.discard("0")
    return n_el, len(nodes)
