"""
pdk.py -- everything the pipeline needs from the GT2N PDK, in one small object (PDKData).

Reuses ../bspdn_hier/gt2n_pdk.py (Liberty / LEF / CDL / BSIM-CMG readers and the per-cell PDN model C_int, R_esr, I(t),
leakage).  Adds: the cell's LEF rectangles (pins, BPR rails) for drawing, the SITE size (row height, CPP), and the ITF
sheet / via resistances.  When the PDK zip is not found, the fall-back numbers in config.toml [pdk] are used and
PDKData.source says so.
"""
from __future__ import annotations
import os, pickle, re, sys, zipfile
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
_HIER = os.path.join(os.path.dirname(os.path.dirname(HERE)), "bspdn_hier")
if _HIER not in sys.path:
    sys.path.insert(0, _HIER)


@dataclass
class PDKData:
    source: str
    vdd: float
    cell: str
    row_h: float
    cpp: float
    cell_w: float
    pins: dict                    # pin -> list of (layer, x0, y0, x1, y1), cell-local um (from LEF)
    r_bpr_per_um: float
    r_vbpr: float
    bv0_rpv: float
    bv0_area: float
    itf: dict                     # layer -> {RPSQ, WMIN, ...}; via -> {RPV, AREA}
    c_int: float                  # cell intrinsic Vdd-Vss capacitance (F), incl. the gate-to-BPR coupling when parasitics.bpc
    r_esr: float
    i_leak: float
    q_rise: float                 # supply charge per output-rise event (C)
    q_fall: float
    t_pulse: float                # base width of one event's current triangle (s)
    t_delay: float
    model: object = field(default=None, repr=False)
    c_int_parts: dict = field(default_factory=dict)   # 'device', 'bpc', 'fs_rail' (gt2n_pdk.CellModel.c_parts_F)

    def i_avg(self, alpha, f_clk):
        """Mean supply current of one cell: toggles with probability alpha per cycle, half of them rising."""
        return alpha * f_clk * 0.5 * (self.q_rise + self.q_fall) + self.i_leak

    def p_cell(self, alpha, f_clk):
        return self.vdd * self.i_avg(alpha, f_clk)


def _read_itf(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*(CONDUCTOR|VIA)\s+(\w+)\s*\{(.*)\}", line)
        if m:
            kv = dict(re.findall(r"(\w+)=([\w.\-]+)", m.group(3)))
            out[m.group(2)] = {k: (float(v) if re.match(r"^[\d.eE+-]+$", v) else v) for k, v in kv.items()}
    return out


def _read_macro(lef_path, macro):
    pins, cur, layer, inside = {}, None, None, False
    for line in open(lef_path, encoding="utf-8", errors="replace"):
        s = line.strip()
        if s.startswith(f"MACRO {macro}"):
            inside = True; continue
        if not inside:
            continue
        if s.startswith(f"END {macro}"):
            break
        m = re.match(r"PIN\s+(\S+)", s)
        if m:
            cur = m.group(1); pins[cur] = []; continue
        if s.startswith("OBS"):
            cur = "OBS"; pins[cur] = []; continue
        m = re.match(r"LAYER\s+(\S+)", s)
        if m:
            layer = m.group(1); continue
        m = re.match(r"RECT\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", s)
        if m and cur:
            pins[cur].append((layer, *map(float, m.groups())))
    return pins


def _site(lef_path):
    txt = open(lef_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"SITE\s+\S+\s+CLASS\s+CORE\s*;\s*SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", txt)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def load_pdk(cfg, cache=True, verbose=True):
    """PDKData for cfg.pdk.cell.  Caches the result in <config dir>/out/pdk_<cell>.pkl."""
    P = cfg.pdk
    X = getattr(cfg, "parasitics", None)
    bpc = (X.bpc or None) if (X and X.enable) else None
    pdn = X.pdn if (X and X.enable) else "bspdn"
    tag = f"_{(bpc or 'nobpc').lower()}" + ("_fspdn" if pdn == "fspdn" else "")
    cache_path = os.path.join(cfg._dir, "out", f"pdk_{P.cell}_{P.flavor}_{P.corner}{tag}.pkl")
    if cache and P.use_pdk and os.path.exists(cache_path):
        d = pickle.load(open(cache_path, "rb"))
        if verbose:
            print(f"PDK data from cache {os.path.relpath(cache_path, cfg._dir)}")
        return d
    fall = PDKData("config.toml fall-back values (PDK not used)", P.vdd, P.cell, P.row_height_um, P.cpp_um,
                   P.cell_width_um, {}, P.r_bpr_sheet / P.bpr_width_um, P.r_vbpr, P.bv0_rpv, P.bv0_area_um2, {},
                   P.c_int_F, P.r_esr_ohm, P.i_leak_A, P.q_rise_C, 0.0, P.t_pulse_s, 17e-12)
    if not P.use_pdk:
        return fall
    zip_path = os.path.join(cfg._dir, P.zip_path)
    extract = os.path.join(cfg._dir, P.extract_to)
    try:
        import gt2n_pdk as gp
        root = gp.find_pdk(zip_path=zip_path, extract_to=extract)
    except Exception as e:                                                   # noqa: BLE001
        print(f"PDK not found ({e}); using the config.toml fall-back values")
        return fall
    # the extra files this module reads (gt2n_pdk only extracts what it needs)
    need = ["GAA_PDK/GT2N/nxtgrd/GT2.itf", "GAA_PDK/GT2N/techlib/gt2_tech.lef"]
    if os.path.isfile(zip_path):
        with zipfile.ZipFile(zip_path) as z:
            for m in need:
                if not os.path.exists(os.path.join(extract, m)):
                    z.extract(m, extract)
    pdkroot = root
    itf = _read_itf(os.path.join(pdkroot, "nxtgrd", "GT2.itf"))
    lef = os.path.join(pdkroot, "lef", P.corner, f"gt2_6t_{P.flavor}.lef")
    cpp, row_h = _site(lef)
    G = gp.GT2N(root, P.flavor, P.corner, P.vdd, bpc=bpc, pdn=pdn)
    G.calibrate()
    m = G.cell(P.cell)
    ev = m.events(P.vdd, load_F=cfg.activity.load_fF * 1e-15)
    pins = _read_macro(lef, G.full(P.cell))
    bpr = itf["BPR"]
    d = PDKData(f"GT2N PDK ({P.flavor}, {P.corner}, {P.vdd} V), k_cal = {G.k_cal:.3f}, BPC {bpc}, {pdn}", P.vdd, P.cell, row_h, cpp,
                m.width_um, pins, bpr["RPSQ"] / bpr["WMIN"], itf["VBPR"]["RPV"], itf["BV0"]["RPV"], itf["BV0"]["AREA"],
                itf, m.c_int_F, m.r_esr_ohm, m.i_leak_A, ev["out_rise"][0], ev["out_fall"][0],
                0.5 * (ev["out_rise"][2] + ev["out_fall"][2]), 0.5 * (ev["out_rise"][1] + ev["out_fall"][1]), None,
                dict(m.c_parts_F))
    if cache:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        pickle.dump(d, open(cache_path, "wb"))
    if verbose:
        print("PDK:", d.source)
    return d
