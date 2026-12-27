"""
gt2n_pdk.py -- read the GT2N 2 nm nanosheet PDK (Georgia Tech, github.com/azadnaeemi/GT2N) and characterize standard cells
for power-delivery analysis.  This is the LEAF of the hierarchy  cell -> cell region -> tile -> chip.

For every cell it produces a small "PDN cell model":

    vdd pin o----[ R_esr ]----||----o vss pin        C_int  : intrinsic rail-to-rail capacitance of the cell while it is NOT switching
              |                     |                 R_esr    : series resistance of that capacitance (on-resistance of the devices)
              +-------( I(t) )------+                 I(t)     : supply current drawn when the cell switches (+ leakage as DC)

Where the numbers come from (and how sure we are):
  * C_int  : the cell's transistor netlist (CDL) + the BSIM-CMG model card (EOT, sheet width/thickness, NFIN, DLC, CGSL, CFS).
               Each transistor contributes gate-channel capacitance when ON and overlap/fringe always.  For every static input state a
               switch-level solve finds which nodes sit at VDD, which at VSS and which float; the capacitance network is then reduced
               (Kron / Schur complement) to the one capacitance between VDD and VSS.  This is what a low-frequency AC measurement of
               the cell in SPICE would give.  One scalar calibration (k_cal) makes the model's input-pin capacitances match the
               Liberty pin capacitances of the PDK, so the absolute level is anchored to the PDK's own SPICE characterization.
  * R_esr    : output drive resistance from the Liberty delay-vs-load slope (R = d(delay)/dC / ln 2).
  * I(t)     : Liberty internal energy (internal_power tables) + load charge C_L * VDD, released as a triangular pulse whose width
               follows the Liberty output transition time and whose position follows the Liberty cell delay.
  * leakage  : Liberty cell_leakage_power / VDD.
  * width    : LEF SIZE.
Optional: `spice_netlist_cell()` writes a transistor-level ngspice deck of the same cell with the PDK BSIM-CMG card so the model
above can be checked with a real AC / transient simulation once a BSIM-CMG OSDI library (OpenVAF-compiled bsimcmg.va) is available.
"""
from __future__ import annotations
import itertools, math, os, re, zipfile
from dataclasses import dataclass, field
import numpy as np

EPS0 = 8.854187817e-12

# ============================================================================================================
# locating the PDK
# ============================================================================================================
def find_pdk(pdk_dir=None, zip_path=None, extract_to=None):
    """Return the GT2N root folder (the one holding cdl/, device/, lib/, lef/).  Looks at pdk_dir, then ./GAA_PDK/GT2N, then
    unzips zip_path (default ./GAA_PDK.zip) into extract_to (default ./_pdk)."""
    cands = [pdk_dir, "GAA_PDK/GT2N", "GT2N", "_pdk/GAA_PDK/GT2N"]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "cdl")):
            return os.path.abspath(c)
    zip_path = zip_path or "GAA_PDK.zip"
    if os.path.isfile(zip_path):
        extract_to = extract_to or "_pdk"
        with zipfile.ZipFile(zip_path) as z:
            members = [m for m in z.namelist() if re.search(r"GT2N/(cdl|device|lib/tt|lef/tt|nxtgrd)/", m)]
            z.extractall(extract_to, members)
        root = os.path.join(extract_to, "GAA_PDK", "GT2N")
        if os.path.isdir(os.path.join(root, "cdl")):
            return os.path.abspath(root)
    raise FileNotFoundError("GT2N PDK not found: pass pdk_dir=... (folder with cdl/, device/, lib/) or zip_path=.../GAA_PDK.zip")


# ============================================================================================================
# Liberty (.lib) parser -- small recursive-descent parser, enough for cells / pins / timing / internal_power tables
# ============================================================================================================
_TOK = re.compile(r'"(?:[^"\\]|\\.)*"|[A-Za-z_][\w\.\[\]!]*|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[(){}:;,]')


class _Group(dict):
    pass


def _parse_lib_text(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S).replace("\\\n", " ")
    toks = _TOK.findall(text)
    pos = 0

    def parse_body():
        nonlocal pos
        g = _Group(attrs={}, groups=[])
        while pos < len(toks) and toks[pos] != "}":
            name = toks[pos]; pos += 1
            if toks[pos] == ":":                         # simple attribute  name : value ;
                pos += 1; val = []
                while toks[pos] != ";":
                    val.append(toks[pos]); pos += 1
                pos += 1
                g["attrs"][name] = " ".join(v.strip('"') for v in val)
            elif toks[pos] == "(":                       # group or complex attribute
                pos += 1; args, cur = [], []
                while toks[pos] != ")":
                    if toks[pos] == ",":
                        args.append(" ".join(cur)); cur = []
                    else:
                        cur.append(toks[pos].strip('"'))
                    pos += 1
                if cur:
                    args.append(" ".join(cur))
                pos += 1
                if pos < len(toks) and toks[pos] == "{":
                    pos += 1
                    sub = parse_body(); pos += 1         # skip "}"
                    sub["type"], sub["args"] = name, args
                    g["groups"].append(sub)
                else:
                    if pos < len(toks) and toks[pos] == ";":
                        pos += 1
                    g["attrs"].setdefault(name, args)
            else:
                pos += 1
        return g

    return parse_body()


def _nums(s):
    return np.array([float(x) for x in re.split(r"[,\s]+", " ".join(s) if isinstance(s, list) else s) if x])


@dataclass
class LibTable:
    index_1: np.ndarray
    index_2: np.ndarray | None
    values: np.ndarray

    def __call__(self, x1, x2=None):
        """Bilinear interpolation (clamped) at input slew x1 [ps] and load x2 [pF]."""
        if self.values.size == 1:
            return float(self.values.ravel()[0])
        if self.index_2 is None or self.values.ndim == 1:
            return float(np.interp(x1, self.index_1, self.values.ravel()))
        row = np.array([np.interp(x2, self.index_2, r) for r in self.values])
        return float(np.interp(x1, self.index_1, row))


def _table(g):
    a = g["attrs"]
    i1 = _nums(a["index_1"]) if "index_1" in a else np.array([0.0])
    i2 = _nums(a["index_2"]) if "index_2" in a else None
    rows = a["values"] if isinstance(a["values"], list) else [a["values"]]
    vals = np.array([_nums(r) for r in rows])
    if i2 is None:
        vals = vals.ravel()
    return LibTable(i1, i2, vals)


@dataclass
class LibCell:
    name: str
    area_um2: float
    leakage_W: float
    pin_cap_F: dict                # input pin -> capacitance (F)
    outputs: list
    power: list                    # (output_or_input_pin, related_pin, 'rise'/'fall', LibTable[pJ])
    timing: list                   # (output_pin, related_pin, kind, LibTable[ps])   kind = cell_rise / rise_transition ...


def read_liberty(path):
    """Parse a GT2N Liberty file.  Units of this library: time ps, cap pF, leakage uW, internal energy pJ (V^2 * pF)."""
    root = _parse_lib_text(open(path, encoding="utf-8", errors="replace").read())
    lib = root["groups"][0]
    cells = {}
    for c in lib["groups"]:
        if c["type"] != "cell":
            continue
        name = c["args"][0]
        pins, outs, power, timing = {}, [], [], []
        for p in c["groups"]:
            if p["type"] != "pin":
                continue
            pn = p["args"][0]
            d = p["attrs"].get("direction", "")
            if d == "input":
                pins[pn] = float(p["attrs"].get("capacitance", 0)) * 1e-12
            elif d == "output":
                outs.append(pn)
            for sub in p["groups"]:
                if sub["type"] == "internal_power":
                    rel = sub["attrs"].get("related_pin", "")
                    for t in sub["groups"]:
                        if t["type"] in ("rise_power", "fall_power"):
                            power.append((pn, rel, t["type"][:4], _table(t)))
                elif sub["type"] == "timing":
                    rel = sub["attrs"].get("related_pin", "")
                    for t in sub["groups"]:
                        if t["type"] in ("cell_rise", "cell_fall", "rise_transition", "fall_transition"):
                            timing.append((pn, rel, t["type"], _table(t)))
        cells[name] = LibCell(name, float(c["attrs"].get("area", 0)), float(c["attrs"].get("cell_leakage_power", 0)) * 1e-6,
                              pins, outs, power, timing)
    return cells


# ============================================================================================================
# LEF sizes, CDL netlists, BSIM-CMG model card
# ============================================================================================================
def read_lef_sizes(path):
    """MACRO name -> (width_um, height_um)."""
    out, cur = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*MACRO\s+(\S+)", line)
        if m:
            cur = m.group(1)
        m = re.match(r"\s*SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", line)
        if m and cur:
            out[cur] = (float(m.group(1)), float(m.group(2))); cur = None
    return out


@dataclass
class Fet:
    name: str
    d: str
    g: str
    s: str
    kind: str          # 'n' or 'p'
    L: float
    m: int


def read_cdl(path):
    """subckt name -> (pins, list of raw element lines).  Hierarchy (X lines) is kept; flatten with flatten()."""
    subs, cur = {}, None
    lines = []
    for raw in open(path, encoding="utf-8", errors="replace"):
        raw = raw.rstrip("\n")
        if raw.startswith("+") and lines:
            lines[-1] += " " + raw[1:]
        else:
            lines.append(raw)
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("*"):
            continue
        tok = s.split()
        if tok[0].lower() == ".subckt":
            cur = tok[1]; subs[cur] = (tok[2:], [])
        elif tok[0].lower() == ".ends":
            cur = None
        elif cur:
            subs[cur][1].append(tok)
    return subs


def flatten(subs, name, prefix="", netmap=None):
    pins, elems = subs[name]
    netmap = netmap or {p: p for p in pins}

    def net(n):
        return netmap.get(n, prefix + n)

    fets = []
    for tok in elems:
        if tok[0][0] in "Mm":
            d, g, s = tok[1:4]
            mdl = tok[4] if "=" not in tok[4] else None
            if len(tok) > 5 and "=" not in tok[5]:          # 4-terminal form (with4nodes)
                mdl = tok[5]
            kw = {k.lower(): v for k, v in (t.split("=") for t in tok if "=" in t)}
            L = float(kw.get("l", "0.014u").replace("u", "e-6"))
            fets.append(Fet(prefix + tok[0], net(d), net(g), net(s), "p" if mdl.lower().startswith("p") else "n", L, int(float(kw.get("m", 1)))))
        elif tok[0][0] in "Xx":
            sub = tok[-1]
            spins = subs[sub][0]
            nm = {p: net(a) for p, a in zip(spins, tok[1:-1])}
            fets += flatten(subs, sub, prefix + tok[0] + ".", nm)
    return fets


def read_model_card(path):
    """BSIM-CMG card of the PDK (.LIB nfet_typ / pfet_typ).  Returns {'n': {param: value}, 'p': {...}} (lower-case keys)."""
    out, cur = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        m = re.match(r"\.MODEL\s+(\S+)\s+(NMOS|PMOS)", s, re.I)
        if m:
            cur = "n" if m.group(2).upper() == "NMOS" else "p"; out[cur] = {}
            continue
        if cur and s.startswith("+") and "=" in s:
            k, v = s[1:].split("=", 1)
            v = v.strip().strip('"')
            try:
                out[cur][k.strip().lower()] = float(eval(v, {"__builtins__": {}}))   # values such as "10**4.41992"
            except Exception:
                out[cur][k.strip().lower()] = v
        if s.upper().startswith(".ENDL"):
            cur = None
    return out


# ============================================================================================================
# capacitance of one nanosheet FET from the BSIM-CMG card (first-order, bias-independent pieces)
# ============================================================================================================
def fet_caps(card, L):
    """Return (C_gc_on, C_ov_side) in F for one device of the card.
    C_gc_on  : gate-to-channel capacitance in inversion = Cox * Weff * NFIN * LeffCV, LeffCV = L - 2*DLC
    C_ov_side: overlap + outer fringe per side = (CGSO + CGSL + CFS) * Weff * NFIN
    Weff per sheet for GEOMOD = 2 (four-sided gate) = 2*HFIN + 2*TFIN.  HFIN is the sheet width (31 nm for w31), TFIN the sheet
    thickness, NFIN the number of stacked sheets (3)."""
    geomod = int(card.get("geomod", 1))
    hfin, tfin = card["hfin"], card["tfin"]
    weff = {0: 2 * hfin, 1: 2 * hfin + tfin, 2: 2 * hfin + 2 * tfin}.get(geomod, 2 * hfin + 2 * tfin)
    nfin = card.get("nfin", 1)
    cox = card.get("epsrox", 3.9) * EPS0 / card["eot"]
    leff_cv = L + card.get("xl", 0.0) - 2 * card.get("dlc", 0.0)
    c_gc = cox * weff * nfin * leff_cv
    c_ov = (card.get("cgso", 0.0) + card.get("cgsl", 0.0) + card.get("cfs", 0.0)) * weff * nfin
    return c_gc, c_ov


# ============================================================================================================
# switch-level solve of a static CMOS netlist + capacitance network reduction
# ============================================================================================================
def switch_level(fets, inputs: dict, seed=0, iters=60):
    """Logic value (0 / 1 / None=floating) of every node for the given input values.  Latches settle from a random start."""
    nodes = sorted({n for f in fets for n in (f.d, f.g, f.s)})      # sorted: set order depends on the hash seed
    rng = np.random.default_rng(seed)
    val = {n: int(rng.integers(0, 2)) for n in nodes}
    val.update(inputs); val["vdd"], val["vss"] = 1, 0
    fixed = set(inputs) | {"vdd", "vss"}
    for _ in range(iters):
        parent = {n: n for n in set(nodes) | fixed}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for f in fets:
            g = val.get(f.g)
            on = (g == 1) if f.kind == "n" else (g == 0)
            if on:
                parent[find(f.d)] = find(f.s)
        root_val = {}
        for n in fixed:
            if n in ("vdd", "vss"):
                r = find(n); root_val.setdefault(r, set()).add(val[n])
        new = {}
        for n in nodes:
            if n in fixed:
                continue
            rv = root_val.get(find(n))
            new[n] = (next(iter(rv)) if rv and len(rv) == 1 else (None if rv else val.get(n)))
        changed = any(val.get(n) != v for n, v in new.items())
        val.update(new)
        if not changed:
            break
    return val


def _kron_c_between(caps, group):
    """caps: list of (node_a, node_b, C).  group: node -> 'H' (tied to VDD), 'L' (tied to VSS) or None (floating).
    Return the capacitance between VDD and VSS after eliminating the floating nodes (Schur complement)."""
    fl = sorted({n for a, b, _ in caps for n in (a, b) if group.get(n) is None})
    idx = {"H": 0, "L": 1, **{n: i + 2 for i, n in enumerate(fl)}}
    N = 2 + len(fl)
    K = np.zeros((N, N))
    for a, b, c in caps:
        ia = idx[group.get(a) or a] if group.get(a) else idx[a]
        ib = idx[group.get(b) or b] if group.get(b) else idx[b]
        if ia == ib:
            continue
        K[ia, ia] += c; K[ib, ib] += c; K[ia, ib] -= c; K[ib, ia] -= c
    # ground L (index 1); reduce onto H
    keep, elim = [0], list(range(2, N))
    if not elim:
        return K[0, 0]
    Kff = K[np.ix_(elim, elim)] + 1e-30 * np.eye(len(elim))
    return float(K[0, 0] - K[np.ix_(keep, elim)] @ np.linalg.solve(Kff, K[np.ix_(elim, keep)]))


# ============================================================================================================
# the per-cell PDN model
# ============================================================================================================
@dataclass
class CellModel:
    name: str
    width_um: float
    c_int_F: float               # mean over input states
    c_int_min_F: float
    c_int_max_F: float
    r_esr_ohm: float
    i_leak_A: float
    pin_cap_lib_F: dict
    pin_cap_model_F: dict
    n_fets: int
    lib: LibCell | None = field(default=None, repr=False)
    c_parts_F: dict = field(default_factory=dict)   # C_int split: 'device' (gate-channel + overlap/fringe), 'bpc' (gate to
                                                    # BPR/TSVM/BSC, Liu et al. 2025), 'fs_rail' (front-side rail to signal,
                                                    # Kim et al. 2022; 0 for BSPDN).  Parts are the C_int with only that term
                                                    # removed subtracted from the total (the Kron reduction is not additive).

    # ---- switching events -------------------------------------------------------------------------------------
    def events(self, vdd, slew_ps=15.76, load_F=2.0e-15, clock_pin=("CLK",)):
        """Supply charge and pulse shape of the cell's switching events, from the Liberty tables.
        Returns a dict: kind -> (Q_vdd [C], t_delay [s], t_width [s]).  kinds: 'out_rise', 'out_fall', and 'clk' for clocked cells."""
        L = self.lib
        if L is None or not L.outputs or not L.timing:      # no outputs / no timing arcs (tie, filler, tap): never switches
            return {}
        out = L.outputs[0]
        load_pF = load_F * 1e12

        def tbl(kind, rel=None):
            for (o, r, k, t) in L.timing:
                if o == out and k == kind and (rel is None or r == rel):
                    return t(slew_ps, load_pF)
            return None

        def epow(pin, rel, edge):
            v = [t(slew_ps, load_pF) for (p, r, e, t) in L.power if p == pin and r == rel and e == edge]
            return max(v) if v else 0.0

        clk = next((c for c in clock_pin if c in L.pin_cap_F), None)
        rel = clk or next(iter(L.pin_cap_F), "")
        ev = {}
        for edge, dk, tk in (("rise", "cell_rise", "rise_transition"), ("fall", "cell_fall", "fall_transition")):
            e_int = epow(out, rel, edge) * 1e-12                     # pJ -> J
            q = e_int / vdd + (load_F * vdd if edge == "rise" else 0.0)
            td = (tbl(dk, rel) or 10.0) * 1e-12
            tw = max(2.5 * (tbl(tk, rel) or 5.0), 2.0) * 1e-12       # 30-70 % transition -> 0-100 % base of the pulse
            ev["out_" + edge] = (q, td, tw)
        if clk:
            e_clk = sum(t(slew_ps) for (p, r, e, t) in L.power if p == clk) * 1e-12   # rise + fall internal energy of the clock pin
            ev["clk"] = (e_clk / vdd, 2e-12, max(2.5 * slew_ps, 2.0) * 1e-12)
        return ev


def drive_resistance(lib: LibCell):
    """Output drive resistance from the Liberty delay-vs-load slope at the smallest input slew: R = d(delay)/dC / ln 2."""
    rs = []
    for (o, r, k, t) in lib.timing:
        if k in ("cell_rise", "cell_fall") and t.index_2 is not None and t.values.ndim == 2:
            slope = (t.values[0, -1] - t.values[0, 0]) * 1e-12 / ((t.index_2[-1] - t.index_2[0]) * 1e-12)
            rs.append(slope / math.log(2))
    return float(np.mean(rs)) if rs else float("nan")


class GT2N:
    """One library flavour of the PDK (default w31_svt, tt corner, 0.7 V)."""

    def __init__(self, pdk_root, flavor="w31_svt", corner="tt", vdd=0.7, bpc="BPR", pdn="bspdn", fs_rail_frac=None):
        """bpc: backside power connection that couples to the gate (Liu et al. 2025): 'BPR' (GT2N), 'TSVM', 'BSC' or None.
        pdn: 'bspdn' (rails on the backside: no front-side rail-to-signal coupling) or 'fspdn' (adds fs_rail_frac x the
        Liberty pin cap of every input between the pin and the rails, Kim et al. 2022: 1-2 %)."""
        from parasitics import bpc_fraction, FS_RAIL_FRAC
        self.root, self.flavor, self.vdd = pdk_root, flavor, vdd
        self.bpc, self.pdn = bpc, pdn
        self.k_bpc = bpc_fraction(bpc)
        self.fs_rail_frac = FS_RAIL_FRAC if fs_rail_frac is None else fs_rail_frac
        w, vt = flavor.split("_")
        self.lib = read_liberty(os.path.join(pdk_root, "lib", corner, f"gt2_6t_{flavor}_{corner}_0p{int(round(vdd * 10))}v25c.lib"))
        self.lef = read_lef_sizes(os.path.join(pdk_root, "lef", corner, f"gt2_6t_{flavor}.lef"))
        self.cdl = read_cdl(os.path.join(pdk_root, "cdl", f"gt2_6t_{flavor}.cdl"))
        self.card_path = os.path.join(pdk_root, "device", corner, f"gt2_{flavor}_{corner}.sp")
        self.card = read_model_card(self.card_path)
        self.k_cal = 1.0
        self.caps = {k: fet_caps(self.card[k], 14e-9) for k in ("n", "p")}

    def full(self, base):
        return f"gt2_6t_{base}_{self.flavor}"

    # ---- capacitance model -----------------------------------------------------------------------------------
    def _fet_caps(self, f):
        c_gc, c_ov = fet_caps(self.card[f.kind], f.L)
        return self.k_cal * c_gc * f.m, self.k_cal * c_ov * f.m

    def input_pin_caps_model(self, base):
        """Input-pin capacitance predicted by the model: per gate, half the channel cap (on half of the time) + both overlaps."""
        fets = flatten(self.cdl, self.full(base))
        pins = self.cdl[self.full(base)][0]
        out = {}
        for p in pins:
            c = 0.0
            for f in fets:
                if f.g == p:
                    cg, co = self._fet_caps(f)
                    c += 0.5 * cg + 2 * co
            if c > 0:
                out[p] = c
        return out

    def calibrate(self, cells=None):
        """Single scalar k_cal so that the model's input-pin caps match the Liberty pin caps (least squares over many pins).
        Returns (k_cal, table of (cell, pin, lib_fF, model_fF) after calibration)."""
        self.k_cal = 1.0
        cells = cells or [c[len("gt2_6t_"):-len(self.flavor) - 1] for c in self.lib if c in self.cdl]
        pairs = []
        for b in cells:
            lc = self.lib.get(self.full(b))
            if lc is None:
                continue
            mdl = self.input_pin_caps_model(b)
            for p, c in lc.pin_cap_F.items():
                if p in mdl:
                    pairs.append((b, p, c, mdl[p]))
        a = np.array([[x[2], x[3]] for x in pairs])
        self.k_cal = float((a[:, 0] @ a[:, 1]) / (a[:, 1] @ a[:, 1]))
        rows = [(b, p, cl * 1e15, cm * self.k_cal * 1e15) for (b, p, cl, cm) in pairs]
        return self.k_cal, rows

    def intrinsic_cap(self, base, c_out_wire_F=0.0, max_states=64, seed=0, terms=("device", "bpc", "fs_rail")):
        """Rail-to-rail capacitance of a non-switching cell, per static input state.  Returns (mean, min, max, list).
        terms: which capacitances enter -- 'device' (BSIM-CMG gate-channel + overlap/fringe), 'bpc' (gate to the backside
        power connection on the source side, Liu et al.), 'fs_rail' (front-side rails to the input pins, FSPDN only)."""
        name = self.full(base)
        pins = self.cdl[name][0]
        fets = flatten(self.cdl, name)
        if not fets:
            return 0.0, 0.0, 0.0, []
        lc = self.lib.get(name)
        ins = [p for p in pins if p not in ("vdd", "vss") and (lc is None or p in lc.pin_cap_F)]
        outs = lc.outputs if lc else []
        states = list(itertools.product((0, 1), repeat=len(ins)))
        if len(states) > max_states:
            rng = np.random.default_rng(seed)
            states = [tuple(rng.integers(0, 2, len(ins))) for _ in range(max_states)]
        res = []
        for st in states:
            inp = dict(zip(ins, st))
            val = switch_level(fets, inp, seed=seed)
            caps = []
            for f in fets:
                cg, co = self._fet_caps(f)
                on = (val.get(f.g) == 1) if f.kind == "n" else (val.get(f.g) == 0)
                cs = co + (0.5 * cg if on else 0.0)
                if "device" in terms:
                    caps += [(f.g, f.s, cs), (f.g, f.d, cs)]
                if "bpc" in terms and self.k_bpc > 0:
                    for rail in (f.s, f.d):                       # the BPC sits on the terminal tied to a rail (the source)
                        if rail in ("vdd", "vss"):
                            caps.append((f.g, rail, self.k_bpc * co))
            if "fs_rail" in terms and self.pdn == "fspdn" and lc is not None:
                for pn in ins:
                    c = self.fs_rail_frac * lc.pin_cap_F.get(pn, 0.0)
                    caps += [(pn, "vdd", c / 2), (pn, "vss", c / 2)]
            for o in outs:
                if c_out_wire_F > 0:
                    caps.append((o, "vss", c_out_wire_F))
            grp = {n: ("H" if v == 1 else "L" if v == 0 else None) for n, v in val.items()}
            grp["vdd"], grp["vss"] = "H", "L"
            res.append(_kron_c_between(caps, grp))
        res = np.array(res)
        return float(res.mean()), float(res.min()), float(res.max()), res

    def cell(self, base, c_out_wire_F=0.0, r_esr_ref="inv_x1"):
        name = self.full(base)
        w = self.lef.get(name, (0.0, 0.144))[0]
        lc = self.lib.get(name)
        cm, cmin, cmax, _ = self.intrinsic_cap(base, c_out_wire_F) if name in self.cdl else (0.0, 0.0, 0.0, None)
        parts = {}
        if name in self.cdl:
            for t in ("device", "bpc", "fs_rail"):
                rest = tuple(x for x in ("device", "bpc", "fs_rail") if x != t)
                parts[t] = cm - self.intrinsic_cap(base, c_out_wire_F, terms=rest)[0]
        r = drive_resistance(lc) if (lc and lc.timing) else drive_resistance(self.lib[self.full(r_esr_ref)])
        return CellModel(base, w, cm, cmin, cmax, r, (lc.leakage_W / self.vdd) if lc else 0.0,
                         dict(lc.pin_cap_F) if lc else {}, self.input_pin_caps_model(base) if name in self.cdl else {},
                         len(flatten(self.cdl, name)) if name in self.cdl else 0, lc, parts)

    def cell_names(self):
        return sorted(c[len("gt2_6t_"):-len(self.flavor) - 1] for c in self.lef)

    # ---- optional transistor-level check ----------------------------------------------------------------------
    def spice_netlist_cell(self, base, osdi_path="bsimcmg.osdi", analysis="ac", inputs=None):
        """ngspice deck of one cell with the PDK BSIM-CMG card, for checking C_int with a real AC sweep.
        Needs a BSIM-CMG OSDI library: compile bsimcmg.va (BSIM-CMG 111) with OpenVAF, then ngspice loads it with pre_osdi.
        Not run here (no BSIM-CMG in the stock ngspice build).  Inputs held at the given logic values; VDD carries an AC source;
        C_int = Im(I_vdd) / (2 pi f) at low frequency."""
        name = self.full(base)
        fets = flatten(self.cdl, name)
        lines = [f"* {name}: rail-to-rail C by AC sweep (BSIM-CMG via OSDI)", ".control", f"pre_osdi {osdi_path}", ".endc"]
        for k, mname in (("n", "nmos_svt"), ("p", "pmos_svt")):
            prm = " ".join(f"{a}={v}" for a, v in self.card[k].items() if isinstance(v, float) and a not in ("level", "l"))
            lines.append(f".model {mname} bsimcmg type={1 if k == 'n' else 0} {prm}")
        for i, f in enumerate(fets):
            b = "vdd" if f.kind == "p" else "vss"
            lines.append(f"N{i} {f.d} {f.g} {f.s} {b} {'pmos_svt' if f.kind == 'p' else 'nmos_svt'} L={f.L:.3e} NFIN={self.card[f.kind].get('nfin', 3):g}")
        lines.append(f"Vdd vdd 0 DC {self.vdd} AC 1")
        lines.append("Vss vss 0 0")
        for p, v in (inputs or {}).items():
            lines.append(f"V{p} {p} 0 {self.vdd if v else 0}")
        lines += [".control", "ac dec 10 1e6 1e11", "wrdata cell_ac.txt imag(i(vdd))", ".endc", ".end"]
        return "\n".join(lines)
