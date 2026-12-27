"""
config.py -- load config.toml, check / snap the grid, and derive every length the other modules use.

Grid rules (why the tile has to be "nice"):
  * every tile must look the same to the pre-characterized template models, so the tile height must be an EVEN number of
    rows (rail 0 of every tile is a Vss rail) and the tile width a whole number of cell slots (one cell type everywhere,
    slot = cell width, itself a multiple of the CPP);
  * the nTSV pitch must be a whole number of slots AND divide the tile, so every region of a template is identical and
    the TSV columns sit at the same place in every tile;
  * the global backside grid pitch and the bump pitch must divide half the tile, so the grid ports of neighbouring tiles
    line up and every tile gets the same bumps.
With snap = true the nominal values are moved to the nearest valid ones (reported); with snap = false a violation raises.
"""
from __future__ import annotations
import copy, math, os, tomllib
from dataclasses import dataclass, field
from functools import reduce
from types import SimpleNamespace

NM = 1e-3   # 1 nm in um


def _ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_ns(v) for v in d]
    return d


def _dict(ns):
    if isinstance(ns, SimpleNamespace):
        return {k: _dict(v) for k, v in vars(ns).items()}
    if isinstance(ns, list):
        return [_dict(v) for v in ns]
    return ns


def load_config(path=None, **overrides):
    """Read config.toml (default: the one next to the package).  overrides: 'section.key' = value, e.g.
    load_config(**{"domain.n_tiles": 4})."""
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.toml")
    with open(path, "rb") as f:
        d = tomllib.load(f)
    for k, v in overrides.items():
        sec, key = k.split(".", 1)
        d.setdefault(sec, {})[key] = v
    cfg = _ns(d)
    cfg._path = os.path.abspath(path)
    cfg._dir = os.path.dirname(cfg._path)
    return cfg


def cfg_copy(cfg, **overrides):
    d = _dict(cfg)
    for k, v in overrides.items():
        sec, key = k.split(".", 1)
        d[sec][key] = v
    c = _ns({k: v for k, v in d.items() if not k.startswith("_")})
    c._path, c._dir = cfg._path, cfg._dir
    return c


def scaled(cfg, factor):
    """Same configuration with every 'floorplan' length (domain, pitches, grid, bumps) multiplied by factor.  Row height,
    CPP, cell and nTSV sizes stay physical.  Used for the flat-vs-hierarchical validation, where the flat netlist must
    stay small enough for ngspice."""
    return cfg_copy(cfg, **{"domain.size_um": cfg.domain.size_um * factor,
                            "ntsv.pitches_um": [p * factor for p in cfg.ntsv.pitches_um],
                            "global_grid.pitch_um": cfg.global_grid.pitch_um * factor,
                            "package.bump_pitch_um": cfg.package.bump_pitch_um * factor})


# ---------------------------------------------------------------------------------------------------------------------
def _nm(x):
    return int(round(x / NM))


def _lcm(a, b):
    return a * b // math.gcd(a, b)


def _divisors(n):
    return sorted({d for i in range(1, int(n ** 0.5) + 1) if n % i == 0 for d in (i, n // i)})


@dataclass
class Derived:
    """All lengths in um, all counts exact."""
    row_h: float
    cpp: float
    slot_w: float                 # = cell width (one cell type)
    tile_um: float
    n_tiles: int
    domain_um: float
    n_rows: int                   # rows of cells per tile (even)
    n_slots: int                  # cell slots per row
    pitches: list                 # snapped nTSV pitches (um), one per nominal pitch
    grid_pitch: float
    bump_pitch: float
    report: list = field(default_factory=list)   # what was snapped / checked

    def summary(self):
        return "\n".join(self.report)


def check_grid(cfg, row_h, cpp, slot_w):
    """Return Derived.  Snaps when cfg.grid.snap is true, raises ValueError otherwise."""
    snap = bool(cfg.grid.snap)
    rep, errs = [], []
    n = int(cfg.domain.n_tiles)
    t_nom = cfg.domain.size_um / n
    h2, s, c = 2 * _nm(row_h), _nm(slot_w), _nm(cpp)
    if s % c:
        errs.append(f"cell width {slot_w} um is not a multiple of the CPP {cpp} um")
    unit = _lcm(h2, s)                                # tile must be a multiple of 2 rows and of the slot
    t_q = max(1, round(_nm(t_nom) / unit)) * unit
    if t_q != _nm(t_nom):
        msg = f"tile {t_nom:.4f} um is not a multiple of lcm(2 x row {row_h}, slot {slot_w}) = {unit * NM:.4f} um"
        (rep if snap else errs).append(("snapped: " if snap else "") + msg + (f" -> {t_q * NM:.4f} um" if snap else ""))
    tile = t_q * NM
    n_slots, n_rows = t_q // s, t_q // (h2 // 2)
    # nTSV pitches: whole number of slots that divides n_slots
    divs = _divisors(n_slots)
    pitches = []
    for p in cfg.ntsv.pitches_um:
        k = _nm(p) / s
        best = min(divs, key=lambda d: (abs(d - k), d))
        if abs(best * s - _nm(p)) > 0:
            msg = f"nTSV pitch {p} um is not a whole number of slots dividing the tile ({n_slots} slots)"
            (rep if snap else errs).append(("snapped: " + msg + f" -> {best * s * NM:.4f} um ({best} slots)") if snap else msg)
        pitches.append(best * s * NM)
    # global grid and bump pitch: tile = 2 * m * pitch
    def _half_div(p, what):
        m = max(1, round(tile / (2 * p)))
        q = tile / (2 * m)
        if abs(q - p) > 1e-9:
            msg = f"{what} {p} um does not give tile = 2 m x pitch"
            (rep if snap else errs).append(("snapped: " + msg + f" -> {q:.4f} um") if snap else msg)
        return q
    gp = _half_div(cfg.global_grid.pitch_um, "global grid pitch")
    bp = _half_div(cfg.package.bump_pitch_um, "bump pitch")
    if errs:
        raise ValueError("grid check failed (set grid.snap = true to snap):\n  " + "\n  ".join(errs))
    rep.insert(0, f"tile {tile:.4f} um = {n_rows} rows x {row_h} um = {n_slots} slots x {slot_w} um "
                  f"({n_slots * round(slot_w / cpp)} CPP); domain {n} x {n} tiles = {n * tile:.3f} um")
    rep.append("nTSV pitches (um): " + ", ".join(f"{p:.4f}" for p in pitches) +
               f"; global grid pitch {gp:.4f} um; bump pitch {bp:.4f} um")
    return Derived(row_h, cpp, slot_w, tile, n, n * tile, n_rows, n_slots, pitches, gp, bp, rep)
