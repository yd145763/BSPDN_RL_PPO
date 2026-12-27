"""
powermap.py -- the power map (W per tile), how it becomes cell demand and cell current, and the current waveforms.

  demand     N_req = P_tile / P_cell(alpha_nominal)       cells the tile's logic needs (one cell type everywhere)
  current    I_tile = P_tile / VDD, spread uniformly over the N_fit cells the template leaves after KOZ:
             I_cell = I_tile / N_fit  (unused sites are assumed to hold fillers / decaps with no current)
  waveform   shape(t), mean 1 over a fully active clock cycle:
             "spread"  : events spread uniformly over [window0, window1] x T_clk, ramps of one event width
             "aligned" : every event right after the clock edge, a triangle of one event width (worst case)
  scenario   dynamic: hot tiles (P > hot_threshold x max) run at idle_fraction until t_step, then at full power.
"""
from __future__ import annotations
import os
import numpy as np


def synthetic_map(cfg, der):
    """W per tile, shape (n, n), row 0 at the bottom (y), column 0 at the left (x)."""
    pm = cfg.power_map
    n = der.n_tiles
    c = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(c, c)
    d = np.full((n, n), pm.background_W_mm2)
    for hs in pm.hotspots:
        d += hs.peak * np.exp(-((X - hs.x) ** 2 + (Y - hs.y) ** 2) / (2 * hs.sigma ** 2))
    area_mm2 = (der.tile_um * 1e-3) ** 2
    return d * area_mm2


def load_power_map(cfg, der):
    pm = cfg.power_map
    if pm.kind == "file":
        a = np.load(os.path.join(cfg._dir, pm.file))
        if a.shape[-2:] != (der.n_tiles, der.n_tiles):
            raise ValueError(f"power map shape {a.shape} does not match {der.n_tiles} x {der.n_tiles} tiles")
        return a
    return synthetic_map(cfg, der)


def cell_shape(cfg, pdk, t):
    """Per-cell current shape s(t) with mean 1 over a cycle."""
    A = cfg.activity
    T = 1e-9 / A.clock_ghz
    tp = pdk.t_pulse
    ph = np.mod(t, T)
    if A.waveform == "aligned":
        t0 = A.window[0] * T + pdk.t_delay - tp / 2
        x = (ph - t0) / tp
        s = np.clip(1 - np.abs(2 * x - 1), 0, None)          # triangle of base tp, peak 1, area tp/2
        return s * T / (tp / 2)
    a, b = A.window[0] * T, A.window[1] * T                  # trapezoid: ramps of tp at both ends
    s = np.clip(np.minimum((ph - a) / tp + 0.5, (b - ph) / tp + 0.5), 0, 1)
    return s * T / (b - a)


def scenario_waves(cfg, pdk, t):
    """Two normalized waveforms (mean ~1 at full activity): 'run' for steady tiles, 'step' for the hot tiles."""
    pm = cfg.power_map
    base = cell_shape(cfg, pdk, t)
    step = np.where(t < pm.t_step_ns * 1e-9, pm.idle_fraction, 1.0)
    return {"run": base, "step": base * step}


def hot_mask(cfg, P):
    return P >= cfg.power_map.hot_threshold * P.max()
