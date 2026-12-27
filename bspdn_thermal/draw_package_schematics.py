"""
Cross-section schematics of the BSPDN logic + memory package, lidded and lidless.
Both have a heat sink on top. Drawing is NOT to scale (layers span 0.1 um to 2 mm).

Outputs (next to this script, in figs/):
    package_lidded.png, package_lidless.png, package_side_by_side.png

Source tags used in labels:
  [P]   Xie, Lyu, Wei (Purdue), ITherm 2024
  [LF]  Lau & Fan, Hybrid Bonding ... (2025), Ch. 4
  [LC]  Lau & Chiang (2026): CoWoS Fig. 2.150, Table 2.4
  [L]   Lau textbook lidless example (TIM k = 1 at 50 um BLT)
  [SH]  Swaminathan & Han, Design and Modeling for 3D ICs and Interposers, Table 5.1
  [I]   Oprins et al. (imec), "Package level thermal analysis of BS-PDN", ITherm 2022
  [cfg] project config (bspdn_tiles/config.toml)
  est.  estimated, not from the references
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

C = dict(  # material colours
    pcb="#7a9a6a", sub="#b8c98a", uf="#e8d9b0", cu="#d98c3f", si="#c9d3e0",
    beol="#bfe0c8", feol="#e8857a", mfeol="#cdb8de", bond="#e0a86a",
    tim="#f2b8cf", lid="#c98a4b", sink="#9aa4ad", ivr="#6f8fb8", edge="#333333",
)
SRC_NOTE = ("Sources: [P] Xie, Lyu, Wei, ITherm 2024  |  [LF] Lau & Fan 2025, Ch. 4  |  "
            "[LC] Lau & Chiang 2026 (Fig. 2.150, Tab. 2.4)  |  [L] Lau lidless example\n"
            "[SH] Swaminathan & Han, Tab. 5.1  |  [I] Oprins et al. (imec), ITherm 2022  |  "
            "[cfg] project config  |  est. = estimated, not in the refs.   Not to scale.")

# ---------------------------------------------------------------------------
# Layer table, bottom to top: (key, display height, x0, x1, colour, name, thickness, k)
# x-extent is in drawing units (package spans 0..60).
# ---------------------------------------------------------------------------
DIE = (19, 41)
COMMON = [
    ("sub",   6.0, 3, 57, C["sub"],  "Organic substrate",          "500 µm [P]",           "k ≈ 1 (est.; laminate + Cu planes)"),
    ("c4",    3.0, 12, 48, C["uf"],  "C4 bumps + underfill",       "50 µm [P]",            "bump 60 / UF 4.3 [SH]"),
    ("int",   5.0, 12, 48, C["si"],  "Si interposer (with IVR)",   "100 µm [P]",           "Si 110 [SH]"),
    ("ibeol", 1.6, 12, 48, C["beol"],"Interposer BEOL",            "10 µm [P]",            "k ≈ 1.4–3 (SiO₂ 1.4 [I]; +Cu est.)"),
    ("ub",    2.4, 17, 43, C["uf"],  "Microbumps + underfill",     "15 µm [P]",            "bump 60 / UF 4.3 [SH] (assumed)"),
    ("bsm",   1.6, *DIE, C["cu"],    "Backside metal (BSM)",       "≈ 0.5 µm (est.; cf. [I])", "Cu lines in SiO₂ 1.4 [I]"),
    ("tsi",   1.6, *DIE, C["si"],    "Thinned Si + Mo slit nTSVs", "0.30 µm [cfg] (slit depth)",    "k ≈ ½ k_bulk (size effect) [I]"),
    ("feol",  1.6, *DIE, C["feol"],  "Logic FEOL (cells) + BPR",   "≈ 0.1 µm (est.)",      "Si/Ru, size-reduced (est.)  HEAT SOURCE"),
    ("lbeol", 2.4, *DIE, C["beol"],  "Logic BEOL",                 "10 µm [P]",            "k ≈ 1.4–3 (est.)"),
    ("hb",    1.2, *DIE, C["bond"],  "Cu hybrid bonding",          "≈ 1 µm (est.)",        "R_rel = 1× (SoIC) [LC Tab. 2.4]"),
    ("mbeol", 2.4, *DIE, C["beol"],  "Memory BEOL",                "≈ 10 µm (est., = logic)", "k ≈ 1.4–3 (est.)"),
    ("mfeol", 1.4, *DIE, C["mfeol"], "Memory FEOL (P = 0 for now)", "≈ 0.1 µm (est.)",     "Si, size-reduced (est.)"),
    ("msi",   5.0, *DIE, C["si"],    "Memory Si (die top)",        "≈ 100 µm (est.)",      "Si 110 [SH]"),
]
LIDDED_TOP = [
    ("tim1",  1.6, *DIE, C["tim"],   "TIM1",                       "≈ 50 µm (est.)",       "k ≥ 3.5 [LF]"),
    ("lid",   3.4, 4, 56, C["lid"],  "Cu lid",                     "2 mm [LF], [LC]",      "Cu ≈ 400 [SH]"),
    ("tim2",  1.6, 4, 56, C["tim"],  "TIM2",                       "100 µm [LC]",          "3.7 [LC]"),
]
LIDLESS_TOP = [
    ("tim",   1.6, *DIE, C["tim"],   "TIM",                        "50 µm [L]",            "1 [L]  (alt. 0.2 mm / 2.4 [SH])"),
]
SINK_BASE_H, FIN_H = 3.4, 9.0


def stack(top):
    """Return list of layers with y0/y1 filled in, plus PCB height."""
    y = 3.0  # PCB occupies 0..3
    out = []
    for key, h, x0, x1, col, name, t, k in COMMON + top:
        out.append(dict(key=key, y0=y, y1=y + h, x0=x0, x1=x1, col=col, name=name, t=t, k=k))
        y += h
    return out, y


def details(ax, L):
    """Bumps, TSVs, BPRs, IVR, bond pads."""
    by = {l["key"]: l for l in L}
    c4, ub, tsi, feol, hb, it = by["c4"], by["ub"], by["tsi"], by["feol"], by["hb"], by["int"]
    for x in [13.5 + 3.0 * i for i in range(12)]:
        ax.add_patch(Ellipse((x + 0.6, (c4["y0"] + c4["y1"]) / 2), 1.8, 0.8 * (c4["y1"] - c4["y0"]), fc=C["cu"], ec=C["edge"], lw=0.5, zorder=3))
    for x in [18 + 1.5 * i for i in range(16)]:
        ax.add_patch(Ellipse((x + 0.3, (ub["y0"] + ub["y1"]) / 2), 0.9, 0.8 * (ub["y1"] - ub["y0"]), fc=C["cu"], ec=C["edge"], lw=0.4, zorder=3))
    for x in [20 + 1.6 * i for i in range(13)]:   # nTSVs through thinned Si
        ax.add_patch(Rectangle((x, tsi["y0"]), 0.35, tsi["y1"] - tsi["y0"], fc=C["cu"], ec="none", zorder=3))
    for x in [19.8 + 1.6 * i for i in range(13)]:  # BPR at base of FEOL
        ax.add_patch(Rectangle((x, feol["y0"]), 0.8, 0.45, fc="#5a3d2b", ec="none", zorder=3))
    for x in [19.6 + 1.0 * i for i in range(21)]:  # hybrid-bond Cu pads
        ax.add_patch(Rectangle((x, hb["y0"] + 0.25), 0.55, hb["y1"] - hb["y0"] - 0.5, fc=C["cu"], ec="none", zorder=3))
    for x0 in (15, 33):                           # IVR blocks in interposer
        ax.add_patch(Rectangle((x0, it["y0"] + 1.2), 8, it["y1"] - it["y0"] - 2.4, fc=C["ivr"], ec=C["edge"], lw=0.5, zorder=3))
        ax.text(x0 + 4, (it["y0"] + it["y1"]) / 2, "IVR", ha="center", va="center", fontsize=7, color="white", weight="bold", zorder=4)


def place_labels(ys, lo, hi, gap):
    ys = list(ys)
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    if ys[-1] > hi:
        ys[-1] = hi
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
    return ys


def draw(ax, lidded):
    L, ytop = stack(LIDDED_TOP if lidded else LIDLESS_TOP)
    by = {l["key"]: l for l in L}

    # PCB / board boundary
    ax.add_patch(Rectangle((0, 0), 60, 3, fc=C["pcb"], ec=C["edge"], lw=0.8))
    ax.text(30, 1.5, "PCB / board", ha="center", va="center", fontsize=8, color="white", weight="bold")

    for l in L:
        ax.add_patch(Rectangle((l["x0"], l["y0"]), l["x1"] - l["x0"], l["y1"] - l["y0"],
                               fc=l["col"], ec=C["edge"], lw=0.6, zorder=2 if l["key"] != "lid" else 1))
    details(ax, L)

    if lidded:  # lid legs down to the substrate, with adhesive
        lid, sub = by["lid"], by["sub"]
        for x0 in (4, 53):
            ax.add_patch(Rectangle((x0, sub["y1"] + 0.6), 3, lid["y0"] - sub["y1"] - 0.6, fc=C["lid"], ec=C["edge"], lw=0.6))
            ax.add_patch(Rectangle((x0, sub["y1"]), 3, 0.6, fc="#555555", ec="none"))
        ax.text(2.6, (sub["y1"] + lid["y0"]) / 2, "lid legs + adhesive (minor path, est.)", fontsize=6.5, rotation=90,
                ha="center", va="center", color="#444")

    # heat sink
    sx0, sx1 = (1, 59)
    ax.add_patch(Rectangle((sx0, ytop), sx1 - sx0, SINK_BASE_H, fc=C["sink"], ec=C["edge"], lw=0.8))
    for i in range(15):
        ax.add_patch(Rectangle((sx0 + 0.6 + i * 3.9, ytop + SINK_BASE_H), 1.6, FIN_H, fc=C["sink"], ec=C["edge"], lw=0.6))
    sink = dict(y0=ytop, y1=ytop + SINK_BASE_H, x1=sx1, name="Heat sink / cold plate",
                t="—", k="R_ca ≈ 0.3 K/W, or fixed T [LF], [LC]" + ("" if lidded else " (same, for comparison)"))
    ax.text(30, ytop + SINK_BASE_H + FIN_H + 1.6, "ambient / coolant", ha="center", fontsize=8, style="italic")

    # ---------------- labels ----------------
    rows = [dict(y=(l["y0"] + l["y1"]) / 2, x=l["x1"], **{k: l[k] for k in ("name", "t", "k")}) for l in L]
    rows.append(dict(y=(sink["y0"] + sink["y1"]) / 2, x=sx1, name=sink["name"], t=sink["t"], k=sink["k"]))
    rows.insert(0, dict(y=1.5, x=60, name="Board boundary", t="—", k="h = 10 W/m²K [L], or R_ext = 20 K/W [P]"))
    ylab = place_labels([r["y"] for r in rows], 0.8, ytop + SINK_BASE_H + 4, 2.45)
    XN, XT, XK = 67, 96, 113
    hy = ylab[-1] + 2.6
    for x, s in ((XN, "Layer"), (XT, "Thickness"), (XK, "k (W/m·K) / other")):
        ax.text(x, hy, s, fontsize=8.5, weight="bold", va="center")
    for r, yl in zip(rows, ylab):
        ax.plot([r["x"], 63.5, 66], [r["y"], r["y"], yl], color="#888", lw=0.5, zorder=0)
        hot = "HEAT SOURCE" in r["k"]
        ax.text(XN, yl, r["name"], fontsize=7.8, va="center", weight="bold" if hot else "normal",
                color="#b22222" if hot else "black")
        ax.text(XT, yl, r["t"], fontsize=7.8, va="center")
        ax.text(XK, yl, r["k"].replace("  HEAT SOURCE", ""), fontsize=7.8, va="center")

    # ---------------- heat paths ----------------
    feol = by["feol"]
    yf = (feol["y0"] + feol["y1"]) / 2
    fin_top = ytop + SINK_BASE_H + FIN_H
    ax.arrow(25, yf, 0, fin_top + 1.0 - yf, width=1.3, head_width=3.6, head_length=1.6, length_includes_head=True,
             fc="#d62728", ec="#8b0000", lw=0.6, alpha=0.85, zorder=5)
    ax.arrow(35, yf, 0, -3.4 - yf, width=0.9, head_width=2.8, head_length=1.4, length_includes_head=True,
             fc="#ff9f40", ec="#a0522d", lw=0.6, alpha=0.9, zorder=5)
    ax.text(18, by["mbeol"]["y1"] + 0.6, "main path up\nto sink\n(> 90 % in HPC [I])", fontsize=7.5, color="#8b0000",
            weight="bold", ha="right", va="bottom", zorder=6)
    ax.text(36.8, -2.6, "secondary path down to board", fontsize=7.5, color="#a0522d", weight="bold", va="center")
    if lidded:  # lateral spreading in the lid
        lid = by["lid"]; yl = (lid["y0"] + lid["y1"]) / 2
        for xe in (8, 52):
            ax.add_patch(FancyArrowPatch((25 if xe < 30 else 35, yl), (xe, yl), arrowstyle="-|>,head_width=3,head_length=5",
                                         color="#8b0000", lw=1.2, zorder=5))
        ax.text(45.5, yl + 0.95, "lateral spreading", fontsize=6.5, color="#8b0000", ha="center")

    ax.set_xlim(-1, 150)
    y_hi = stack(LIDDED_TOP)[1] + SINK_BASE_H + FIN_H + 3.5   # same frame for both variants
    ax.set_ylim(-4.5, max(hy + 2.5, y_hi))
    ax.set_aspect("auto"); ax.axis("off")
    ax.set_title(("Lidded" if lidded else "Lidless") + " package with heat sink  (BSPDN logic + hybrid-bonded memory)",
                 fontsize=12, weight="bold", loc="left")


def save_single(lidded, name):
    fig, ax = plt.subplots(figsize=(14, 9.5))
    draw(ax, lidded)
    fig.text(0.01, 0.01, SRC_NOTE, fontsize=7, color="#444", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(FIGS, name), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    save_single(True, "package_lidded.png")
    save_single(False, "package_lidless.png")
    fig, axs = plt.subplots(1, 2, figsize=(26, 10.5))
    draw(axs[0], True); draw(axs[1], False)
    fig.text(0.01, 0.01, SRC_NOTE, fontsize=8, color="#444", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(FIGS, "package_side_by_side.png"), dpi=160)
    plt.close(fig)
    print("saved to", FIGS)
