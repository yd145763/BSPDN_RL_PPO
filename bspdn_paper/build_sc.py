"""figures_single_column.pptx: one figure per slide, slide = one IEEE column (3.5 in) wide, everything at print size."""
import sys, json, os, copy
sys.path.insert(0, os.path.dirname(__file__))
from pptx import Presentation
from pptx.util import Emu, Pt, Inches
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from PIL import Image
from scale_lib import scale_slide

SRC, OUT, FIGS, NUM = sys.argv[1], sys.argv[2], sys.argv[3], json.load(open(sys.argv[4]))
COL_W, SLIDE_H = 3.5, 7.0
F = 8.0            # base font (pt) of the redrawn schematics
p = Presentation(SRC)
NAVY = RGBColor(0x0F, 0x22, 0x3A); BLUE = RGBColor(0x00, 0x70, 0xC0); GREEN = RGBColor(0x00, 0xB0, 0x50)
INK = RGBColor(0, 0, 0); GREY = RGBColor(0x8C, 0x8C, 0x8C); RED = RGBColor(0xC6, 0x28, 0x28); ORANGE = RGBColor(0xF4, 0x72, 0x30)
FONT = "Arial"

def box(s, x, y, w, h, text="", fill=None, line=NAVY, lw=0.75, size=F, bold=False, color=INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        align=PP_ALIGN.CENTER, italic=False, dash=False, anchor=MSO_ANCHOR.MIDDLE):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: sh.adjustments[0] = 0.08
    if fill is None: sh.fill.background()
    else: sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None: sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(lw)
        if dash: sh.line.dash_style = 4
    sh.shadow.inherit = False
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    for i, ln in enumerate(text.split("\n") if text else []):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        r = para.add_run(); r.text = ln
        r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic; r.font.color.rgb = color; r.font.name = FONT
    return sh

def text(s, x, y, w, h, t, size=F, bold=False, color=INK, align=PP_ALIGN.LEFT, italic=False, anchor=MSO_ANCHOR.MIDDLE):
    return box(s, x, y, w, h, t, fill=None, line=None, size=size, bold=bold, color=color, shape=MSO_SHAPE.RECTANGLE,
               align=align, italic=italic, anchor=anchor)

def arrow(s, x1, y1, x2, y2, color=NAVY, lw=1.0, head=True, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(lw)
    if dash: c.line.dash_style = 4
    if head:
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "sm", "len": "sm"}))
    return c

def circle(s, x, y, d, fill, line=NAVY):
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - d / 2), Inches(y - d / 2), Inches(d), Inches(d))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.color.rgb = line; sh.line.width = Pt(0.6); sh.shadow.inherit = False


def _border(cell, color="FFFFFF", w=12700):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in tcPr.findall(qn(tag)): tcPr.remove(old)
        ln = tcPr.makeelement(qn(tag), {"w": str(w), "cap": "flat", "cmpd": "sng", "algn": "ctr"})
        sf = ln.makeelement(qn("a:solidFill"), {}); c = sf.makeelement(qn("a:srgbClr"), {"val": color}); sf.append(c); ln.append(sf)
        ln.append(ln.makeelement(qn("a:prstDash"), {"val": "solid"}))
        tcPr.append(ln)

def grid_table(s, x, y, w, rows, label_w, ncols, label_fill, cell_fill, span_fill=None, size=F - 1, row_h=0.17, name="table"):
    """rows: (label, [items]) -> label cell + items spread over ncols merged grid columns;
       (None, text) -> one cell across the whole row.  Returns the bottom y."""
    gf = s.shapes.add_table(len(rows), ncols + 1, Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    gf.name = name
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for k in ("firstRow", "bandRow"): tblPr.set(k, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None: sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # "No Style, Table Grid"
    tbl.columns[0].width = Inches(label_w)
    for j in range(1, ncols + 1): tbl.columns[j].width = Emu(int(Inches(w - label_w) / ncols))
    def put(cell, t, bold=False, fill=None, align=PP_ALIGN.CENTER, italic=False):
        cell.fill.solid(); cell.fill.fore_color.rgb = fill
        cell.margin_left = cell.margin_right = Inches(0.02); cell.margin_top = cell.margin_bottom = Inches(0.01)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame; tf.word_wrap = True
        para = tf.paragraphs[0]; para.alignment = align
        for r in list(para.runs): r._r.getparent().remove(r._r)
        r = para.add_run(); r.text = t
        r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic; r.font.name = FONT; r.font.color.rgb = INK
        _border(cell)
    cw = (w - label_w) / ncols
    def lines(t, width):                                   # rough line count of t at `size` pt in `width` in
        cap = max((width - 0.04) / (size * 0.0068), 1)
        out, cur = 1, 0
        for word in t.split():
            if cur and cur + 1 + len(word) > cap: out += 1; cur = len(word)
            else: cur += (1 if cur else 0) + len(word)
        return out
    hs = []
    for lab, items in rows:
        if lab is None: k = lines(items, w)
        else:
            n = len(items); edges = [round(q * ncols / n) for q in range(n + 1)]
            k = max([lines(lab, label_w)] + [lines(it, cw * (edges[q + 1] - edges[q])) for q, it in enumerate(items)])
        hs.append(row_h + (k - 1) * size * 1.2 / 72)
    for i, (lab, items) in enumerate(rows):
        tbl.rows[i].height = Inches(hs[i])
        if lab is None:
            c0 = tbl.cell(i, 0); c0.merge(tbl.cell(i, ncols)); put(c0, items, fill=span_fill or label_fill, italic=True)
            continue
        put(tbl.cell(i, 0), lab, bold=True, fill=label_fill, align=PP_ALIGN.LEFT)
        n = len(items); edges = [round(k * ncols / n) for k in range(n + 1)]
        for k, it in enumerate(items):
            a, b_ = edges[k] + 1, edges[k + 1]
            c = tbl.cell(i, a)
            if b_ > a: c.merge(tbl.cell(i, b_))
            put(c, it, fill=cell_fill)
    gf.height = Inches(sum(hs))
    return y + sum(hs)

def clear(s):
    for sh in list(s.shapes): sh._element.getparent().remove(sh._element)

def title_of(s):
    return s.shapes.title.text.strip() if s.shapes.title is not None else ""

slides = list(p.slides)
def find(title, pred=lambda s: True, k=0):
    hits = [s for s in slides if title_of(s) == title and pred(s)]
    return hits[k]
has_pic = lambda s: any(sh.shape_type == 13 for sh in s.shapes)
many = lambda s: len(s.shapes) > 20

plan = [  # (slide, kind, arg, name)
    (find("Fig. 0"), "scale", dict(font_floor=6.5, nowrap=True), "Fig. 0"),
    (find("Fig. 1"), "flow", None, "Fig. 1"),
    (find("Fig. 2"), "scale", dict(font_floor=7.0), "Fig. 2"),
    (find("Fig. 4", has_pic), "png", ["fig4_static_pitch", "fig4_static_slit", "fig4_static_bsm", "fig4_dynamic_pitch", "fig4_dynamic_slit", "fig4_dynamic_bsm"], "Fig. 4"),
    (find("Fig. 5 (IR maps)"), "png", ["fig5_static_lowcost", "fig5_static_highcost", "fig5_dynamic_lowcost", "fig5_dynamic_highcost"], "Fig. 5 (IR maps)"),
    (find("Fig. 5", many), "stack", None, "Fig. 5 (thermal stack)"),
    (find("Fig. 6", has_pic), "png", ["fig6_tilemap", "fig6_vertical_profile", "fig6_package_xsec", "fig6_die_xsec"], "Fig. 6"),
    (p.slides.add_slide(find("Fig. 4", has_pic).slide_layout), "png",
     ["fig_et_temperature_vs_iteration", "fig_et_ir_vs_iteration", "fig_et_power_vs_iteration",
      "fig_et_change_T", "fig_et_change_IR"],
     "Electro-thermal iterations (curves, change maps)"),
    (p.slides.add_slide(find("Fig. 4", has_pic).slide_layout), "png",
     ["fig_et_iter0_T", "fig_et_iter1_T", "fig_et_iter2_T", "fig_et_iter3_T", "fig_et_colorbar_T",
      "fig_et_iter0_IR", "fig_et_iter1_IR", "fig_et_iter2_IR", "fig_et_iter3_IR", "fig_et_colorbar_IR"],
     "Electro-thermal iterations (maps)"),
    (find("Fig. 7", many), "rl", None, "Fig. 7"),
    (find("Fig. 8", has_pic), "png", ["fig8_legend_training", "fig8_reward_vs_step", "fig8_ir_vs_step", "fig8_ir_within_episode", "fig8_cost_within_episode", "fig8_legend_checkpoints"], "Fig. 8"),
    (find("Fig. 9", has_pic), "png", ["fig9_unseen_static", "fig9_unseen_cost", "fig9_unseen_dT", "fig9_unseen_ntsv", "fig9_unseen_dynamic"], "Fig. 9"),
    (find("New Fig. (between 9 and 10): one episode, step by step"), "png", ["fig_episode_power_map", "fig_episode_legend", "fig_episode_step0_ir", "fig_episode_step0_design", "fig_episode_step1_ir", "fig_episode_step1_design", "fig_episode_step3_ir", "fig_episode_step3_design", "fig_episode_colorbar"], "New Fig. (episode)"),
    (find("Fig. 10", has_pic), "png", ["fig10_repeat_static", "fig10_repeat_dynamic"], "Fig. 10"),
    (find("Appendix Fig. 1", has_pic), "png", ["appfig1_static_parity", "appfig1_static_error", "appfig1_dynamic_parity", "appfig1_dynamic_error"], "Appendix Fig. 1"),
    (find("Appendix Fig. 2", has_pic), "png", ["appfig2_parity", "appfig2_error"], "Appendix Fig. 2"),
]
keep = {id(s) for s, *_ in plan}

def build_rl(s):
    W = COL_W; x0 = 0.05; w = W - 0.1; y = 0.05
    global BANDS; BANDS = []; b0 = y
    xl = x0 + 0.2; wl = w - 0.2                      # tables and boxes; the left 0.2 in carries the next-state loop
    BLUE_L, BLUE_C = RGBColor(0xC9, 0xDD, 0xF4), RGBColor(0xEA, 0xF2, 0xFB)
    ORG_L, ORG_C = RGBColor(0xF9, 0xC9, 0xAC), RGBColor(0xFD, 0xE3, 0xD3)
    text(s, x0, y, w, 0.2, f"State (per tile, {NUM['n_obs']} features)", bold=True, size=F + 1, align=PP_ALIGN.CENTER); y += 0.21
    state = [("Power (5)", ["own", "4-neighbour", "3×3", "die mean", "die peak"]),
             ("Cells (3)", ["demand", "best utilisation", "no-fit flag"]),
             ("Position (2)", ["edge distance", "package"]),
             ("Last IR (3)", ["own", "4-neighbour", "die worst"]),
             ("Last ΔT (2)", ["own", "die worst"]),
             ("Design (29)", ["pitch", "slit", "keep-out", "BSM", "cells lost", "one-hot (24)"]),
             ("Episode (1)", ["step"])]
    y_state0 = y
    y = grid_table(s, xl, y, wl, state, 0.72, 30, BLUE_L, BLUE_C, name="State table")
    y_state_mid = (y_state0 + y) / 2; BANDS.append((b0, y, "State"))
    arrow(s, W / 2, y + 0.02, W / 2, y + 0.16, color=BLUE, lw=1.5); y += 0.16
    b0 = y
    text(s, x0, y, w, 0.2, "Shared policy network (PPO)", bold=True, size=F + 1, align=PP_ALIGN.CENTER); y += 0.2
    fr_y = y; fr_h = 1.12
    box(s, xl, fr_y, wl, fr_h, "", line=NAVY, dash=True, lw=0.75)
    nx = [0.75, 1.45, 2.15, 2.85]; ny = {0: 4, 1: 5, 2: 5, 3: 3}
    pos = {L: [(xx, fr_y + 0.07 + 0.7 * (k + 0.5) / ny[L]) for k in range(ny[L])] for L, xx in enumerate(nx)}
    for L in range(3):
        for (a, b_) in pos[L]:
            for (c, d) in pos[L + 1]:
                arrow(s, a, b_, c, d, color=RGBColor(0xB0, 0xB8, 0xC4), lw=0.4, head=False)
    cols = {0: BLUE_C, 1: RGBColor(0xD9, 0xD9, 0xD9), 2: RGBColor(0xD9, 0xD9, 0xD9), 3: ORG_C}
    for L in pos:
        for (a, b_) in pos[L]: circle(s, a, b_, 0.11, cols[L])
    for xx, t in zip(nx, [f"input {NUM['n_obs']}", "64, tanh", "64, tanh", "24, masked\nsoftmax"]):
        text(s, xx - 0.36, fr_y + 0.78, 0.72, 0.3, t, size=F - 1.5, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)
    y = fr_y + fr_h + 0.02
    text(s, xl, y, wl, 0.17, "Critic: same input → 64 → 64 → V(s), for the PPO update", size=F - 1.5,
         italic=True, color=GREY, align=PP_ALIGN.CENTER); y += 0.19; BANDS.append((b0, y, "Policy network"))
    arrow(s, W / 2, y, W / 2, y + 0.14, color=BLUE, lw=1.5); y += 0.14
    b0 = y
    text(s, x0, y, w, 0.2, "Action (per tile): 1 of 24 options", bold=True, size=F + 1, align=PP_ALIGN.CENTER); y += 0.21
    action = [("nTSV pitch", ["6.3 µm", "12.6 µm", "25.2 µm"]),
              ("Mo slit", ["420 nm", "840 nm"]),
              ("Keep-out", ["standard", "slit-first"]),
              ("BSM strap", ["0.224 µm", "0.448 µm"]),
              (None, "3 × 2 × 2 × 2 = 24; options with utilisation > 0.88 are masked")]
    y = grid_table(s, xl, y, wl, action, 0.72, 6, ORG_L, ORG_C, span_fill=RGBColor(0xFF, 0xF3, 0xEC), name="Action table"); BANDS.append((b0, y, "Action"))
    arrow(s, W / 2, y + 0.02, W / 2, y + 0.16, color=BLUE, lw=1.5); y += 0.16
    b0 = y
    box(s, xl, y, wl, 0.34, "Environment: 10×10 die, leakage(T) → static IR solve\n→ R(T) → ΔT = G·P", size=F - 1)
    y += 0.34
    arrow(s, W / 2, y, W / 2, y + 0.14, color=GREEN, lw=1.5); y += 0.14
    box(s, xl, y, wl, 0.34, "Reward (per tile) = −[design cost + IR penalty\n+ ΔT penalty + cell-fit penalty]",
        fill=RGBColor(0xE6, 0xF4, 0xEA), size=F - 1)
    yr = y + 0.17
    arrow(s, xl, yr, x0 + 0.06, yr, color=GREEN, lw=1.5, head=False)
    arrow(s, x0 + 0.06, yr, x0 + 0.06, y_state_mid, color=GREEN, lw=1.5, head=False)
    arrow(s, x0 + 0.06, y_state_mid, xl, y_state_mid, color=GREEN, lw=1.5)
    y += 0.36
    text(s, xl, y, wl, 0.17, f"next state ↺; {NUM['steps']} steps per episode; PPO update every {NUM['eps']} episodes",
         size=F - 1.5, italic=True, color=GREY, align=PP_ALIGN.CENTER)
    BANDS.append((b0, y + 0.2, "Environment and reward"))
    group_bands(s, BANDS, xl)
    return y + 0.2

def group_bands(s, bands, xl):
    for y0, y1, nm in bands:
        mem = [sh for sh in s.shapes if sh.top >= Inches(y0 - 0.01) and sh.top + sh.height <= Inches(y1 + 0.01)
               and not (sh.shape_type == 9 and sh.left < Inches(xl - 0.01)) and sh.shape_type != 6]
        if len(mem) < 2: continue
        g = s.shapes.add_group_shape(); g.name = nm
        for sh in mem: g._element.append(sh._element)
        g._element.recalculate_extents()

def build_stack(s):
    LAY = [("Heat sink (Al) + cold plate", 0.42, RGBColor(0x8E, 0x9A, 0xA6), 6.2),
           ("TIM (k 3.5 W/mK)", 0.18, RGBColor(0xF2, 0xA6, 0xC4), 3.0),
           ("Memory Si (die top)", 0.42, RGBColor(0xC9, 0xD3, 0xDE), 3.0),
           ("Memory FEOL + BEOL", 0.22, RGBColor(0xC7, 0xB8, 0xE6), 3.0),
           ("Cu hybrid bonding", 0.10, RGBColor(0xE0, 0x9F, 0x3E), 3.0),
           ("Logic BEOL", 0.22, RGBColor(0xBF, 0xE3, 0xC6), 3.0),
           ("Logic FEOL + BPR (heat)", 0.16, RGBColor(0xEF, 0x6C, 0x5A), 3.0),
           ("Thinned Si + nTSV", 0.16, RGBColor(0xF6, 0xB9, 0x9E), 3.0),
           ("Backside metal (BSM)", 0.12, RGBColor(0xE6, 0x7E, 0x22), 3.0),
           ("Micro-bumps + underfill", 0.16, RGBColor(0xF3, 0xD9, 0xA7), 3.2),
           ("Interposer BEOL", 0.10, RGBColor(0xBF, 0xE3, 0xC6), 4.0),
           ("Si interposer (with IVR)", 0.42, RGBColor(0xC9, 0xD3, 0xDE), 4.0),
           ("C4 bumps + underfill", 0.18, RGBColor(0xF3, 0xD9, 0xA7), 4.0),
           ("Organic substrate", 0.42, RGBColor(0xB8, 0xC9, 0x8A), 5.0),
           ("PCB / board (h = 10 W/m²K)", 0.24, RGBColor(0x6E, 0x8B, 0x5E), 6.2)]
    SX, SY = 0.27, 0.75                       # horizontal / vertical scale of the original drawing
    cx = 0.95; y = 0.42
    up = NUM["up_pct"]
    text(s, 0.0, 0.02, COL_W, 0.17, f"FEOL max {NUM['T_max']:.1f} °C, mean {NUM['T_mean']:.1f} °C (ambient 25 °C)", size=F - 0.5, bold=True, align=PP_ALIGN.CENTER)
    for k in range(13):
        fx = cx - 3.0 * SX + k * 0.49 * SX
        sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(fx), Inches(y), Inches(0.14 * SX), Inches(0.3))
        sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(0x8E, 0x9A, 0xA6); sh.line.color.rgb = NAVY; sh.line.width = Pt(0.4); sh.shadow.inherit = False
    y += 0.3
    mid = {}
    for name, h, col, w in LAY:
        h *= SY; w *= SX
        box(s, cx - w / 2, y, w, h, "", fill=col, line=NAVY, lw=0.4, shape=MSO_SHAPE.RECTANGLE)
        if "Micro" in name or "C4" in name:
            n = 9 if "Micro" in name else 7; d = h * 0.8
            for k in range(n):
                ox = cx - w / 2 + (k + 0.5) * w / n
                o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(ox - d * 0.6), Inches(y + h * 0.1), Inches(d * 1.2), Inches(d))
                o.fill.solid(); o.fill.fore_color.rgb = RGBColor(0xD4, 0x8A, 0x2E); o.line.fill.background(); o.shadow.inherit = False
        if "nTSV" in name:
            for k in range(10):
                ox = cx - w / 2 + (k + 0.5) * w / 10
                v = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(ox - 0.006), Inches(y), Inches(0.012), Inches(h))
                v.fill.solid(); v.fill.fore_color.rgb = RGBColor(0x55, 0x55, 0x55); v.line.fill.background(); v.shadow.inherit = False
        mid[name] = (y, h, w); y += h
    GAP = 0.165
    ys = [mid[n][0] + mid[n][1] / 2 for n, *_ in LAY]
    lab = list(ys)
    for k in range(1, len(lab)): lab[k] = max(lab[k], lab[k - 1] + GAP)
    shift = (lab[-1] - ys[-1]) / 2; lab = [v - shift for v in lab]
    for k in range(len(lab) - 2, -1, -1): lab[k] = min(lab[k], lab[k + 1] - GAP)
    xl = 2.05
    for (name, h, col, w), yc, yl in zip(LAY, ys, lab):
        bold = "FEOL + BPR" in name
        text(s, xl, yl - 0.09, COL_W - xl, 0.18, name, size=F - 1, bold=bold, color=RED if bold else INK)
        arrow(s, cx + w * SX / 2 + 0.01, yc, xl - 0.18, yc, color=GREY, lw=0.4, head=False)
        arrow(s, xl - 0.18, yc, xl + 0.01, yl, color=GREY, lw=0.4, head=False)
    yf = mid["Logic FEOL + BPR (heat)"][0] + mid["Logic FEOL + BPR (heat)"][1] / 2
    arrow(s, cx - 0.2, yf, cx - 0.2, 0.25, color=RED, lw=2.5)
    text(s, cx - 0.15, 0.17, 1.4, 0.26, f"up to the sink: {up:.1f} %", size=F - 1, bold=True, color=RED)
    arrow(s, cx + 0.2, yf, cx + 0.2, y + 0.22, color=ORANGE, lw=1.75)
    text(s, cx + 0.25, y + 0.02, 1.2, 0.32, f"down to board\n{100 - up:.1f} %", size=F - 1, bold=True, color=ORANGE)
    return y + 0.36

def tb(s, starts):
    return [sh for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith(starts)]

def post_fix(s, name):
    if name == "Fig. 0":
        for sh in tb(s, "Micro-bumps"):
            r = sh.text_frame.paragraphs[0].runs; r[0].text = "Micro-"
            for x in r[1:]: x.text = ""
            pp = copy.deepcopy(sh.text_frame.paragraphs[0]._p); sh.text_frame._txBody.append(pp)
            sh.text_frame.paragraphs[1].runs[0].text = "bumps"; sh.top = Emu(sh.top - Inches(0.05))
        for sh in tb(s, "Cu hybrid"): sh.left = Emu(sh.left + Inches(0.06))
    if name == "Fig. 1":
        for sh in tb(s, "Thermal \nFeedback") + tb(s, "Thermal\nFeedback"):
            sh.left = Emu(sh.left - Inches(0.1))
            for para in sh.text_frame.paragraphs: para.alignment = PP_ALIGN.RIGHT

def build_flow(s):
    """Fig. 1 workflow, redrawn: offline library -> training loop -> testing."""
    S = F - 1
    def band(y, t, c): text(s, 0.05, y, 3.4, 0.18, t, size=F, bold=True, color=c)
    # offline
    band(0.03, "Offline characterization (once)", NAVY)
    box(s, 0.05, 0.25, 0.95, 0.44, "GT2N PDK\n(ITF, LEF, Liberty)", size=S)
    box(s, 1.27, 0.25, 0.95, 0.44, "GDS + parasitic\nextraction", size=S)
    box(s, 2.49, 0.25, 0.96, 0.44, "24-option library\n(R, cells, cost)", size=S)
    arrow(s, 1.0, 0.47, 1.27, 0.47); arrow(s, 2.22, 0.47, 2.49, 0.47)
    # training
    band(0.80, "Training (3,200 episodes)", BLUE)
    box(s, 0.30, 1.00, 1.35, 0.34, "Random 10\u00d710 power map", size=S, line=BLUE)
    arrow(s, 0.975, 1.34, 0.975, 1.46, color=BLUE)
    box(s, 0.05, 1.46, 1.85, 1.38, "", line=BLUE, dash=True)
    box(s, 0.30, 1.56, 1.35, 0.38, "Circuit simulation\n(MNA, static IR)", size=S, line=BLUE)
    box(s, 0.30, 2.20, 1.35, 0.38, "Thermal model\n(Green's matrix)", size=S, line=BLUE)
    arrow(s, 1.35, 1.94, 1.35, 2.20, color=BLUE); text(s, 1.38, 1.96, 0.5, 0.22, "power", size=S - 0.5, italic=True)
    arrow(s, 0.60, 2.20, 0.60, 1.94, color=BLUE); text(s, 0.63, 1.96, 0.7, 0.22, "R(T), leak(T)", size=S - 0.5, italic=True)
    text(s, 0.05, 2.60, 1.85, 0.22, "RL environment", size=S, italic=True, align=PP_ALIGN.CENTER)
    box(s, 2.49, 1.88, 0.96, 0.52, "PPO agent", size=S, bold=True, line=BLUE)
    arrow(s, 2.49, 2.02, 1.90, 2.02, color=BLUE); text(s, 1.90, 1.80, 0.59, 0.2, "action", size=S - 0.5, italic=True, align=PP_ALIGN.CENTER)
    arrow(s, 1.90, 2.28, 2.49, 2.28, color=BLUE); text(s, 1.90, 2.30, 0.59, 0.34, "state,\nreward", size=S - 0.5, italic=True, align=PP_ALIGN.CENTER)
    arrow(s, 2.97, 0.69, 2.97, 1.88, color=NAVY); text(s, 3.0, 1.10, 0.48, 0.34, "24\noptions", size=S - 0.5, italic=True)
    # testing
    band(3.00, "Testing", GREEN)
    box(s, 0.05, 3.22, 1.85, 0.42, "100 unseen 10\u00d710 power maps", size=S, line=GREEN)
    box(s, 2.49, 3.22, 0.96, 0.42, "Trained policy", size=S, line=GREEN)
    arrow(s, 2.97, 2.40, 2.97, 3.22, color=GREEN); arrow(s, 1.90, 3.43, 2.49, 3.43, color=GREEN)
    box(s, 2.49, 3.90, 0.96, 0.42, "BSPDN design\nper tile", size=S, line=GREEN)
    arrow(s, 2.97, 3.64, 2.97, 3.90, color=GREEN)
    box(s, 0.05, 3.85, 1.85, 0.52, "Static / dynamic IR, \u0394T, cost\nvs. 25 mV (soft), 15 % VDD (hard)", size=S, line=GREEN)
    arrow(s, 2.49, 4.11, 1.90, 4.11, color=GREEN)
    box(s, 0.05, 4.60, 1.85, 0.42, "FEM electro-thermal check\n(iterations 0\u20133)", size=S, line=GREEN)
    arrow(s, 0.975, 4.37, 0.975, 4.60, color=GREEN)
    return 5.05

PANEL_ORDER = {"fig6_thermal_lidless": ["a", "d", "b", "c"], "fig8_training": ["legend1", "a", "b", "c", "d", "legend2"],
               "fig_episode_steps": ["power", "legend", "step0", "step1", "step3", "colorbar"]}
notes = []
heights = {}
for s, kind, arg, name in plan:
    if kind == "png":                                   # every graph as its own picture, at print size, flowed in rows
        clear(s)
        fs = [f + ".png" for f in arg if os.path.exists(os.path.join(FIGS, f + ".png"))]
        x = y = rowh = 0.0
        for f in fs:
            iw, ih = Image.open(os.path.join(FIGS, f)).size; w_, h_ = iw / 600, ih / 600
            if x > 0 and x + w_ > COL_W + 0.01: x = 0; y += rowh + 0.02; rowh = 0
            pic = s.shapes.add_picture(os.path.join(FIGS, f), Inches(x), Inches(y), Inches(w_), Inches(h_)); pic.name = f[:-4]
            x += w_; rowh = max(rowh, h_)
        heights[name] = y + rowh
    elif kind == "scale":
        sc, w, h = scale_slide(s, 0.05, 0.05, COL_W - 0.1, **(arg or {})); heights[name] = h + 0.1; post_fix(s, name)
    elif kind == "rl":
        clear(s); heights[name] = build_rl(s)
    elif kind == "flow":
        clear(s); heights[name] = build_flow(s)
    elif kind == "stack":
        clear(s); heights[name] = build_stack(s)
    s.notes_slide.notes_text_frame.text = f"{name}: every panel / part is a separate object at print size; the layout as placed is {COL_W:.2f} in x {heights[name]:.2f} in."

# drop every other slide, put the kept ones in plan order
lst = p.slides._sldIdLst
idmap = {s.slide_id: el for s, el in zip(p.slides, list(lst))}
order = [s.slide_id for s, *_ in plan]
for el in list(lst): lst.remove(el)
for sid in order: lst.append(idmap[sid])
p.slide_width = Inches(COL_W); p.slide_height = Inches(SLIDE_H)
p.save(OUT)
for k, v in heights.items(): print(f"{k}: {v:.2f} in")
