"""Scale the shapes of a slide uniformly into a box, with a floor on the font size."""
from pptx.util import Emu, Pt
from pptx.oxml.ns import qn
I = 914400

def content_shapes(slide, drop_title=True):
    out = []
    for sh in slide.shapes:
        if drop_title and sh.is_placeholder and sh.placeholder_format.type is not None and 'TITLE' in str(sh.placeholder_format.type):
            continue
        out.append(sh)
    return out

def bbox(shapes):
    xs = [sh.left for sh in shapes] + [sh.left + sh.width for sh in shapes]
    ys = [sh.top for sh in shapes] + [sh.top + sh.height for sh in shapes]
    return min(xs), min(ys), max(xs), max(ys)

def scale_slide(slide, x0, y0, width_in, font_floor=7.0, font_scale=None, line_floor=0.5, drop_title=True, default_pt=18.0,
                y_stretch=1.0, nowrap=False):
    """Remove the title, then scale every shape so the content is width_in wide, placed at (x0, y0) inches."""
    if drop_title:
        for sh in list(slide.shapes):
            if sh.is_placeholder and 'TITLE' in str(sh.placeholder_format.type):
                sh._element.getparent().remove(sh._element)
    shapes = list(slide.shapes)
    bx0, by0, bx1, by1 = bbox(shapes)
    s = width_in * I / (bx1 - bx0)
    fs = s if font_scale is None else font_scale
    for sh in shapes:
        l, t, w, h = sh.left, sh.top, sh.width, sh.height
        sh.left = Emu(int(x0 * I + (l - bx0) * s)); sh.top = Emu(int(y0 * I + (t - by0) * s * y_stretch))
        sh.width = Emu(max(int(w * s), 0)); sh.height = Emu(max(int(h * s * y_stretch), 0))
        if nowrap and sh.shape_type == 17: sh.text_frame.word_wrap = False
        el = sh._element
        for ln in el.iter(qn("a:ln")):
            if ln.get("w"): ln.set("w", str(int(max(int(ln.get("w")) * s, line_floor * 12700))))
        for bp in el.iter(qn("a:bodyPr")):
            for k in ("lIns", "rIns", "tIns", "bIns"):
                v = bp.get(k); bp.set(k, str(int((int(v) if v else (91440 if k in ("lIns", "rIns") else 45720)) * s)))
        if sh.has_text_frame:
            for para in sh.text_frame.paragraphs:
                rs = list(para.runs)
                for r in rs:
                    old = r.font.size.pt if r.font.size is not None else default_pt
                    r.font.size = Pt(round(max(old * fs, font_floor) * 2) / 2)
                epr = para._p.find(qn("a:endParaRPr"))
                if epr is not None and epr.get("sz"):
                    epr.set("sz", str(int(max(int(epr.get("sz")) / 100 * fs, font_floor) * 100)))
    return s, (bx1 - bx0) * s / I, (by1 - by0) * s * y_stretch / I
