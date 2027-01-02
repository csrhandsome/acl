"""Export 7 main-body figures into an editable PPTX (one slide per figure, Fig. 2 v7 only).

Design rationale:
  - Leaves img/*.png, img/*.svg, and all scripts/gen_*.py untouched.
  - Converts Matplotlib SVG vector primitives directly into native editable PPTX
    elements: real textboxes (not outlined glyphs), independent PNG pictures,
    native rectangles/rounded rectangles/connectors, and exact OOXML custGeom
    paths (including expanded <use> scatter markers).
  - For Figure 7 (fig_sim_rollout), re-renders the SVG in-memory with
    matplotlib rcParams['image.composite_image'] = False so all 20 simulation,
    UV, and real-world tiles remain separate draggable images instead of 1 merged
    composite raster.
  - Orders slides strictly by paper appearance order (main.tex -> sections/*.tex).

Usage:
    # Step 1 (optional): only needed if refreshing uncomposited Fig 7 SVG in scratch
    uv run --with python-pptx --with lxml --with pillow python scripts/export_figures_pptx.py
    # Add --include-appendix to also include the appendix diagnostic figure.
"""

from __future__ import annotations

import argparse
import base64
import io
import math
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from lxml import etree
from PIL import Image, ImageFont, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "assets" / "shared" / "fonts"
FONT_FILES = {
    ("Comic Sans MS", False, False): FONT_DIR / "Comic.TTF",
    ("Comic Sans MS", True, False): FONT_DIR / "Comicbd.TTF",
    ("Comic Sans MS", False, True): FONT_DIR / "Comic.TTF",
    ("Comic Sans MS", True, True): FONT_DIR / "Comicbd.TTF",
    ("STIXGeneral", False, False): Path("/usr/share/fonts/opentype/stix/STIXGeneral-Regular.otf"),
    ("STIXGeneral", True, False): Path("/usr/share/fonts/opentype/stix/STIXGeneral-Bold.otf"),
    ("STIXGeneral", False, True): Path("/usr/share/fonts/opentype/stix/STIXGeneral-Italic.otf"),
    ("STIXGeneral", True, True): Path("/usr/share/fonts/opentype/stix/STIXGeneral-BoldItalic.otf"),
}

# Strict paper appearance order (main.tex -> sections/*.tex); use the horizontal MorphRetarget overview for Fig. 2 (v7).
# Fig. 7 captures uncomposited SVG via gen_fig_sim_rollout.py so all 20 tiles stay editable.
MAIN_FIGURES: List[Tuple[str, str, str, Optional[str]]] = [
    # Number the split-turntable teaser first, matching the paper.
    ("Figure 1", "MorphRetarget", "img/teaser_morphretarget.svg", None),
    ("Figure 2", "TouchDojo Overview", "img/fig1_overview_v7.svg", None),
    # The overview includes both routes, so omit the duplicate pipeline slide.
    ("Figure 3", "Gripper Retargeting Generalization", "img/fig7_gripper_retarget_generalization.svg", None),
    ("Figure 4", "Encoder Architectures", "img/fig_architecture.svg", None),
    # Match the four-column reconstruction comparison in the paper.
    ("Figure 5", "Qualitative Reconstruction (L0)", "img/fig5_reconstruction_v4.svg", None),
    ("Figure 6", "Scaling Law", "img/fig_scaling_law.svg", None),
    ("Figure 7", "Simulation Rollouts", "img/fig_sim_rollout.svg", "scripts/gen_fig_sim_rollout.py"),
]

APPENDIX_FIGURES: List[Tuple[str, str, str, Optional[str]]] = [
    ("Figure 8", "Scale and Probe Diagnostics", "img/fig6_scale_and_probe_diag.svg", None),
]

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.5
MARGIN_X_IN = 0.50
MARGIN_TOP_IN = 0.62
MARGIN_BOT_IN = 0.36

PT_TO_EMU = 12700
EMU_PER_IN = 914400

# Basic CSS named colors used by Matplotlib SVGs
NAMED_COLORS = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#ff0000",
    "green": "#008000",
    "blue": "#0000ff",
    "gray": "#808080",
    "grey": "#808080",
}

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"


def local_tag(el: ET.Element) -> str:
    return el.tag.split("}")[-1]


# ---------------------------------------------------------------------------
# 2D Affine Transform (a, b, c, d, e, f) matching SVG column-vector convention
# x' = a*x + c*y + e, y' = b*x + d*y + f
# ---------------------------------------------------------------------------
Mat = Tuple[float, float, float, float, float, float]
IDENTITY: Mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def mat_mul(m1: Mat, m2: Mat) -> Mat:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def apply_mat(m: Mat, x: float, y: float) -> Tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def parse_transform(tf_str: Optional[str]) -> Mat:
    if not tf_str:
        return IDENTITY
    out = IDENTITY
    for fn, raw_args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", tf_str):
        vals = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", raw_args)]
        fn = fn.lower()
        if fn == "matrix" and len(vals) == 6:
            m = tuple(vals)  # type: ignore[assignment]
        elif fn == "translate":
            tx = vals[0] if len(vals) >= 1 else 0.0
            ty = vals[1] if len(vals) >= 2 else 0.0
            m = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif fn == "scale":
            sx = vals[0] if len(vals) >= 1 else 1.0
            sy = vals[1] if len(vals) >= 2 else sx
            m = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif fn == "rotate":
            ang = math.radians(vals[0] if vals else 0.0)
            cos_a, sin_a = math.cos(ang), math.sin(ang)
            if len(vals) == 3:
                cx, cy = vals[1], vals[2]
                m = mat_mul(mat_mul((1, 0, 0, 1, cx, cy), (cos_a, sin_a, -sin_a, cos_a, 0, 0)), (1, 0, 0, 1, -cx, -cy))
            else:
                m = (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0)
        else:
            m = IDENTITY
        out = mat_mul(out, m)
    return out


# ---------------------------------------------------------------------------
# Style & Color Parsing
# ---------------------------------------------------------------------------
def parse_style(el: ET.Element, inherited: Dict[str, str]) -> Dict[str, str]:
    st = dict(inherited)
    for k in (
        "fill", "fill-opacity", "stroke", "stroke-width", "stroke-opacity",
        "stroke-dasharray", "stroke-dashoffset", "stroke-linecap",
        "stroke-linejoin", "opacity", "text-anchor", "font",
    ):
        if k in el.attrib:
            st[k] = el.attrib[k].strip()
    raw = el.attrib.get("style", "")
    for part in raw.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            st[k.strip()] = v.strip()
    return st


def parse_color(val: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not val:
        return None
    v = val.strip().lower()
    if v in ("none", "transparent"):
        return None
    if v in NAMED_COLORS:
        v = NAMED_COLORS[v]
    if v.startswith("#"):
        h = v[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    m = re.match(r"rgb\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", v)
    if m:
        return (int(float(m.group(1))), int(float(m.group(2))), int(float(m.group(3))))
    return None


def parse_float(val: Optional[str], default: float = 0.0) -> float:
    if val is None:
        return default
    m = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(val))
    return float(m.group(0)) if m else default


def _set_alpha(color_el: etree._Element, alpha: float) -> None:
    alpha = max(0.0, min(1.0, alpha))
    if alpha < 0.999:
        a_el = etree.SubElement(color_el, qn("a:alpha"))
        a_el.set("val", str(int(round(alpha * 100000))))


# ---------------------------------------------------------------------------
# SVG Path Parsing (supports M/m, L/l, H/h, V/v, C/c, Q/q, Z/z)
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

@dataclass
class PathCmd:
    op: str  # 'M', 'L', 'C', 'Q', 'Z'
    pts: List[Tuple[float, float]]


def parse_path_d(d: str) -> List[PathCmd]:
    tokens = TOKEN_RE.findall(d)
    cmds: List[PathCmd] = []
    i = 0
    cmd = ""
    cx = cy = sx = sy = 0.0

    def next_f() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        if cmd in ("Z", "z"):
            cmds.append(PathCmd("Z", []))
            cx, cy = sx, sy
            cmd = ""
        elif cmd in ("M", "m"):
            x, y = next_f(), next_f()
            if cmd == "m":
                x += cx
                y += cy
            cmds.append(PathCmd("M", [(x, y)]))
            cx, cy = sx, sy = x, y
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            x, y = next_f(), next_f()
            if cmd == "l":
                x += cx
                y += cy
            cmds.append(PathCmd("L", [(x, y)]))
            cx, cy = x, y
        elif cmd in ("H", "h"):
            x = next_f()
            if cmd == "h":
                x += cx
            cmds.append(PathCmd("L", [(x, cy)]))
            cx = x
        elif cmd in ("V", "v"):
            y = next_f()
            if cmd == "v":
                y += cy
            cmds.append(PathCmd("L", [(cx, y)]))
            cy = y
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            cmds.append(PathCmd("C", [(x1, y1), (x2, y2), (x, y)]))
            cx, cy = x, y
        elif cmd in ("Q", "q"):
            x1, y1, x, y = next_f(), next_f(), next_f(), next_f()
            if cmd == "q":
                x1 += cx; y1 += cy; x += cx; y += cy
            cmds.append(PathCmd("Q", [(x1, y1), (x, y)]))
            cx, cy = x, y
        else:
            break
    return cmds


def transform_cmds(cmds: List[PathCmd], m: Mat) -> List[PathCmd]:
    return [PathCmd(c.op, [apply_mat(m, x, y) for x, y in c.pts]) for c in cmds]


def path_bbox(cmds: List[PathCmd]) -> Optional[Tuple[float, float, float, float]]:
    xs, ys = [], []
    for c in cmds:
        for x, y in c.pts:
            xs.append(x)
            ys.append(y)
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _is_plain_rect(cmds: List[PathCmd], tol: float = 0.08) -> bool:
    ops = [c.op for c in cmds]
    if ops not in (["M", "L", "L", "L", "Z"], ["M", "L", "L", "L", "L", "Z"]):
        return False
    pts = [c.pts[0] for c in cmds if c.pts]
    if len(pts) == 5:
        if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > tol:
            return False
        pts = pts[:4]
    if len(pts) != 4:
        return False
    xs = sorted(p[0] for p in pts)
    ys = sorted(p[1] for p in pts)
    if abs(xs[1] - xs[0]) > tol or abs(xs[3] - xs[2]) > tol:
        return False
    if abs(ys[1] - ys[0]) > tol or abs(ys[3] - ys[2]) > tol:
        return False
    return (xs[2] - xs[0] > tol) and (ys[2] - ys[0] > tol)


def _is_round_rect(cmds: List[PathCmd], tol: float = 0.12) -> Optional[float]:
    """Detect FancyBboxPatch axis-aligned rounded rect (M L Q L Q L Q L Q Z). Returns adj."""
    ops = [c.op for c in cmds]
    if ops != ["M", "L", "Q", "L", "Q", "L", "Q", "L", "Q", "Z"]:
        return None
    bb = path_bbox(cmds)
    if not bb:
        return None
    x0, y0, x1, y1 = bb
    w, h = x1 - x0, y1 - y0
    if w < 1.0 or h < 1.0:
        return None
    # Verify all control points lie on bbox edges and endpoints lie near edges
    for c in cmds:
        for px, py in c.pts:
            on_x = abs(px - x0) < tol or abs(px - x1) < tol
            on_y = abs(py - y0) < tol or abs(py - y1) < tol
            if not (on_x or on_y):
                return None
    # Estimate corner radius from first L -> Q transition
    p_l = cmds[1].pts[0]
    p_qc = cmds[2].pts[0]
    r = math.hypot(p_qc[0] - p_l[0], p_qc[1] - p_l[1])
    if r <= 0.05 or r > min(w, h) * 0.55:
        return None
    return min(0.5, max(0.0, r / min(w, h)))


def _is_single_line(cmds: List[PathCmd]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    if [c.op for c in cmds] == ["M", "L"]:
        return cmds[0].pts[0], cmds[1].pts[0]
    return None


def _clip_rect_to_pill(
    rect_bb: Tuple[float, float, float, float],
    pill_bb: Tuple[float, float, float, float],
    r: float,
    tol: float = 0.15,
) -> Optional[List[PathCmd]]:
    """Clip an axis-aligned rectangle against a rounded-rect pill, keeping rounded outer corners."""
    rx0, ry0, rx1, ry1 = rect_bb
    px0, py0, px1, py1 = pill_bb
    x0, y0 = max(rx0, px0), max(ry0, py0)
    x1, y1 = min(rx1, px1), min(ry1, py1)
    if x1 - x0 <= 1e-4 or y1 - y0 <= 1e-4:
        return None
    rl = min(r, (y1 - y0) * 0.5, (x1 - x0) * 0.5) if abs(x0 - px0) < tol else 0.0
    rr = min(r, (y1 - y0) * 0.5, (x1 - x0) * 0.5) if abs(x1 - px1) < tol else 0.0
    tl = rl if abs(y0 - py0) < tol else 0.0
    bl = rl if abs(y1 - py1) < tol else 0.0
    tr = rr if abs(y0 - py0) < tol else 0.0
    br = rr if abs(y1 - py1) < tol else 0.0
    if max(tl, bl, tr, br) <= 1e-3:
        return [
            PathCmd("M", [(x0, y0)]), PathCmd("L", [(x1, y0)]),
            PathCmd("L", [(x1, y1)]), PathCmd("L", [(x0, y1)]), PathCmd("Z", []),
        ]
    cmds: List[PathCmd] = [PathCmd("M", [(x0 + tl, y0)]), PathCmd("L", [(x1 - tr, y0)])]
    if tr > 0:
        cmds.append(PathCmd("Q", [(x1, y0), (x1, y0 + tr)]))
    cmds.append(PathCmd("L", [(x1, y1 - br)]))
    if br > 0:
        cmds.append(PathCmd("Q", [(x1, y1), (x1 - br, y1)]))
    cmds.append(PathCmd("L", [(x0 + bl, y1)]))
    if bl > 0:
        cmds.append(PathCmd("Q", [(x0, y1), (x0, y1 - bl)]))
    cmds.append(PathCmd("L", [(x0, y0 + tl)]))
    if tl > 0:
        cmds.append(PathCmd("Q", [(x0, y0), (x0 + tl, y0)]))
    cmds.append(PathCmd("Z", []))
    return cmds


def _clip_cmds_to_rect(cmds: List[PathCmd], rect: Tuple[float, float, float, float]) -> List[PathCmd]:
    """Simple Liang-Barsky clipping for open polylines / M-L segments (used for plot curves)."""
    xmin, ymin, xmax, ymax = rect
    ops = {c.op for c in cmds}
    if not ops.issubset({"M", "L"}):
        return cmds  # Keep curves intact

    def clip_seg(x0, y0, x1, y1):
        dx, dy = x1 - x0, y1 - y0
        t0, t1 = 0.0, 1.0
        for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
            if abs(p) < 1e-12:
                if q < 0:
                    return None
            else:
                r = q / p
                if p < 0:
                    if r > t1:
                        return None
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return None
                    if r < t1:
                        t1 = r
        return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)

    out: List[PathCmd] = []
    cur: Optional[Tuple[float, float]] = None
    last_out: Optional[Tuple[float, float]] = None
    for c in cmds:
        pt = c.pts[0]
        if c.op == "M":
            cur = pt
            last_out = None
        else:
            if cur is None:
                cur = pt
                continue
            clipped = clip_seg(cur[0], cur[1], pt[0], pt[1])
            cur = pt
            if clipped is None:
                last_out = None
                continue
            cx0, cy0, cx1, cy1 = clipped
            if last_out is None or math.hypot(cx0 - last_out[0], cy0 - last_out[1]) > 1e-4:
                out.append(PathCmd("M", [(cx0, cy0)]))
            out.append(PathCmd("L", [(cx1, cy1)]))
            last_out = (cx1, cy1)
    return out


# ---------------------------------------------------------------------------
# Font Metrics Helper (exact baseline positioning using Comic Sans MS TTF)
# ---------------------------------------------------------------------------
_FONT_CACHE: Dict[Tuple[str, bool, bool], ImageFont.FreeTypeFont] = {}
METRICS_PX = 200  # High resolution for accurate metric ratios


def get_font_metrics(family: str, bold: bool, italic: bool) -> ImageFont.FreeTypeFont:
    key = (family, bold, italic)
    if key not in _FONT_CACHE:
        path = FONT_FILES.get(key) or FONT_FILES.get(("Comic Sans MS", bold, italic)) or FONT_FILES[("Comic Sans MS", False, False)]
        if not path.exists():
            path = FONT_FILES[("Comic Sans MS", False, False)]
        _FONT_CACHE[key] = ImageFont.truetype(str(path), METRICS_PX)
    return _FONT_CACHE[key]


def parse_css_font(font_str: str) -> Tuple[bool, bool, float, str]:
    s = font_str.strip()
    italic = bool(re.search(r"\b(italic|oblique)\b", s, re.I))
    bold = bool(re.search(r"\b(bold|700|800|900|600)\b", s, re.I))
    m_sz = re.search(r"([\d.]+)\s*(px|pt)?", s)
    # In Matplotlib SVG, 'font: 7.2px ...' corresponds to 7.2 SVG user units (pt)
    # Skip numeric weights like '700 ' before the size!
    sizes = re.findall(r"([\d.]+)\s*(px|pt)\b", s)
    sz = float(sizes[0][0]) if sizes else (float(m_sz.group(1)) if m_sz else 6.0)
    # Preserve the actual SVG font family (STIXGeneral vs Comic Sans MS) so widths match original PNG
    fam_match = re.search(r"'([^']+)'", s)
    raw_fam = fam_match.group(1).strip() if fam_match else "Comic Sans MS"
    if "stix" in raw_fam.lower():
        family = "STIXGeneral"
    elif "dejavu" in raw_fam.lower():
        family = "Comic Sans MS"
    else:
        family = raw_fam
    return bold, italic, sz, family


def _strip_theme_shadow(shape) -> None:
    """Disable default PowerPoint/LibreOffice theme drop shadow (p:style/a:effectRef)."""
    el = shape._element
    style_el = el.find(qn("p:style"))
    if style_el is not None:
        eff_ref = style_el.find(qn("a:effectRef"))
        if eff_ref is not None:
            eff_ref.set("idx", "0")
    spPr = el.find(qn("p:spPr"))
    if spPr is not None:
        old_eff = spPr.find(qn("a:effectLst"))
        if old_eff is not None:
            spPr.remove(old_eff)
        etree.SubElement(spPr, qn("a:effectLst"))


# ---------------------------------------------------------------------------
# OOXML Styling Helpers
# ---------------------------------------------------------------------------
def apply_sp_fill_and_line(spPr: etree._Element, st: Dict[str, str], scale_pt: float) -> None:
    # Remove any default fill/ln
    for tag in ("a:noFill", "a:solidFill", "a:gradFill", "a:ln"):
        old = spPr.find(qn(tag))
        if old is not None:
            spPr.remove(old)

    group_op = parse_float(st.get("opacity"), 1.0)
    fill_color = parse_color(st.get("fill", "#000000"))
    fill_op = parse_float(st.get("fill-opacity"), 1.0) * group_op
    if fill_color is not None and fill_op > 0.001:
        sf = etree.SubElement(spPr, qn("a:solidFill"))
        srgb = etree.SubElement(sf, qn("a:srgbClr"))
        srgb.set("val", f"{fill_color[0]:02X}{fill_color[1]:02X}{fill_color[2]:02X}")
        _set_alpha(srgb, fill_op)
    else:
        etree.SubElement(spPr, qn("a:noFill"))

    stroke_color = parse_color(st.get("stroke", "none"))
    stroke_w = parse_float(st.get("stroke-width"), 1.0)
    stroke_op = parse_float(st.get("stroke-opacity"), 1.0) * group_op
    ln = etree.SubElement(spPr, qn("a:ln"))
    if stroke_color is not None and stroke_w > 0 and stroke_op > 0.001:
        w_emu = max(1270, int(round(stroke_w * scale_pt * PT_TO_EMU)))
        ln.set("w", str(w_emu))
        cap = st.get("stroke-linecap", "butt").lower()
        ln.set("cap", {"round": "rnd", "square": "sq"}.get(cap, "flat"))
        sf = etree.SubElement(ln, qn("a:solidFill"))
        srgb = etree.SubElement(sf, qn("a:srgbClr"))
        srgb.set("val", f"{stroke_color[0]:02X}{stroke_color[1]:02X}{stroke_color[2]:02X}")
        _set_alpha(srgb, stroke_op)

        dash = st.get("stroke-dasharray", "").strip().lower()
        if dash and dash != "none":
            nums = [float(x) for x in re.findall(r"[\d.]+", dash)]
            if len(nums) >= 2 and nums[0] > 0:
                ratio = nums[0] / max(stroke_w, 0.1)
                prst = "sysDot" if ratio <= 1.6 else ("dash" if ratio <= 4.5 else "lgDash")
                pd = etree.SubElement(ln, qn("a:prstDash"))
                pd.set("val", prst)

        join = st.get("stroke-linejoin", "round").lower()
        if join == "miter":
            etree.SubElement(ln, qn("a:miter"))
        elif join == "bevel":
            etree.SubElement(ln, qn("a:bevel"))
        else:
            etree.SubElement(ln, qn("a:round"))
    else:
        etree.SubElement(ln, qn("a:noFill"))


def _add_cust_geom_shape(
    slide,
    cmds: List[PathCmd],
    st: Dict[str, str],
    to_emu,
    scale_pt: float,
    name: str = "Vector",
) -> None:
    bb = path_bbox(cmds)
    if not bb:
        return
    x0, y0, x1, y1 = bb
    fill_color = parse_color(st.get("fill", "#000000"))
    stroke_color = parse_color(st.get("stroke", "none"))
    if fill_color is None and stroke_color is None:
        return

    # 1) Plain single straight line -> native connector
    seg = _is_single_line(cmds)
    if seg is not None and stroke_color is not None and (fill_color is None or True):
        (ax, ay), (bx, by) = seg
        # Avoid degenerate 0-length line
        if math.hypot(bx - ax, by - ay) < 1e-4:
            return
        ex1, ey1 = to_emu(ax, ay)
        ex2, ey2 = to_emu(bx, by)
        conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Emu(ex1), Emu(ey1), Emu(ex2), Emu(ey2))
        conn.name = name
        spPr = conn._element.spPr
        st_line = dict(st)
        st_line["fill"] = "none"
        apply_sp_fill_and_line(spPr, st_line, scale_pt)
        _strip_theme_shadow(conn)
        return

    # 2) Plain axis-aligned rectangle -> native RECTANGLE
    if _is_plain_rect(cmds):
        ex0, ey0 = to_emu(x0, y0)
        ex1, ey1 = to_emu(x1, y1)
        sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(ex0), Emu(ey0), Emu(ex1 - ex0), Emu(ey1 - ey0))
        sh.name = name
        sh.shadow.inherit = False
        apply_sp_fill_and_line(sh._element.spPr, st, scale_pt)
        _strip_theme_shadow(sh)
        return

    # 3) Rounded axis-aligned rectangle -> native ROUNDED_RECTANGLE
    adj = _is_round_rect(cmds)
    if adj is not None:
        ex0, ey0 = to_emu(x0, y0)
        ex1, ey1 = to_emu(x1, y1)
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(ex0), Emu(ey0), Emu(ex1 - ex0), Emu(ey1 - ey0))
        sh.name = name
        sh.shadow.inherit = False
        sh.adjustments[0] = adj
        apply_sp_fill_and_line(sh._element.spPr, st, scale_pt)
        _strip_theme_shadow(sh)
        return

    # 4) General vector curve/polygon -> OOXML a:custGeom
    ex0, ey0 = to_emu(x0, y0)
    ex1, ey1 = to_emu(x1, y1)
    w_emu = max(1, ex1 - ex0)
    h_emu = max(1, ey1 - ey0)
    span_x = max(x1 - x0, 1e-6)
    span_y = max(y1 - y0, 1e-6)

    # Coordinate grid in integers (use exact EMU dimensions so stroke joins match cleanly)
    cw = max(1000, w_emu)
    ch = max(1000, h_emu)

    def lx(x: float) -> str:
        if x1 - x0 < 1e-6:
            return str(cw // 2)
        return str(int(round((x - x0) / span_x * cw)))

    def ly(y: float) -> str:
        if y1 - y0 < 1e-6:
            return str(ch // 2)
        return str(int(round((y - y0) / span_y * ch)))

    # Add dummy shape then replace prstGeom with custGeom
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(ex0), Emu(ey0), Emu(w_emu), Emu(h_emu))
    sh.name = name
    sh.shadow.inherit = False
    spPr = sh._element.spPr
    old_prst = spPr.find(qn("a:prstGeom"))
    if old_prst is not None:
        spPr.remove(old_prst)

    cust = etree.SubElement(spPr, qn("a:custGeom"))
    etree.SubElement(cust, qn("a:avLst"))
    etree.SubElement(cust, qn("a:gdLst"))
    etree.SubElement(cust, qn("a:ahLst"))
    etree.SubElement(cust, qn("a:cxnLst"))
    rect_el = etree.SubElement(cust, qn("a:rect"))
    rect_el.set("l", "0"); rect_el.set("t", "0"); rect_el.set("r", "r"); rect_el.set("b", "b")
    pathLst = etree.SubElement(cust, qn("a:pathLst"))
    path_el = etree.SubElement(pathLst, qn("a:path"))
    path_el.set("w", str(cw))
    path_el.set("h", str(ch))
    if fill_color is None:
        path_el.set("fill", "none")
    if stroke_color is None:
        path_el.set("stroke", "0")

    for c in cmds:
        if c.op == "M":
            mt = etree.SubElement(path_el, qn("a:moveTo"))
            pt = etree.SubElement(mt, qn("a:pt"))
            pt.set("x", lx(c.pts[0][0])); pt.set("y", ly(c.pts[0][1]))
        elif c.op == "L":
            lt = etree.SubElement(path_el, qn("a:lnTo"))
            pt = etree.SubElement(lt, qn("a:pt"))
            pt.set("x", lx(c.pts[0][0])); pt.set("y", ly(c.pts[0][1]))
        elif c.op == "C":
            cb = etree.SubElement(path_el, qn("a:cubicBezTo"))
            for px, py in c.pts:
                pt = etree.SubElement(cb, qn("a:pt"))
                pt.set("x", lx(px)); pt.set("y", ly(py))
        elif c.op == "Q":
            qb = etree.SubElement(path_el, qn("a:quadBezTo"))
            for px, py in c.pts:
                pt = etree.SubElement(qb, qn("a:pt"))
                pt.set("x", lx(px)); pt.set("y", ly(py))
        elif c.op == "Z":
            etree.SubElement(path_el, qn("a:close"))

    # Keep element ordering valid in OOXML spPr: xfrm -> custGeom -> fill -> ln
    xfrm = spPr.find(qn("a:xfrm"))
    if xfrm is not None:
        spPr.remove(cust)
        spPr.insert(list(spPr).index(xfrm) + 1, cust)

    apply_sp_fill_and_line(spPr, st, scale_pt)
    _strip_theme_shadow(sh)


# ---------------------------------------------------------------------------
# SVG -> Slide Converter
# ---------------------------------------------------------------------------
def convert_svg_to_slide(slide, svg_text: str, label: str, title: str, svg_path_label: str) -> Dict[str, int]:
    root = ET.fromstring(svg_text)
    vb = root.attrib.get("viewBox")
    if vb:
        vx, vy, vw, vh = [float(x) for x in vb.replace(",", " ").split()]
    else:
        vx = vy = 0.0
        vw = parse_float(root.attrib.get("width"), 400.0)
        vh = parse_float(root.attrib.get("height"), 200.0)

    # Fit figure cleanly inside slide body
    avail_w = SLIDE_W_IN - 2 * MARGIN_X_IN
    avail_h = SLIDE_H_IN - MARGIN_TOP_IN - MARGIN_BOT_IN
    scale_in_per_svg = min(avail_w / vw, avail_h / vh)
    fig_w_in = vw * scale_in_per_svg
    fig_h_in = vh * scale_in_per_svg
    off_x_in = MARGIN_X_IN + (avail_w - fig_w_in) / 2.0
    off_y_in = MARGIN_TOP_IN + (avail_h - fig_h_in) / 2.0
    scale_pt = scale_in_per_svg * 72.0  # 1 SVG pt -> scale_pt PPTX pt

    def to_emu(x: float, y: float) -> Tuple[int, int]:
        ex = int(round((off_x_in + (x - vx) * scale_in_per_svg) * EMU_PER_IN))
        ey = int(round((off_y_in + (y - vy) * scale_in_per_svg) * EMU_PER_IN))
        return ex, ey

    # Subtle slide header label (outside the figure area, easy to delete)
    hdr = slide.shapes.add_textbox(Inches(MARGIN_X_IN), Inches(0.16), Inches(avail_w), Inches(0.32))
    hdr.name = "SlideHeader"
    hp = hdr.text_frame.paragraphs[0]
    hdr.text_frame.margin_left = hdr.text_frame.margin_right = hdr.text_frame.margin_top = hdr.text_frame.margin_bottom = 0
    hr = hp.add_run()
    hr.text = f"{label}  —  {title}"
    hr.font.name = "Comic Sans MS"
    hr.font.size = Pt(11)
    hr.font.bold = True
    hr.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
    hr2 = hp.add_run()
    hr2.text = f"   ({Path(svg_path_label).name}  ·  editable vector & text)"
    hr2.font.name = "Comic Sans MS"
    hr2.font.size = Pt(8.5)
    hr2.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # Speaker notes
    notes = slide.notes_slide.notes_text_frame
    notes.text = (
        f"{label}: {title}\n"
        f"Source SVG: {svg_path_label}\n"
        f"Original size: {vw:.1f} × {vh:.1f} pt | PPTX scale: {scale_pt:.2f}×\n"
        f"Font: Comic Sans MS (files in assets/shared/fonts/)"
    )

    # Collect <defs> elements and <clipPath> rectangles / rounded pills
    defs_map: Dict[str, ET.Element] = {}
    clip_rects: Dict[str, Tuple[float, float, float, float]] = {}
    clip_pills: Dict[str, Tuple[Tuple[float, float, float, float], float]] = {}
    for el in root.iter():
        eid = el.attrib.get("id")
        tag = local_tag(el)
        if eid and tag in ("path", "rect", "circle", "ellipse", "polygon", "polyline"):
            defs_map[eid] = el
        if eid and tag == "clipPath":
            for ch in el:
                ctag = local_tag(ch)
                if ctag == "rect":
                    rx = parse_float(ch.attrib.get("x"), 0.0)
                    ry = parse_float(ch.attrib.get("y"), 0.0)
                    rw = parse_float(ch.attrib.get("width"), 0.0)
                    rh = parse_float(ch.attrib.get("height"), 0.0)
                    clip_rects[eid] = (rx, ry, rx + rw, ry + rh)
                    break
                if ctag == "path":
                    pcmds = parse_path_d(ch.attrib.get("d", ""))
                    bb = path_bbox(pcmds)
                    adj = _is_round_rect(pcmds)
                    if bb is not None:
                        clip_rects[eid] = bb
                        if adj is not None:
                            r_abs = adj * min(bb[2] - bb[0], bb[3] - bb[1])
                            clip_pills[eid] = (bb, r_abs)
                    break

    counts = {"shapes": 0, "images": 0, "texts": 0, "skipped_bg": 0, "uses": 0}

    def _direct_clip_pill(el: ET.Element) -> Optional[Tuple[Tuple[float, float, float, float], float]]:
        cp = el.attrib.get("clip-path", "")
        m = re.search(r"url\(#([^)]+)\)", cp)
        return clip_pills.get(m.group(1)) if m else None

    def resolve_clip(el: ET.Element, parent_clip: Optional[Tuple[float, float, float, float]]) -> Optional[Tuple[float, float, float, float]]:
        cp = el.attrib.get("clip-path", "")
        m = re.search(r"url\(#([^)]+)\)", cp)
        if not m:
            return parent_clip
        cid = m.group(1)
        rc = clip_rects.get(cid)
        if rc is None:
            return parent_clip
        if parent_clip is None:
            return rc
        return (max(rc[0], parent_clip[0]), max(rc[1], parent_clip[1]), min(rc[2], parent_clip[2]), min(rc[3], parent_clip[3]))

    def emit_image(el: ET.Element, mat: Mat, st: Dict[str, str]) -> None:
        href = el.attrib.get(f"{{{XLINK_NS}}}href") or el.attrib.get("href") or ""
        if not href.startswith("data:image/"):
            return
        b64_part = href.split(",", 1)[1]
        raw_bytes = base64.b64decode(b64_part)
        im = Image.open(io.BytesIO(raw_bytes))

        ix = parse_float(el.attrib.get("x"), 0.0)
        iy = parse_float(el.attrib.get("y"), 0.0)
        iw = parse_float(el.attrib.get("width"), float(im.width))
        ih = parse_float(el.attrib.get("height"), float(im.height))

        # Check flips from transform matrix diagonal (Matplotlib uses scale(1 -1) for raster images)
        a, b, c, d, e, f = mat
        if d < 0:
            im = ImageOps.flip(im)
        if a < 0:
            im = ImageOps.mirror(im)

        corners = [
            apply_mat(mat, ix, iy),
            apply_mat(mat, ix + iw, iy),
            apply_mat(mat, ix, iy + ih),
            apply_mat(mat, ix + iw, iy + ih),
        ]
        x0 = min(p[0] for p in corners)
        x1 = max(p[0] for p in corners)
        y0 = min(p[1] for p in corners)
        y1 = max(p[1] for p in corners)
        ex0, ey0 = to_emu(x0, y0)
        ex1, ey1 = to_emu(x1, y1)
        if ex1 - ex0 < 100 or ey1 - ey0 < 100:
            return

        buf = io.BytesIO()
        im.save(buf, format="PNG")
        buf.seek(0)
        pic = slide.shapes.add_picture(buf, Emu(ex0), Emu(ey0), Emu(ex1 - ex0), Emu(ey1 - ey0))
        pic.name = el.attrib.get("id", "Image")

        # Apply image-level opacity if needed
        op = parse_float(st.get("opacity"), 1.0)
        if op < 0.999:
            blip = pic._element.find(".//" + qn("a:blip"))
            if blip is not None:
                am = etree.SubElement(blip, qn("a:alphaModFix"))
                am.set("amt", str(int(round(max(0.0, op) * 100000))))
        counts["images"] += 1

    def _emit_tspan_mathtext(el: ET.Element, mat: Mat, st: Dict[str, str], tspans: List[ET.Element]) -> None:
        """Convert Matplotlib mathtext <text><tspan>...</tspan></text> into a rich-text PPTX textbox."""
        # Map STIXNonUnicode PUA codepoints used by Matplotlib mathtext to standard Unicode
        STIX_PUA_MAP = {
            "\ue238": ("\u2112", "STIXGeneral"),  # calligraphic \mathcal{L}
        }
        glyphs = []
        for ts in tspans:
            txt = ts.text or ""
            if not txt:
                continue
            tst = parse_style(ts, st)
            bold, italic, sz_svg, family = parse_css_font(tst.get("font", "6px 'Comic Sans MS'"))
            xs_raw = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", ts.attrib.get("x", ""))]
            y_pos = parse_float(ts.attrib.get("y"), 0.0)
            for idx, ch in enumerate(txt):
                gx = xs_raw[idx] if idx < len(xs_raw) else (xs_raw[-1] + (idx - len(xs_raw) + 1) * sz_svg * 0.5 if xs_raw else 0.0)
                g_ch, g_fam, g_it = (" " if ch == "\xa0" else ch), family, italic
                # Unconditionally map STIXNonUnicode PUA codepoints (parse_css_font normalizes family to STIXGeneral)
                if ch in STIX_PUA_MAP:
                    g_ch, g_fam = STIX_PUA_MAP[ch]
                    g_it = False  # U+2112 is already script L in STIXGeneral Regular
                glyphs.append((gx, y_pos, g_ch, bold, g_it, sz_svg, g_fam))
        if not glyphs:
            return
        glyphs.sort(key=lambda g: g[0])

        # Determine dominant baseline and size (main text vs subscript/superscript)
        sz_main = max(g[5] for g in glyphs)
        main_ys = [g[1] for g in glyphs if g[5] >= 0.85 * sz_main]
        y_main = sum(main_ys) / len(main_ys) if main_ys else glyphs[0][1]

        # Group consecutive glyphs with identical styling & vertical offset into runs
        runs = []
        for gx, gy, ch, bold, italic, sz_svg, fam in glyphs:
            is_sub = (sz_svg < 0.85 * sz_main) and (gy > y_main + 0.15)
            is_sup = (sz_svg < 0.85 * sz_main) and (gy < y_main - 0.15)
            bl_mode = "sub" if is_sub else ("sup" if is_sup else "base")
            key = (bold, italic, sz_svg, fam, bl_mode)
            if runs and runs[-1][0] == key:
                runs[-1][1].append(ch)
            else:
                runs.append((key, [ch]))

        color_rgb = parse_color(st.get("fill", "#000000")) or (0, 0, 0)
        op = parse_float(st.get("opacity"), 1.0) * parse_float(st.get("fill-opacity"), 1.0)

        # Measure full rendered width and vertical span for accurate anchor alignment
        total_w_svg = 0.0
        for (bold, italic, sz_svg, fam, _), chs in runs:
            fnt = get_font_metrics(fam, bold, italic)
            total_w_svg += fnt.getlength("".join(chs)) * (sz_svg / float(METRICS_PX))

        # Compute exact SVG visual center from last glyph advance so cross-OS font width
        # diffs expand symmetrically around the true center (e.g. centered pill labels).
        last_gx, _, last_ch, last_b, last_i, last_sz, last_fam = glyphs[-1]
        last_adv = get_font_metrics(last_fam, last_b, last_i).getlength(last_ch) * (last_sz / float(METRICS_PX))
        svg_x0 = glyphs[0][0]
        svg_x1 = last_gx + last_adv
        svg_cx = 0.5 * (svg_x0 + svg_x1)
        svg_span = max(svg_x1 - svg_x0, sz_main)

        fnt_main = get_font_metrics("Comic Sans MS", False, False)
        asc_px, desc_px = fnt_main.getmetrics()
        px_to_svg = sz_main / float(METRICS_PX)
        asc_svg = asc_px * px_to_svg * 1.15
        desc_svg = desc_px * px_to_svg * 1.25
        w_svg = max(total_w_svg * 1.15 + sz_main * 0.6, svg_span * 1.15 + sz_main * 0.6)
        h_svg = asc_svg + desc_svg

        # Position using Matplotlib transform origin centered horizontally on svg_cx
        top_local = y_main - asc_svg

        a, b, c, d, e, f = mat
        rot_deg = math.degrees(math.atan2(b, a))
        mid_x, mid_y = apply_mat(mat, svg_cx, top_local + h_svg / 2.0)
        sx = math.hypot(a, b)
        sy = math.hypot(c, d)
        w_emu = max(10000, int(round(w_svg * sx * scale_in_per_svg * EMU_PER_IN)))
        h_emu = max(10000, int(round(h_svg * sy * scale_in_per_svg * EMU_PER_IN)))
        ex_mid, ey_mid = to_emu(mid_x, mid_y)

        tb = slide.shapes.add_textbox(
            Emu(ex_mid - w_emu // 2),
            Emu(ey_mid - h_emu // 2),
            Emu(w_emu),
            Emu(h_emu),
        )
        plain_preview = "".join("".join(chs) for _, chs in runs).strip()
        tb.name = f"MathText:{plain_preview[:24]}"
        if abs(rot_deg) > 0.05:
            tb.rotation = rot_deg % 360.0

        tf = tb.text_frame
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(0)
        p.space_after = Pt(0)

        for (bold, italic, sz_svg, fam, bl_mode), chs in runs:
            run = p.add_run()
            run.text = "".join(chs)
            run.font.name = fam
            # OOXML baseline sub/superscript automatically scales glyph height (~66%),
            # so use sz_main to avoid double-shrinking in PowerPoint / LibreOffice.
            eff_sz = sz_main if bl_mode in ("sub", "sup") else sz_svg
            run.font.size = Pt(max(3.0, eff_sz * scale_pt))
            run.font.bold = bold
            run.font.italic = italic
            run.font.color.rgb = RGBColor(*color_rgb)
            rPr = run._r.get_or_add_rPr()
            if bl_mode == "sub":
                rPr.set("baseline", "-25000")
            elif bl_mode == "sup":
                rPr.set("baseline", "30000")
            if op < 0.999:
                srgb = run._r.find(".//" + qn("a:srgbClr"))
                if srgb is not None:
                    _set_alpha(srgb, op)
        counts["texts"] += 1

    def emit_text(el: ET.Element, mat: Mat, st: Dict[str, str]) -> None:
        tspans = [ch for ch in el if local_tag(ch) == "tspan"]
        if tspans:
            _emit_tspan_mathtext(el, mat, st, tspans)
            return
        raw_txt = "".join(el.itertext())
        if not raw_txt or not raw_txt.strip():
            return
        tx = parse_float(el.attrib.get("x"), 0.0)
        ty = parse_float(el.attrib.get("y"), 0.0)
        bold, italic, sz_svg, family = parse_css_font(st.get("font", "6px 'Comic Sans MS'"))
        sz_pt = sz_svg * scale_pt
        anchor = st.get("text-anchor", "start").lower()
        color_rgb = parse_color(st.get("fill", "#000000")) or (0, 0, 0)
        op = parse_float(st.get("opacity"), 1.0) * parse_float(st.get("fill-opacity"), 1.0)

        # Measure exact visual bbox using matching SVG font TTF/OTF
        fnt = get_font_metrics(family, bold, italic)
        ascent_px, descent_px = fnt.getmetrics()
        adv_px = fnt.getlength(raw_txt)
        px_to_svg = sz_svg / float(METRICS_PX)
        w_svg = adv_px * px_to_svg * 1.08 + sz_svg * 0.35  # Slight safety padding against cross-OS width diffs
        asc_svg = ascent_px * px_to_svg
        desc_svg = descent_px * px_to_svg
        h_svg = asc_svg + desc_svg

        # Compute unrotated textbox bounds aligned to Matplotlib baseline (tx, ty)
        if anchor == "middle":
            cx_local = tx
            left_local = cx_local - w_svg / 2.0
            pp_align = PP_ALIGN.CENTER
        elif anchor == "end":
            left_local = tx - w_svg
            pp_align = PP_ALIGN.RIGHT
        else:
            left_local = tx
            pp_align = PP_ALIGN.LEFT
        top_local = ty - asc_svg

        # Extract rotation angle from transform matrix (SVG clockwise positive, matches OOXML rotation)
        a, b, c, d, e, f = mat
        rot_deg = math.degrees(math.atan2(b, a))
        # Transform textbox center through the affine matrix so rotated labels stay pinned on pivot!
        mid_x, mid_y = apply_mat(mat, left_local + w_svg / 2.0, top_local + h_svg / 2.0)
        # Apply uniform scale of matrix (ignoring rotation)
        sx = math.hypot(a, b)
        sy = math.hypot(c, d)
        w_final = w_svg * sx
        h_final = h_svg * sy
        ex_mid, ey_mid = to_emu(mid_x, mid_y)
        w_emu = max(10000, int(round(w_final * scale_in_per_svg * EMU_PER_IN)))
        h_emu = max(10000, int(round(h_final * scale_in_per_svg * EMU_PER_IN)))

        tb = slide.shapes.add_textbox(
            Emu(ex_mid - w_emu // 2),
            Emu(ey_mid - h_emu // 2),
            Emu(w_emu),
            Emu(h_emu),
        )
        tb.name = f"Text:{raw_txt.strip()[:24]}"
        if abs(rot_deg) > 0.05:
            tb.rotation = rot_deg % 360.0

        tf = tb.text_frame
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.TOP
        p = tf.paragraphs[0]
        p.alignment = pp_align
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        run = p.add_run()
        run.text = raw_txt
        run.font.name = family
        run.font.size = Pt(max(3.0, sz_pt))
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = RGBColor(*color_rgb)
        if op < 0.999:
            srgb = run._r.find(".//" + qn("a:srgbClr"))
            if srgb is not None:
                _set_alpha(srgb, op)
        counts["texts"] += 1

    def walk(el: ET.Element, mat: Mat, st: Dict[str, str], clip: Optional[Tuple[float, float, float, float]]) -> None:
        tag = local_tag(el)
        if tag in ("defs", "metadata", "style", "title", "clipPath"):
            return
        cur_mat = mat_mul(mat, parse_transform(el.attrib.get("transform")))
        cur_st = parse_style(el, st)
        cur_clip = resolve_clip(el, clip)

        if tag in ("svg", "g"):
            for ch in el:
                walk(ch, cur_mat, cur_st, cur_clip)
        elif tag == "path":
            d = el.attrib.get("d", "")
            if not d.strip():
                return
            cmds = transform_cmds(parse_path_d(d), cur_mat)
            # Skip full-canvas solid white background patch so slide stays clean
            bb = path_bbox(cmds)
            if bb is not None and _is_plain_rect(cmds):
                fill_c = parse_color(cur_st.get("fill", "#000000"))
                stroke_c = parse_color(cur_st.get("stroke", "none"))
                if (
                    fill_c == (255, 255, 255)
                    and stroke_c is None
                    and (bb[2] - bb[0]) >= vw * 0.97
                    and (bb[3] - bb[1]) >= vh * 0.97
                ):
                    counts["skipped_bg"] += 1
                    return
            pill_clip = _direct_clip_pill(el)
            if pill_clip is not None and bb is not None and _is_plain_rect(cmds):
                clipped_pill = _clip_rect_to_pill(bb, pill_clip[0], pill_clip[1])
                if not clipped_pill:
                    return
                cmds = clipped_pill
            elif cur_clip is not None:
                # Only apply clipping when the clip is smaller than full canvas
                if (cur_clip[2] - cur_clip[0]) < vw * 0.95 or (cur_clip[3] - cur_clip[1]) < vh * 0.95:
                    cmds = _clip_cmds_to_rect(cmds, cur_clip)
                    if not cmds:
                        return
            _add_cust_geom_shape(slide, cmds, cur_st, to_emu, scale_pt, name=el.attrib.get("id", "Path"))
            counts["shapes"] += 1
        elif tag == "rect":
            rx = parse_float(el.attrib.get("x"), 0.0)
            ry = parse_float(el.attrib.get("y"), 0.0)
            rw = parse_float(el.attrib.get("width"), 0.0)
            rh = parse_float(el.attrib.get("height"), 0.0)
            if rw <= 0 or rh <= 0:
                return
            d = f"M {rx} {ry} L {rx+rw} {ry} L {rx+rw} {ry+rh} L {rx} {ry+rh} Z"
            cmds = transform_cmds(parse_path_d(d), cur_mat)
            _add_cust_geom_shape(slide, cmds, cur_st, to_emu, scale_pt, name=el.attrib.get("id", "Rect"))
            counts["shapes"] += 1
        elif tag == "use":
            href = el.attrib.get(f"{{{XLINK_NS}}}href") or el.attrib.get("href") or ""
            ref_id = href.lstrip("#")
            ref_el = defs_map.get(ref_id)
            if ref_el is None:
                return
            ux = parse_float(el.attrib.get("x"), 0.0)
            uy = parse_float(el.attrib.get("y"), 0.0)
            use_mat = mat_mul(cur_mat, (1.0, 0.0, 0.0, 1.0, ux, uy))
            use_st = parse_style(ref_el, cur_st)
            # Re-apply explicit <use> style so <use> overrides <defs>
            use_st = parse_style(el, use_st)
            if local_tag(ref_el) == "path":
                d = ref_el.attrib.get("d", "")
                cmds = transform_cmds(parse_path_d(d), use_mat)
                _add_cust_geom_shape(slide, cmds, use_st, to_emu, scale_pt, name=f"Use:{ref_id}")
                counts["uses"] += 1
        elif tag == "image":
            emit_image(el, cur_mat, cur_st)
        elif tag == "text":
            emit_text(el, cur_mat, cur_st)

    walk(root, IDENTITY, {}, None)
    return counts


# ---------------------------------------------------------------------------
# Uncomposited SVG capture helper (for scripts like gen_fig_sim_real.py)
# ---------------------------------------------------------------------------
def capture_uncomposited_svg(script_rel: str) -> str:
    """Run a generator script in a subprocess with image.composite_image=False, capturing SVG without touching img/."""
    script_abs = str(ROOT / script_rel)
    with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as tf:
        tmp_svg = tf.name
    try:
        code = f"""
import io, os, sys, runpy, matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["image.composite_image"] = False
sys.path.insert(0, {str(ROOT / "scripts")!r})
os.chdir({str(ROOT)!r})
import matplotlib.figure
orig_savefig = matplotlib.figure.Figure.savefig
def hook(self, fname, *args, **kwargs):
    if str(fname).endswith(".svg") or kwargs.get("format") == "svg":
        # Preserve native tile resolution when capturing uncomposited imshow rasters (e.g., Fig. 7).
        orig_savefig(
            self, {tmp_svg!r}, format="svg",
            dpi=max(600, kwargs.get("dpi") or 0),
            bbox_inches=kwargs.get("bbox_inches"),
            pad_inches=kwargs.get("pad_inches"),
        )
    # Do not overwrite img/
matplotlib.figure.Figure.savefig = hook
runpy.run_path({script_abs!r}, run_name="__main__")
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "scripts") + os.pathsep + env.get("PYTHONPATH", "")
        res = subprocess.run(["/usr/bin/python3", "-c", code], capture_output=True, text=True, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"Failed uncomposited capture for {script_rel}:\n{res.stderr}\n{res.stdout}")
        return Path(tmp_svg).read_text(encoding="utf-8")
    finally:
        if os.path.exists(tmp_svg):
            os.remove(tmp_svg)


def convert_png_to_slide(slide, img_path: Path, label: str, title: str, img_rel: str) -> Tuple[int, int]:
    """Place a raster PNG figure centered on a slide with matching header & speaker notes."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    avail_w = SLIDE_W_IN - 2 * MARGIN_X_IN
    avail_h = SLIDE_H_IN - MARGIN_TOP_IN - MARGIN_BOT_IN
    scale = min(avail_w / iw, avail_h / ih)
    fig_w_in = iw * scale
    fig_h_in = ih * scale
    off_x_in = MARGIN_X_IN + (avail_w - fig_w_in) / 2.0
    off_y_in = MARGIN_TOP_IN + (avail_h - fig_h_in) / 2.0

    hdr = slide.shapes.add_textbox(Inches(MARGIN_X_IN), Inches(0.16), Inches(avail_w), Inches(0.32))
    hdr.name = "SlideHeader"
    hp = hdr.text_frame.paragraphs[0]
    hdr.text_frame.margin_left = hdr.text_frame.margin_right = hdr.text_frame.margin_top = hdr.text_frame.margin_bottom = 0
    hr = hp.add_run()
    hr.text = f"{label}  —  {title}"
    hr.font.name = "Comic Sans MS"
    hr.font.size = Pt(11)
    hr.font.bold = True
    hr.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
    hr2 = hp.add_run()
    hr2.text = f"   ({Path(img_rel).name}  ·  embedded PNG)"
    hr2.font.name = "Comic Sans MS"
    hr2.font.size = Pt(8.5)
    hr2.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    pic = slide.shapes.add_picture(str(img_path), Inches(off_x_in), Inches(off_y_in), Inches(fig_w_in), Inches(fig_h_in))
    pic.name = Path(img_rel).stem
    slide.notes_slide.notes_text_frame.text = (
        f"{label}: {title}\n"
        f"Source PNG: {img_rel}\n"
        f"Original size: {iw} × {ih} px"
    )
    return iw, ih


def main() -> None:
    parser = argparse.ArgumentParser(description="Export main-body paper figures into editable PPTX.")
    parser.add_argument(
        "--out",
        default="ppt/main_figures_editable.pptx",
        help="Output PPTX path relative to repo root.",
    )
    parser.add_argument(
        "--include-appendix",
        action="store_true",
        help="Also append appendix diagnostic figure slide.",
    )
    args = parser.parse_args()

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)
    blank = prs.slide_layouts[6]

    specs = list(MAIN_FIGURES)
    if args.include_appendix:
        specs.extend(APPENDIX_FIGURES)

    for label, title, asset_rel, uncomp_script in specs:
        slide = prs.slides.add_slide(blank)
        # Ensure clean pure-white background
        bg = slide.background
        bg.fill.solid()
        bg.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        if asset_rel.lower().endswith((".png", ".jpg", ".jpeg")):
            iw, ih = convert_png_to_slide(slide, ROOT / asset_rel, label, title, asset_rel)
            print(f"[{label}] {asset_rel} -> embedded PNG ({iw}x{ih})")
            continue
        if uncomp_script:
            print(f"[{label}] Capturing uncomposited SVG via {uncomp_script} ...")
            svg_text = capture_uncomposited_svg(uncomp_script)
        else:
            svg_text = (ROOT / asset_rel).read_text(encoding="utf-8")
        stats = convert_svg_to_slide(slide, svg_text, label, title, asset_rel)
        print(
            f"[{label}] {asset_rel} -> "
            f"shapes={stats['shapes']}, uses={stats['uses']}, "
            f"images={stats['images']}, texts={stats['texts']} (skipped_bg={stats['skipped_bg']})"
        )

    prs.save(str(out_path))
    print(f"\nSaved editable PPTX: {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
