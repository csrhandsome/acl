"""Generate Figure 2: Dual-Route Cross-Embodiment Retargeting & Data Contract.

Vertically aligned 4-stage abstraction across Route A (articulated dexterous hands)
and Route B (two-finger parallel grippers), reusing real 3D URDF / tactile / UV assets.

User Design Notes:
- Hand icon: use assets/fig2/hand.svg rendered in warm skin tone (#E8D4C5/#A6826B),
  mirrored thumb-left to align with URDF/skeleton orientation and 1-to-1 fingertip mapping.
- Gripper icon (Route B Col 2 & Col 4): use downward-rendered real 3D WSG-50 + GelSight
  Mini from Depth Align (same downward pose, both inner pads colored for mapping/remap).
- Right UV preview: match Figure 1's vertical Mask -> UV flow (remove the 3-Part Data
  Contract card), with MANO UV Mask on top, downward mapping arrow, and split
  UV preview below (center white dashed divider, muted left border, blue right
  highlight border).
- UV Color Remap fingertips: avoid flat/uniform 5-color "nail polish" fills AND
  avoid dark/creepy eyeball-like pad bases; render organic, irregular multi-blob
  contact smudges directly on the skin-toned fingertip (alpha fading to 0 at edges,
  using warm Oranges/YlOrRd on raw input -> soft Greys on uint8 output).
- Col 2 (MANO Align) 3D upgrade: replace the 2D aligned skeleton in Route A
  Pose Alignment with the 3D Sharpa Wave CAD+MANO+heatmap render
  (assets/fig7/dex_01_sharpa.png), and replace the 2D gripper+dashed-hand
  schematic in Route B Static Container with the 3D Robotiq 2F-85 CAD+MANO
  alignment render (assets/gripper2hand/gripper_retarget.png).
- Col 3 (Surface Project) 3D-to-3D mapping upgrade:
  * Route A (Local cKDTree): 3D Sharpa Wave fingertip close-up with local (x,y,z)
    triad, d<=6.5mm dashed circle, & projection rays -> short arrow -> pure 3D
    MANO hand with all 5 fingertips lit by inferno tactile heatmaps.
  * Route B (Barycentric Map): 3D Robotiq 2F-85 jaw-tip close-up with (X,Y,Z)
    skin-frame triad, triangular mesh overlay & vertical projection rays ->
    b0,b1,b2 arrow -> pure 3D MANO hand with only thumb & index lit.
- Col 3 & Route B cleanup: omit b0,b1,b2 label in Barycentric Map and remove the
  bottom italic StandardPad fallback line in Route B (matching Route A's
  compact 32.6 mm lane height).
- User update (Dec 2026): Route A Col 1 (Hand Kinematics / Wrist-centered pose)
  decluttered by removing the right-side tactile dot image and 5 status dots,
  retaining only the Sharpa URDF hand -> 21-kpt skeleton centered symmetrically
  in the card.

Usage:
    uv run --with matplotlib --with numpy --with pillow python scripts/gen_fig2.py
"""
from collections import deque
import os
import re
import sys
import xml.etree.ElementTree as ET

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from palettes import (  # noqa: E402
    DEFAULT_PALETTE, PANEL_BLUE, PANEL_GREEN, EDGE_BLUE, EDGE_GREEN, PANEL_LW,
    SZ_BODY,
    SZ_HEAD,
    SZ_SUB,
    get_theme,
    mix_hex,
    setup_unified_font,
    tint,
)

SKILL_SCRIPTS = os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts")
if not os.path.isdir(SKILL_SCRIPTS):
    SKILL_SCRIPTS = os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts")
sys.path.insert(0, SKILL_SCRIPTS)
from paperkit import Canvas  # noqa: E402

# ---------------------------------------------------------------------------
# Visual system constants (matching Figure 1 progressive spectrum, ACL 156 mm)
# ---------------------------------------------------------------------------
W, H = 156.0, 77.8
T = lambda top_mm: H - top_mm  # noqa: E731

# User guidance: use heavier existing Xplore-LAB palette (DEFAULT_PALETTE) matching Figs 1 & 3
TH = get_theme(DEFAULT_PALETTE)

C_SLATE = TH.slate
C_SLATE_FILL = TH.hero_fill
C_SLATE_SOFT = TH.hero_soft
C_INK = TH.ink
C_MUTED = TH.muted

# Match Figure 1's blue hand route and green gripper route, including outlines.
C_RA_STROKE = "#315B7A"
C_RA_TOP = PANEL_BLUE
C_RA_BOT = PANEL_BLUE

# Hero: Canonical MANO UV Atlas (Deep Slate-Violet, matching TH.frozen)
C_HERO = TH.frozen
C_HERO_TOP = TH.frozen_top
C_HERO_BOT = TH.frozen_bot
C_HERO_FILL = TH.frozen_fill
C_HERO_SOFT = TH.frozen_soft

# Dark green keeps small labels readable on white.
C_EVAL = "#276953"
C_EVAL_TOP = C_EVAL_BOT = PANEL_GREEN
C_EVAL_SOFT = "#A6CEBA"

C_ACCENT = TH.l1
C_ACCENT_SOFT = TH.l1_soft

LW_BASE = 0.6
LW_HERO = 0.85


def _white_bg_to_alpha_tight(arr):
    """Flood-fill outer near-white background to transparent RGBA and crop tightly."""
    h, w = arr.shape[:2]
    is_white = np.all(arr[..., :3] >= 248, axis=-1)
    bg = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if is_white[0, x]:
            bg[0, x] = True
            q.append((0, x))
        if is_white[h - 1, x] and not bg[h - 1, x]:
            bg[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_white[y, 0] and not bg[y, 0]:
            bg[y, 0] = True
            q.append((y, 0))
        if is_white[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and is_white[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = arr[..., :3]
    alpha = arr[..., 3] if arr.shape[2] == 4 else np.full((h, w), 255, dtype=np.uint8)
    rgba[..., 3] = np.where(bg, 0, alpha)
    ys, xs = np.where(rgba[..., 3] > 0)
    return rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def place_rgba_array(cv, rgba, cx, cy, h, z=8):
    """Place an RGBA numpy array centered at (cx, cy) with given height in mm."""
    ih, iw = rgba.shape[:2]
    w = h * (iw / ih)
    cv.ax.imshow(
        rgba,
        extent=[cx - w / 2.0, cx + w / 2.0, cy - h / 2.0, cy + h / 2.0],
        interpolation="bilinear",
        zorder=z,
    )
    return w


def draw_grad_card(cv, x, y, w, h, top_hex, bot_hex, stroke, lw=LW_BASE, radius=1.8, z=2):
    """Draw a rounded card with a crisp flat pastel fill (midpoint of top/bot) + outline.

    User preference: no gradient inside a single box; progression happens across boxes.
    """
    top_rgb = np.array(mcolors.to_rgb(top_hex), dtype=np.float32)
    bot_rgb = np.array(mcolors.to_rgb(bot_hex), dtype=np.float32)
    flat_hex = mcolors.to_hex(0.45 * top_rgb + 0.55 * bot_rgb)
    cv.box(x, y, w, h, fill=flat_hex, stroke=stroke, lw=lw, radius=radius, z=z)


def place_rgba_image(cv, path, cx, cy, w, z=8, alpha=1.0):
    """Place a transparent RGBA PNG directly onto the canvas."""
    im = Image.open(path).convert("RGBA")
    h = w * (im.height / im.width)
    arr = np.asarray(im).copy()
    if alpha < 1.0:
        arr[..., 3] = (arr[..., 3].astype(np.float32) * alpha).astype(np.uint8)
    cv.ax.imshow(
        arr,
        extent=[cx - w / 2.0, cx + w / 2.0, cy - h / 2.0, cy + h / 2.0],
        origin="upper",
        interpolation="lanczos",
        zorder=z,
    )
    return h


def _draw_mini_skeleton(cv, kx, cy, scale, color, dashed=False, rot=0.0):
    """Draw a compact 5-finger 21-keypoint hand skeleton."""
    wrist = (kx, cy - 3.4 * scale)
    fingers = [
        [(-2.3, -1.4), (-3.3, -0.3), (-4.0, 0.7)],
        [(-1.4, -0.5), (-1.7, 1.2), (-1.9, 2.7), (-2.0, 3.8)],
        [(-0.3, -0.4), (-0.3, 1.5), (-0.3, 3.1), (-0.3, 4.3)],
        [(0.8, -0.5), (1.0, 1.2), (1.1, 2.7), (1.2, 3.8)],
        [(1.9, -1.0), (2.3, 0.5), (2.6, 1.8), (2.8, 2.8)],
    ]
    ca, sa = np.cos(rot), np.sin(rot)
    cv.ax.add_patch(Circle(wrist, 0.38, fc=color, ec="white", lw=0.25, zorder=9))
    for f_pts in fingers:
        pts = [wrist]
        for dx, dy in f_pts:
            rx = (dx * ca - dy * sa) * scale
            ry = (dx * sa + dy * ca) * scale
            pts.append((kx + rx, cy + ry))
        for i in range(len(pts) - 1):
            cv.line([pts[i], pts[i + 1]], color=color, lw=0.6, dashed=dashed)
        for j, pt in enumerate(pts[1:]):
            is_tip = (j == len(pts) - 2)
            cv.ax.add_patch(
                Circle(pt, 0.32 if is_tip else 0.24, fc=color, ec="white", lw=0.2, zorder=9)
            )


# ---------------------------------------------------------------------------
# Route A (Articulated Dexterous Hands) — Aligned 4 Macro-Stages
# ---------------------------------------------------------------------------

def draw_route_a_col1_prep(cv, cx, cy):
    """Col 1: Real Sharpa URDF hand -> 21-kpt FK skeleton, centered symmetrically in the card.

    User feedback (Dec 2026): removed the right-side tactile dot preview and 5 status dots
    and centered the Sharpa hand + skeleton pair cleanly inside the Hand Kinematics card.
    """
    place_rgba_image(cv, "assets/fig1/_urdf_sharpa.png", cx=cx - 5.4, cy=cy, w=6.6, z=7, alpha=0.96)
    cv.arrow([(cx - 1.5, cy), (cx + 1.1, cy)], color=C_SLATE, lw=0.55, head=0.7)
    _draw_mini_skeleton(cv, cx + 6.0, cy - 0.4, scale=0.96, color=C_SLATE)


def draw_route_a_col2_align(cv, cx, cy, *, show_parameters=True):
    """Col 2: Inverse bone-vector fit + 11-pt Umeyama: Misaligned skeletons -> 3D Sharpa+MANO."""
    # Left: Misaligned robot (slate) + tilted MANO (dashed blue)
    _draw_mini_skeleton(cv, cx - 8.1, cy - 0.5, scale=0.80, color=C_SLATE)
    _draw_mini_skeleton(cv, cx - 7.0, cy - 0.3, scale=0.72, color=C_HERO, dashed=True, rot=-0.26)
    # Middle arrow: optimization + similarity transform
    cv.arrow([(cx - 3.7, cy - 0.2), (cx - 0.9, cy - 0.2)], color=C_INK, lw=0.6, head=0.75)
    # The compact v7 card puts the parameters in a separate row above both hands.
    if show_parameters:
        cv.text(cx - 2.1, cy + 3.5, "z, s, R, t", size=SZ_SUB, color=C_HERO)
    # Right: Real 3D Sharpa Wave CAD + aligned MANO + fingertip heatmap render
    sharpa_raw = np.asarray(Image.open("assets/fig7/dex_01_sharpa.png"))[295:1465, 220:1280]
    sharpa_rgba = _white_bg_to_alpha_tight(sharpa_raw)
    place_rgba_array(cv, sharpa_rgba, cx=cx + 5.7, cy=cy - 0.3, h=11.6, z=7)


_SVG_HAND_CACHE = {}


def _load_svg_hand_geometry(svg_path="assets/fig2/hand.svg", flip_x=True):
    """Parse assets/fig2/hand.svg into a normalized matplotlib Path centered at (0, 0) with height=1.0."""
    key = (svg_path, flip_x)
    if key in _SVG_HAND_CACHE:
        return _SVG_HAND_CACHE[key]

    root = ET.parse(svg_path).getroot()
    path_el = root.find(".//{http://www.w3.org/2000/svg}path")
    if path_el is None:
        path_el = root.find(".//path")
    d = path_el.attrib["d"]
    tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?", d)

    i = 0
    cur = np.array([0.0, 0.0])
    start = cur.copy()
    verts, codes = [], []
    cmd = None
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        if cmd in ("M", "m"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            cur = np.array([x, y]) if cmd == "M" else cur + np.array([x, y])
            start = cur.copy()
            verts.append(cur.copy())
            codes.append(Path.MOVETO)
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            cur = np.array([x, y]) if cmd == "L" else cur + np.array([x, y])
            verts.append(cur.copy())
            codes.append(Path.LINETO)
        elif cmd in ("C", "c"):
            vals = [float(tokens[i + k]) for k in range(6)]
            i += 6
            base = np.array([0.0, 0.0]) if cmd == "C" else cur
            p1 = base + np.array([vals[0], vals[1]])
            p2 = base + np.array([vals[2], vals[3]])
            p3 = base + np.array([vals[4], vals[5]])
            verts.extend([p1, p2, p3])
            codes.extend([Path.CURVE4, Path.CURVE4, Path.CURVE4])
            cur = p3
        elif cmd in ("Z", "z"):
            verts.append(start.copy())
            codes.append(Path.CLOSEPOLY)
            cur = start.copy()
        else:
            raise ValueError(f"Unsupported SVG path command: {cmd}")

    v = np.asarray(verts, dtype=float)
    # Convert SVG y-down (0..1024) to matplotlib y-up; flip_x puts thumb on the left (right-hand palmar view).
    vx = (1024.0 - v[:, 0]) if flip_x else v[:, 0]
    vy = 1024.0 - v[:, 1]
    v_up = np.column_stack([vx, vy])

    # Normalize using the evaluated curve polygon bounds so height == 1.0 and bbox center == (0, 0).
    poly = Path(v_up, codes).to_polygons()[0]
    cx_raw = 0.5 * (poly[:, 0].min() + poly[:, 0].max())
    cy_raw = 0.5 * (poly[:, 1].min() + poly[:, 1].max())
    h_raw = poly[:, 1].max() - poly[:, 1].min()

    v_norm = (v_up - np.array([cx_raw, cy_raw])) / h_raw
    _SVG_HAND_CACHE[key] = (v_norm, codes, cx_raw, cy_raw, h_raw)
    return _SVG_HAND_CACHE[key]


def _draw_svg_hand(
    cv,
    cx,
    cy,
    height=7.6,
    hand_fc="#E8D4C5",
    hand_ec="#A6826B",
    finger_colors=None,
    pad_ec="none",
    svg_path="assets/fig2/hand.svg",
):
    """Draw the hand from assets/fig2/hand.svg in warm skin tone with aligned fingertip pads.

    Returns a dict mapping each finger name ('thumb', 'index', 'middle', 'ring', 'pinky')
    to its world (x, y) fingertip pad center so connectors can attach accurately.
    """
    v_norm, codes, cx_raw, cy_raw, h_raw = _load_svg_hand_geometry(svg_path, flip_x=True)
    v_world = v_norm * height + np.array([cx, cy])
    hand_patch = PathPatch(
        Path(v_world, codes),
        facecolor=hand_fc,
        edgecolor=hand_ec,
        linewidth=0.48,
        joinstyle="round",
        zorder=6,
    )
    cv.ax.add_patch(hand_patch)

    # Exact fingertip pad centers (in flipped y-up 0..1024 coordinates), width, height, and tilt angle (deg).
    raw_tips = {
        "thumb":  (166.0, 428.0, 82.0, 128.0,  44.0),
        "index":  (387.0, 796.0, 82.0, 130.0,   7.0),
        "middle": (569.0, 882.0, 82.0, 134.0,   0.0),
        "ring":   (736.0, 796.0, 82.0, 130.0, -10.0),
        "pinky":  (858.0, 622.0, 78.0, 124.0, -20.0),
    }

    import matplotlib.pyplot as plt

    tip_centers = {}
    for name, (rx, ry, rw, rh, ang) in raw_tips.items():
        wx = cx + ((rx - cx_raw) / h_raw) * height
        wy = cy + ((ry - cy_raw) / h_raw) * height
        tip_centers[name] = (wx, wy)
        if finger_colors and name in finger_colors:
            spec = finger_colors[name]
            ew = (rw / h_raw) * height
            eh = (rh / h_raw) * height
            if isinstance(spec, dict):
                # Optional faint pad outline only (no dark solid base that looks like eyeballs)
                if pad_ec != "none":
                    pad = Ellipse(
                        (wx, wy),
                        width=ew,
                        height=eh,
                        angle=ang,
                        facecolor="none",
                        edgecolor=pad_ec,
                        linewidth=0.25,
                        alpha=0.45,
                        zorder=8,
                    )
                    pad.set_clip_path(hand_patch)
                    cv.ax.add_patch(pad)

                # Organic, irregular multi-blob contact smudge fading smoothly into skin (alpha -> 0)
                res = 36
                yy, xx = np.mgrid[0:res, 0:res]
                nx = (xx + 0.5) / res * 2.0 - 1.0
                ny = (yy + 0.5) / res * 2.0 - 1.0
                rad = np.deg2rad(ang)
                ca, sa = np.cos(rad), np.sin(rad)
                span = max(ew, eh) * 0.58
                lx = (nx * span * ca + ny * span * sa) / (ew * 0.5)
                ly = (-nx * span * sa + ny * span * ca) / (eh * 0.5)
                inside = (lx ** 2 + ly ** 2) <= 0.92 ** 2

                # Combine 2-3 irregular Gaussian lobes per finger for natural contact shape
                blobs = spec.get("blobs", [(0.0, 0.0, 0.65, 0.60, spec.get("peak", 0.9))])
                field = np.zeros_like(lx)
                for ox, oy, sx, sy, amp in blobs:
                    d2 = ((lx - ox) / sx) ** 2 + ((ly - oy) / sy) ** 2
                    field += amp * np.exp(-d2 * 1.1)
                field = np.clip(field, 0.0, 1.0)

                cmap_name = spec.get("cmap", "inferno")
                cmap = plt.get_cmap(cmap_name)
                if cmap_name == "Greys":
                    # Darker, more prominent grey-dominated contact smudge
                    val = np.clip(0.46 + 0.54 * field, 0.0, 1.0)
                else:
                    # Real CONTACT_LUT (inferno): mostly dark purple-red with warm localized peak
                    val = np.clip(0.18 + 0.76 * field, 0.0, 1.0)
                rgba = cmap(val)
                # Smooth edge falloff near the pad boundary so it blends naturally with skin
                edge_fade = np.clip((0.94 ** 2 - (lx ** 2 + ly ** 2)) / 0.14, 0.0, 1.0)
                rgba[..., 3] = np.where(inside, np.clip(field * 1.65 * edge_fade, 0.0, 0.98), 0.0)
                cv.ax.imshow(
                    rgba,
                    extent=[wx - span, wx + span, wy - span, wy + span],
                    origin="lower",
                    interpolation="bilinear",
                    zorder=9,
                )
            else:
                pad = Ellipse(
                    (wx, wy),
                    width=ew,
                    height=eh,
                    angle=ang,
                    facecolor=spec,
                    edgecolor=pad_ec,
                    linewidth=0.32,
                    zorder=8,
                )
                pad.set_clip_path(hand_patch)
                cv.ax.add_patch(pad)

    return tip_centers


def _draw_color_remap_center(cv, cx, cy):
    """Draw the center color-remap cue: inferno strip / arrow / uint8 grayscale strip."""
    grad = np.linspace(0, 1, 32).reshape(1, -1)
    bw, bh = 3.0, 0.8
    cv.ax.imshow(grad, cmap="inferno", extent=[cx - bw / 2.0, cx + bw / 2.0, cy + 1.0, cy + 1.0 + bh],
                 origin="lower", zorder=7)
    cv.ax.add_patch(Rectangle((cx - bw / 2.0, cy + 1.0), bw, bh, fc="none", ec=C_SLATE, lw=0.35, zorder=8))

    cv.arrow([(cx - 1.8, cy), (cx + 1.8, cy)], color=C_HERO, lw=0.6, head=0.7)

    cv.ax.imshow(grad, cmap="gray", extent=[cx - bw / 2.0, cx + bw / 2.0, cy - 1.0 - bh, cy - 1.0],
                 origin="lower", zorder=7)
    cv.ax.add_patch(Rectangle((cx - bw / 2.0, cy - 1.0 - bh), bw, bh, fc="none", ec=C_SLATE, lw=0.35, zorder=8))


def _build_single_hand_uv(cmap_name="inferno", thumb_index_only=False, nan_grey=False):
    """Build a real 128x128-style single-hand MANO UV RGBA preview from _mano_uv_atlas.png."""
    import matplotlib.pyplot as plt

    uv_raw = np.asarray(Image.open("assets/fig1/_mano_uv_atlas.png"))[:, 512:, :3]
    mask_l = np.asarray(Image.open("assets/fig1/_mano_mask_sample.png"))[:, :512, 0] > 128
    # Enhance raw uint8 preview values so fingertip contact patches read clearly
    val = np.clip((uv_raw.max(axis=-1).astype(np.float32) - 12.0) / 28.0, 0.0, 1.0)
    if thumb_index_only:
        # Keep only the palmar thumb (lower-left) and index (upper-left) contact patches
        yy, xx = np.mgrid[0:512, 0:512]
        ti_region = ((xx < 110) & (yy > 260)) | ((xx < 105) & (yy < 230))
        val = np.where(ti_region, val, 0.0)

    active = (val > 0.06) & mask_l
    rgba = np.zeros((512, 512, 4), dtype=np.uint8)
    # Dark UV canvas (#0F172A) matching the right-hand Stored UV Map
    rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = 15, 23, 42, 255
    if nan_grey:
        # Unobserved MANO hand silhouette marked in muted slate-grey for NaN
        unobs = mask_l & (~active)
        rgba[unobs, :3] = (82, 96, 114)
    else:
        unobs = mask_l & (~active)
        rgba[unobs, :3] = (28, 39, 58)

    cmap = plt.get_cmap(cmap_name)
    col = (cmap(np.clip(0.22 + 0.78 * val, 0.0, 1.0))[..., :3] * 255).astype(np.uint8)
    rgba[active, :3] = col[active]
    return rgba


def _draw_uv_tile(cv, rgba, cx, cy, size, ec, lw=0.5, hatch_nan=False):
    """Draw a square UV map tile centered at (cx, cy) with border."""
    x0, y0 = cx - size / 2.0, cy - size / 2.0
    cv.ax.imshow(rgba, extent=[x0, x0 + size, y0, y0 + size], interpolation="bilinear", zorder=7)
    if hatch_nan:
        cv.ax.add_patch(
            Rectangle((x0, y0), size, size, fc="none", ec="#64748B", lw=0.0, hatch="///", alpha=0.16, zorder=8)
        )
    cv.ax.add_patch(Rectangle((x0, y0), size, size, fc="none", ec=ec, lw=lw, zorder=9))


def _draw_mano_3d_with_tactile(cv, cx, cy, h=11.4, active_fingers=("pinky", "ring", "middle", "index", "thumb")):
    """Place the clean 3D MANO hand and paint inferno tactile heatmaps onto selected fingertips."""
    import matplotlib.pyplot as plt

    mano = np.asarray(Image.open("assets/fig2/_mano_3d_clean.png")).copy()
    ih, iw = mano.shape[:2]
    fg = mano[..., 3] > 128

    # Normalized (x, y_down) centers & radii in pixel space of _mano_3d_clean.png
    tip_specs = {
        "pinky":  (0.042, 0.425, 0.036, 0.055, 0.78),
        "ring":   (0.178, 0.162, 0.038, 0.058, 0.85),
        "middle": (0.335, 0.050, 0.040, 0.060, 0.92),
        "index":  (0.553, 0.095, 0.040, 0.062, 0.95),
        "thumb":  (0.905, 0.618, 0.048, 0.055, 0.98),
    }

    yy, xx = np.mgrid[0:ih, 0:iw].astype(np.float32)
    yy /= ih
    xx /= iw
    cmap = plt.get_cmap("inferno")

    for name in active_fingers:
        tx, ty, rx, ry, amp = tip_specs[name]
        d2 = ((xx - tx) / rx) ** 2 + ((yy - ty) / ry) ** 2
        field = amp * np.exp(-d2 * 1.35)
        alpha_blend = np.clip((field - 0.08) * 1.45, 0.0, 0.92) * fg
        heat_rgb = (cmap(np.clip(0.18 + 0.80 * field, 0.0, 1.0))[..., :3] * 255.0).astype(np.float32)
        for c in range(3):
            mano[..., c] = np.clip(
                (1.0 - alpha_blend) * mano[..., c].astype(np.float32) + alpha_blend * heat_rgb[..., c],
                0, 255,
            ).astype(np.uint8)

    w = h * (iw / ih)
    cv.ax.imshow(
        mano,
        extent=[cx - w / 2.0, cx + w / 2.0, cy - h / 2.0, cy + h / 2.0],
        interpolation="bilinear",
        zorder=7,
    )
    return w


def _draw_xyz_triad(cv, ox, oy, scale=1.5, z=10):
    """Draw a clean 3D (X, Y, Z) coordinate triad without cluttered text labels."""
    # X (warm red/coral), Y (teal/green), Z (blue/indigo)
    cv.arrow([(ox, oy), (ox + scale * 1.05, oy - scale * 0.25)], color="#DC2626", lw=0.65, head=0.45)
    cv.arrow([(ox, oy), (ox - scale * 0.80, oy - scale * 0.60)], color="#0D9488", lw=0.65, head=0.45)
    cv.arrow([(ox, oy), (ox, oy + scale * 1.15)], color="#2563EB", lw=0.65, head=0.45)
    cv.ax.add_patch(Circle((ox, oy), 0.26, fc=C_INK, ec="white", lw=0.2, zorder=z + 1))


def draw_route_a_col3_proj(cv, cx, cy):
    """Col 3: 3D Sharpa fingertip close-up + (x,y,z) triad & rays -> pure 3D MANO (5 tips)."""
    crop = np.asarray(Image.open("assets/fig7/dex_01_sharpa.png"))[320:590, 520:790, :3]
    sz = 8.8
    ix, iy = cx - 5.9, cy - 0.1
    x0, y0 = ix - sz / 2.0, iy - sz / 2.0
    cv.ax.imshow(crop, extent=[x0, x0 + sz, y0, y0 + sz], interpolation="bilinear", zorder=6)
    cv.ax.add_patch(Rectangle((x0, y0), sz, sz, fc="none", ec=C_SLATE_SOFT, lw=0.55, zorder=7))

    # Local dashed acceptance circle (d <= 6.5 mm) & projection rays on fingertip.
    # User feedback (Dec 2026): remove the RGB (x, y, z) coordinate triad arrows on both
    # Fingertip Map and Barycentric Map close-ups for a cleaner visual presentation.
    fx, fy = ix + 0.5, iy + 0.4
    cv.ax.add_patch(Circle((fx, fy), 2.05, fc="none", ec=C_ACCENT, lw=0.75, ls="--", zorder=8))
    # Short projection rays from teal sensor surface to orange MANO patch
    for dx in (-0.85, 0.0, 0.85):
        cv.line([(fx + dx, fy + 1.45), (fx + dx * 0.75, fy + 0.35)], color=C_ACCENT, lw=0.5, dashed=True)

    cv.arrow([(cx - 1.3, cy), (cx + 0.5, cy)], color=C_RA_STROKE, lw=0.6, head=0.7)
    _draw_mano_3d_with_tactile(
        cv, cx + 6.0, cy - 0.1, h=11.4,
        active_fingers=("pinky", "ring", "middle", "index", "thumb"),
    )


def draw_route_a_col4_export(cv, cx, cy):
    """Col 4: Real single-hand 128x128 MANO UV (5-finger): inferno -> uint8 white/gray."""
    uv_inf = _build_single_hand_uv(cmap_name="inferno", thumb_index_only=False, nan_grey=False)
    uv_u8 = _build_single_hand_uv(cmap_name="gray", thumb_index_only=False, nan_grey=False)
    _draw_uv_tile(cv, uv_inf, cx - 6.8, cy, size=7.6, ec="#64748B", lw=0.45)
    _draw_color_remap_center(cv, cx, cy)
    _draw_uv_tile(cv, uv_u8, cx + 6.8, cy, size=7.6, ec="#64748B", lw=0.45)


# ---------------------------------------------------------------------------
# Route B (Two-Finger Parallel Grippers) — Aligned 4 Macro-Stages
# ---------------------------------------------------------------------------

def draw_route_b_col1_prep(cv, cx, cy):
    """Col 1: Real 3D parallel gripper + zoom callout to 3 visuo-tactile thumbnails (from Fig. 1 v2).

    User feedback (Dec 2026): removed the "Flip only" box and replaced the 2-thumbnail layout
    with the GelSight Mini + WSG-50 zoom-callout trio (_tactile_dot, _tactile_grating, _tactile_force)
    used in fig1_overview_v2.
    """
    gx = cx - 5.5
    wg = 9.4
    hg = place_rgba_image(cv, "assets/fig1/_urdf_gelsight.png", cx=gx, cy=cy, w=wg, z=8, alpha=0.98)

    x0 = gx - wg / 2.0
    y0 = cy - hg / 2.0

    # Callout zoom triangle from the visible left 3D GelSight pad halo to contact thumbnails
    tx0, ty0 = x0 + 0.44 * wg, y0 + 0.83 * hg
    cv.ax.add_patch(
        Polygon(
            [(tx0, ty0), (cx + 2.25, cy + 4.45), (cx + 2.25, cy - 0.15)],
            fc=C_HERO_SOFT, alpha=0.35, ec=C_HERO, lw=0.35, zorder=7,
        )
    )

    cv.image("assets/fig1/_tactile_dot.png", cx=cx + 4.9, cy=cy + 2.2, w=4.9, z=9, knockout_white=True, crop=False)
    cv.image("assets/fig1/_tactile_grating.png", cx=cx + 2.2, cy=cy - 2.7, w=4.5, z=9, knockout_white=True, crop=False)
    cv.image("assets/fig1/_tactile_force.png", cx=cx + 7.6, cy=cy - 2.7, w=4.5, z=9, knockout_white=True, crop=False)


def draw_route_b_col2_align(cv, cx, cy):
    """Col 2: Static 778-vertex MANO container (3D Robotiq 2F-85 CAD + MANO alignment)."""
    grip_raw = np.asarray(Image.open("assets/gripper2hand/gripper_retarget.png"))[600:1480, 3870:4890]
    grip_rgba = _white_bg_to_alpha_tight(grip_raw)
    place_rgba_array(cv, grip_rgba, cx=cx, cy=cy - 0.1, h=13.4, z=7)


def draw_route_b_col3_proj(cv, cx, cy):
    """Col 3: 3D Robotiq jaw-tip close-up + (X,Y,Z) skin triad & mesh rays -> pure 3D MANO."""
    crop = np.asarray(Image.open("assets/gripper2hand/gripper_retarget.png"))[960:1360, 4440:4840, :3]
    sz = 8.8
    ix, iy = cx - 5.9, cy - 0.1
    x0, y0 = ix - sz / 2.0, iy - sz / 2.0
    cv.ax.imshow(crop, extent=[x0, x0 + sz, y0, y0 + sz], interpolation="bilinear", zorder=6)
    cv.ax.add_patch(Rectangle((x0, y0), sz, sz, fc="none", ec=C_EVAL_SOFT, lw=0.55, zorder=7))

    # User feedback (Dec 2026): removed the (X, Y, Z) coordinate triad arrows on the upper jaw,
    # as well as the crimson dashed vertical projection rays, highlighted pink triangle, and
    # orange contact dot on the lower jaw close-up; keep only the subtle white triangular mesh.
    # Semi-transparent triangular mesh overlay on the lower jaw-tip contact pad
    pts = [
        (ix - 0.7, iy - 0.35),
        (ix + 1.2, iy + 0.25),
        (ix + 2.8, iy - 0.75),
        (ix - 0.2, iy - 2.3),
        (ix + 2.0, iy - 2.5),
        (ix + 0.95, iy - 1.15),
    ]
    tris = [(0, 1, 5), (1, 2, 5), (0, 3, 5), (3, 4, 5), (2, 4, 5)]
    for a, b, c in tris:
        poly = Polygon(
            [pts[a], pts[b], pts[c]],
            fc="white",
            alpha=0.14,
            ec="white",
            lw=0.45,
            zorder=8,
        )
        cv.ax.add_patch(poly)

    cv.arrow([(cx - 1.3, cy), (cx + 0.5, cy)], color=C_EVAL, lw=0.6, head=0.7)

    _draw_mano_3d_with_tactile(
        cv, cx + 6.0, cy - 0.1, h=11.4,
        active_fingers=("index", "thumb"),
    )


def draw_route_b_col4_export(cv, cx, cy):
    """Col 4: Real single-hand 128x128 MANO UV (thumb+index): inferno -> uint8 white/gray."""
    uv_inf = _build_single_hand_uv(cmap_name="inferno", thumb_index_only=True, nan_grey=False)
    uv_u8 = _build_single_hand_uv(cmap_name="gray", thumb_index_only=True, nan_grey=False)
    _draw_uv_tile(cv, uv_inf, cx - 6.8, cy, size=7.6, ec="#64748B", lw=0.45)
    _draw_color_remap_center(cv, cx, cy)
    _draw_uv_tile(cv, uv_u8, cx + 6.8, cy, size=7.6, ec="#64748B", lw=0.45)


def draw():
    uv_path = "assets/fig1/_mano_uv_atlas.png"
    mask_path = "assets/fig1/_mano_mask_sample.png"

    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    # Apply Comic Sans MS after Canvas resets the font defaults.
    setup_unified_font()

    stage_xs = [4.0, 30.8, 57.6, 84.4]
    stage_w = 24.4

    # -----------------------------------------------------------------------
    # Shared 4-Stage Column Header Bar (top = 1.6..6.4)
    # -----------------------------------------------------------------------
    col_headers = [
        "1. Input Prep",
        "2. MANO Align",
        "3. Surface Project",
        "4. UV Export",
    ]
    # Stepped left-to-right deep cerulean -> deep slate-violet header pills
    hdr_pal = [
        (tint(mix_hex(C_RA_STROKE, C_HERO, t), 0.76),
         tint(mix_hex(C_RA_STROKE, C_HERO, t), 0.86),
         mix_hex(C_RA_STROKE, C_HERO, t),
         mix_hex(C_RA_STROKE, C_HERO, t))
        for t in (0.0, 0.33, 0.67, 1.0)
    ]
    for i, (sx, hdr, (htop, hbot, hst, htxt)) in enumerate(zip(stage_xs, col_headers, hdr_pal)):
        draw_grad_card(cv, sx, T(6.4), stage_w, 4.8, htop, hbot, hst, lw=0.5, radius=1.0, z=4)
        cv.text(sx + stage_w / 2.0, T(4.0), hdr, size=SZ_BODY, weight="bold", color=htxt)
        if i < 3:
            cv.arrow([(sx + stage_w + 0.2, T(4.0)), (stage_xs[i + 1] - 0.2, T(4.0))],
                     color=htxt, lw=0.55, head=0.9)

    # -----------------------------------------------------------------------
    # Top Lane: Route A - Articulated Dexterous Hands (Soft Sky Blue)
    # -----------------------------------------------------------------------
    draw_grad_card(cv, 2.0, T(40.6), 110.0, 32.6, C_RA_TOP, C_RA_BOT, EDGE_BLUE, lw=PANEL_LW, radius=2.0, z=2)
    cv.text(57.0, T(10.8), "Route A: Articulated Dexterous Hands", size=SZ_HEAD, weight="bold", color=C_RA_STROKE)
    # Shared skeleton legend in Route A header (above Col 1 & Col 2) to unify URDF FK and Pose Alignment encodings.
    ly_leg = T(10.8)
    cv.line([(4.6, ly_leg), (7.6, ly_leg)], color=C_SLATE, lw=0.75)
    cv.ax.add_patch(Circle((6.1, ly_leg), 0.34, fc=C_SLATE, ec="white", lw=0.2, zorder=9))
    cv.text(8.3, ly_leg, "Robot", size=SZ_SUB, color=C_SLATE, weight="bold", ha="left")
    cv.line([(16.8, ly_leg), (19.8, ly_leg)], color=C_HERO, lw=0.75, dashed=True)
    cv.ax.add_patch(Circle((18.3, ly_leg), 0.34, fc=C_HERO, ec="white", lw=0.2, zorder=9))
    cv.text(20.5, ly_leg, "MANO", size=SZ_SUB, color=C_HERO, weight="bold", ha="left")

    # Use manuscript terminology for geometric alignment, observation validity, and quantization.
    a_titles = ["Hand Kinematics", "Pose Alignment", "Fingertip Map", "UV Quantization"]
    a_captions = [
        ("Wrist-centered pose", C_INK),
        ("Unit bone directions", C_HERO),
        ("Local sensor frame", C_INK),
        ("128² UV map · 8-bit", C_INK),
    ]
    a_drawers = [draw_route_a_col1_prep, draw_route_a_col2_align, draw_route_a_col3_proj, draw_route_a_col4_export]

    for i, (sx, title, (cap, cap_col), fn) in enumerate(zip(stage_xs, a_titles, a_captions, a_drawers)):
        cv.box(sx, T(38.8), stage_w, 25.0, fill="white", stroke=C_SLATE_SOFT, lw=0.5, radius=1.4, z=4)
        cv.text(sx + stage_w / 2.0, T(16.2), title, size=SZ_BODY, weight="bold", color=C_RA_STROKE)
        fn(cv, sx + stage_w / 2.0, T(26.3))
        cv.text(sx + stage_w / 2.0, T(36.4), cap, size=SZ_SUB, color=cap_col)
        if i < 3:
            cv.arrow([(sx + stage_w, T(26.3)), (stage_xs[i + 1], T(26.3))], color=C_RA_STROKE, lw=LW_BASE, head=1.1)

    # -----------------------------------------------------------------------
    # Bottom Lane: Route B - Two-Finger Parallel Grippers (Soft Green)
    # -----------------------------------------------------------------------
    draw_grad_card(cv, 2.0, T(75.8), 110.0, 32.8, C_EVAL_TOP, C_EVAL_BOT, EDGE_GREEN, lw=PANEL_LW, radius=2.0, z=2)
    cv.text(57.0, T(45.8), "Route B: Two-Finger Parallel Grippers", size=SZ_HEAD, weight="bold", color=C_EVAL)

    # Use the same quantization label in both routes.
    b_titles = ["Depth Maps", "Static MANO", "Barycentric Map", "UV Quantization"]
    b_captions = [
        ("Continuous depth", C_INK),
        ("Thumb/index surfaces", C_EVAL),
        ("Observed texels only", C_INK),
        ("128² UV map · 8-bit", C_INK),
    ]
    b_drawers = [draw_route_b_col1_prep, draw_route_b_col2_align, draw_route_b_col3_proj, draw_route_b_col4_export]

    for i, (sx, title, (cap, cap_col), fn) in enumerate(zip(stage_xs, b_titles, b_captions, b_drawers)):
        cv.box(sx, T(74.0), stage_w, 25.0, fill="white", stroke=C_EVAL_SOFT, lw=0.5, radius=1.4, z=4)
        cv.text(sx + stage_w / 2.0, T(51.4), title, size=SZ_BODY, weight="bold", color=C_EVAL)
        fn(cv, sx + stage_w / 2.0, T(61.5))
        cv.text(sx + stage_w / 2.0, T(71.6), cap, size=SZ_SUB, color=cap_col)
        if i < 3:
            cv.arrow([(sx + stage_w, T(61.5)), (stage_xs[i + 1], T(61.5))], color=C_EVAL, lw=LW_BASE, head=1.1)

    # -----------------------------------------------------------------------
    # Merge Bus -> Right Hero Column
    # -----------------------------------------------------------------------
    cv.line([(112.0, T(24.3)), (114.6, T(24.3))], color=C_RA_STROKE, lw=LW_BASE)
    cv.line([(112.0, T(61.1)), (114.6, T(61.1))], color=C_EVAL, lw=LW_BASE)
    cv.line([(114.6, T(24.3)), (114.6, T(61.1))], color=C_HERO, lw=LW_BASE)
    cv.arrow([(114.6, T(42.7)), (117.5, T(42.7))], color=C_HERO, lw=LW_HERO, head=1.4)

    # -----------------------------------------------------------------------
    # Right Column (HERO): Unified 128x256 UV Atlas (x = 117.5..154.0, Cobalt gradient)
    # -----------------------------------------------------------------------
    draw_grad_card(cv, 117.5, T(75.8), 36.5, 67.8, C_HERO_TOP, C_HERO_BOT, C_HERO, lw=LW_HERO, radius=2.2, z=3)
    cv.text(135.75, T(13.2), "Unified 128 × 256", size=SZ_HEAD, weight="bold", color=C_HERO)
    cv.text(135.75, T(17.2), "Canonical MANO UV Atlas", size=SZ_BODY, weight="bold", color=C_INK)

    # Step 1: MANO UV Validity Mask (symmetric centered label + arrow matching Fig 1)
    cv.image(mask_path, cx=135.75, cy=T(28.0), w=25.6, z=8, knockout_white=False, crop=False)
    cv.ax.add_patch(
        Rectangle((135.75 - 12.8, T(28.0) - 6.4), 25.6, 12.8, fc="none", ec=C_RA_STROKE, lw=0.45, zorder=9)
    )
    cv.text(135.75, T(36.8), "MANO UV Mask", size=SZ_SUB, weight="bold", color=C_INK)
    cv.arrow([(135.75, T(39.0)), (135.75, T(44.2))], color=C_HERO, lw=LW_HERO, head=1.3)

    # Step 2: Bimanual UV Maps (split Left = Hand Layout vs. Right = Stored UV Map)
    uv_w, uv_h = 32.0, 16.0
    uv_cy = T(57.5)
    uv_x0 = 135.75 - uv_w / 2.0
    uv_y0 = uv_cy - uv_h / 2.0

    cv.text(135.75 - uv_w / 4.0, T(47.0), "Hand Layout", size=SZ_SUB, color=C_MUTED)
    cv.text(135.75 + uv_w / 4.0, T(47.0), "Contact Map", size=SZ_SUB, weight="bold", color=C_HERO)

    cv.image(uv_path, cx=135.75, cy=uv_cy, w=uv_w, z=8, knockout_white=False, crop=False)
    cv.ax.add_patch(
        Rectangle((uv_x0, uv_y0), uv_w / 2.0, uv_h, fc="none", ec=C_RA_STROKE, lw=0.45, zorder=9)
    )
    cv.ax.add_patch(
        Rectangle((135.75, uv_y0), uv_w / 2.0, uv_h, fc="none", ec=C_HERO, lw=0.75, zorder=10)
    )
    cv.ax.plot([135.75, 135.75], [uv_y0, uv_y0 + uv_h], color="white", lw=0.5, ls="--", alpha=0.75, zorder=11)
    # User guidance: omit the frame-rate claim from the figure.
    cv.text(135.75, T(71.6), "128 × 128 per hand", size=SZ_SUB, color=C_INK)

    # -----------------------------------------------------------------------
    # Geometric audits & export (SVG + PNG, no PDF per AGENTS.md)
    # -----------------------------------------------------------------------
    overlaps = cv.overlaps()
    text_ov = cv.text_overlaps()
    crossings = cv.wire_crossings()
    print(f"Audits -> overlaps: {len(overlaps)}, text_overlaps: {len(text_ov)}, wire_crossings: {len(crossings)}")
    if overlaps:
        print("  overlaps:", overlaps)
    if text_ov:
        print("  text_overlaps:", text_ov)
    if crossings:
        print("  wire_crossings:", crossings)

    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()

    os.makedirs("img", exist_ok=True)
    os.makedirs("assets/fig2", exist_ok=True)
    out_stem = "img/fig2_retarget_pipeline_v2"
    cv.save(out_stem, formats=("svg", "png"))
    print(f"Saved: {out_stem}.svg, {out_stem}.png")


if __name__ == "__main__":
    draw()
