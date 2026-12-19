"""Generate Figure 4: Single-column encoder architectures (PNG + SVG only, no PDF).

User Design Notes:
  - Remove TouchDojo-SurfaceJEPA completely from Figure 4 (and the paper).
  - Switch Figure 4 from double-column (160 mm) to ACL single-column width (77 mm),
    stacking TouchDojo-0 (top) and TouchDojo-JEPA (bottom) with vertically aligned stages.
  - For TouchDojo-0 (Static vs. Temporal), draw only the different inputs
    (1-frame vs. 16-frame stack) feeding into one shared CNN backbone (3x3 stem -> Residual -> 16x16xC).
  - User feedback (Dec 2026): avoid a solid vertical merge bar between 1 frame and 16 frames
    (which reads like concatenating both inputs together). Use two separate parallel horizontal
    arrows with an explicit "or" label centered between them to clarify they are mutually
    exclusive input configurations sharing the same backbone.
  - Bottom lane contains only TouchDojo-JEPA (16 frames -> 2x16x16 tubelets -> Joint ViT -> 8x128 tokens).
  - Align JEPA hue to Slate-Violet (#7976A3) matching palettes.py slot [2] and gen_fig5.py
    (avoiding collision with Teal #1B9E77 used for TouchDojo-0-Temp in results plots).
  - Unified DejaVu Serif 3-tier typography (SZ_HEAD=7.2, SZ_BODY=6.3, SZ_SUB=5.8 pt).
  - User feedback (Dec 2026): simplify both header banners to just "TouchDojo-0" and "TouchDojo-JEPA";
    tighten vertical height (54 -> 43 mm) for a flatter single-column footprint (~1.8:1 aspect);
    wrap top and bottom sections in two rounded cards filled with lighter tints of their header colors.
  - No PDF export per repository rules (PNG + SVG only).

Usage:
    /usr/bin/python3 scripts/gen_architecture.py
"""
from pathlib import Path
import sys

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

from palettes import SZ_BODY, SZ_HEAD, SZ_SUB, setup_unified_font

for _cand in (
    Path.home() / ".gemini/config/skills/cs-paper-figure/scripts",
    Path.home() / ".agents/skills/cs-paper-figure/scripts",
):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand))
        break
from paperkit import Canvas  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# ACL single-column canvas (77 mm wide x 43 mm tall, compact ~1.8:1 aspect)
W, H = 77.0, 43.0
cv = Canvas(W, H, family="serif", size=SZ_BODY)
setup_unified_font()

# Palette aligned with gen_fig5.py / palettes.py (one meaning per hue across figures)
INK = "#192F43"
BLUE = "#1F4E79"       # TouchDojo-0 (Static & Temporal 2D CNN)
BLUE_BG = "#EDF3F8"    # Pale tint of header blue for top card background
JEPA = "#7976A3"       # TouchDojo-JEPA (Slate-Violet, palettes.py slot [2])
JEPA_BG = "#F0EFF6"    # Pale tint of header slate-violet for bottom card background
JEPA_CELL_LIGHT = "#D7D5E8"
JEPA_CELL_MID = "#A6A3C6"
JEPA_CELL_DARK = "#7976A3"
WARM = "#A64624"       # Masked tubelet highlight
WARM_SOFT = "#F9BB8D"
MUTED = "#4B5F66"

LW_BOX = 0.55
LW_WIRE = 0.60
CARD_R = 1.15
BLK_R = 0.60


def text(x, y, s, sz=SZ_SUB, c=INK, b=False, ha="center", va="center"):
    cv.text(x, y, s, size=sz, color=c, weight="bold" if b else "normal", ha=ha, va=va)


def rect(x, y, w, h, fc, ec="none", lw=LW_BOX, z=5):
    cv.ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def arrow(pts, c=INK, head=1.15):
    cv.arrow(pts, lw=LW_WIRE, color=c, head=head)


def line(pts, c=INK):
    cv.line(pts, lw=LW_WIRE, color=c)


def picture(arr, cx, cy, w, h, z=6):
    cv.ax.imshow(
        arr,
        extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2),
        aspect="auto",
        zorder=z,
        interpolation="lanczos",
    )


def load_uv_right(frame_idx):
    arr = np.asarray(Image.open(ROOT / f"assets/sim_real/frames_0_13s/frame_{frame_idx:04d}.png"))
    crop = arr[149:305, 663:977]
    return crop[:, 157:]


def draw_clip(cx, cy, size=6.2, single=False, z0=6):
    if single:
        picture(load_uv_right(101), cx, cy, size, size, z=z0)
        rect(cx - size / 2, cy - size / 2, size, size, "none", ec=INK, lw=0.35, z=z0 + 1)
    else:
        step = 0.72
        for k, idx in enumerate([86, 93, 101]):
            d = k - 1
            px, py = cx + d * step, cy - d * step
            picture(load_uv_right(idx), px, py, size, size, z=z0 + 2 * k)
            rect(px - size / 2, py - size / 2, size, size, "none", ec=INK, lw=0.32, z=z0 + 2 * k + 1)


def draw_panel_card(x, y, w, h, hdr_h, title, color, body_fc, radius=CARD_R, z=2):
    """Draw a rounded container card filled with a pale header tint and a clipped header bar."""
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=body_fc, edgecolor=color, linewidth=LW_BOX, zorder=z,
    )
    cv.ax.add_patch(card)
    hdr = Rectangle((x, y + h - hdr_h), w, hdr_h, facecolor=color, edgecolor="none", zorder=z + 1)
    hdr.set_clip_path(card)
    cv.ax.add_patch(hdr)
    # Redraw crisp outer border above header fill so corners look razor-sharp
    border = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor="none", edgecolor=color, linewidth=LW_BOX, zorder=z + 2,
    )
    cv.ax.add_patch(border)
    text(x + w / 2, y + h - hdr_h / 2, title, sz=SZ_HEAD, c="white", b=True)


def draw_block(cx, cy, w, h, title, sub, color, fc="white"):
    cv.ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={BLK_R}",
            facecolor=fc, edgecolor=color, linewidth=LW_BOX, zorder=5,
        )
    )
    text(cx, cy + 1.55, title, sz=SZ_BODY, c=color, b=True)
    text(cx, cy - 1.55, sub, sz=SZ_SUB, c=INK)


def draw_token_stack(x, y, w, h, rows=4, cols=6, depth=3, z0=6):
    """Draw a compact slate-violet isometric token matrix stack matching JEPA hue."""
    rng = np.random.default_rng(7)
    dx, dy = 0.75, 0.75
    cw, ch = w / cols, h / rows
    for d in range(depth - 1, -1, -1):
        ox, oy = x + d * dx, y + d * dy
        z = z0 + (depth - d) * 2
        if d == 0:
            for r in range(rows):
                for c in range(cols):
                    v = rng.random()
                    fc = JEPA_CELL_LIGHT if v < 0.45 else (JEPA_CELL_MID if v < 0.80 else JEPA_CELL_DARK)
                    rect(ox + c * cw, oy + r * ch, cw, ch, fc, ec="white", lw=0.25, z=z)
            rect(ox, oy, w, h, "none", ec=JEPA, lw=0.45, z=z + 1)
        else:
            rect(ox, oy, w, h, "#E6E4F2" if d == 1 else "#F3F2F8", ec=JEPA, lw=0.38, z=z)


# ---------------------------------------------------------------------------
# Band 1 (Top): TouchDojo-0 rounded tinted card (mutually exclusive inputs)
# ---------------------------------------------------------------------------
HDR_H = 4.1
CARD_X, CARD_W = 0.7, W - 1.4
draw_panel_card(CARD_X, 19.0, CARD_W, 23.3, HDR_H, "TouchDojo-0", BLUE, BLUE_BG)

# Shared column x-positions (aligned between top and bottom cards)
X_IN = 7.4          # input thumbnail center
X_STEM = 27.6       # col 1 center (3x3 stem / tubelets)
X_BODY = 47.4       # col 2 center (Residual / Joint ViT)
X_OUT_L = 60.4      # col 3 left edge (output tensor/tokens)

# Forked mutually exclusive inputs: single frame (top, 1 ch) OR temporal clip (bottom, 16 ch)
Y_T1 = 31.3         # single-frame input center
Y_T2 = 25.0         # multi-frame input center
Y_CNN = 28.15       # shared CNN backbone midline
BOX_H_CNN = 8.4     # tall enough for two separate parallel input arrows without merging

draw_clip(X_IN, Y_T1, size=4.1, single=True)
text(X_IN, Y_T1 + 4.1, "1 frame", sz=SZ_SUB, c=MUTED)

draw_clip(X_IN, Y_T2, size=3.7, single=False)
text(X_IN, 20.8, "16 frames", sz=SZ_SUB, c=MUTED)

# Two separate parallel arrows (NO vertical merge bar) with explicit "or" between them
Y_ARR_TOP = 30.9
Y_ARR_BOT = 25.4
arrow([(X_IN + 2.3, Y_ARR_TOP), (X_STEM - 7.8, Y_ARR_TOP)], c=BLUE)
text(14.8, Y_ARR_TOP + 1.65, "1 ch", sz=SZ_SUB, c=BLUE)

text(14.8, Y_CNN, "or", sz=SZ_SUB, c=MUTED, b=True)

arrow([(X_IN + 2.8, Y_ARR_BOT), (X_STEM - 7.8, Y_ARR_BOT)], c=BLUE)
text(14.8, Y_ARR_BOT - 1.75, "16 ch", sz=SZ_SUB, c=BLUE)

# Shared CNN stages (white inner blocks pop crisply inside pale tinted card)
draw_block(X_STEM, Y_CNN, 15.2, BOX_H_CNN, "3×3 stem", "1 or 16 ch", BLUE, "white")
arrow([(X_STEM + 7.6, Y_CNN), (X_BODY - 7.7, Y_CNN)], c=BLUE)
draw_block(X_BODY, Y_CNN, 15.2, BOX_H_CNN, "Residual", "DW + 1×1", BLUE, "white")
arrow([(X_BODY + 7.6, Y_CNN), (X_OUT_L - 0.6, Y_CNN)], c=BLUE)

# Output 2D spatial feature map stack (16x16xC)
cv.matrix(X_OUT_L, Y_CNN - 3.6, 8.6, 7.0, rows=6, cols=6, depth=3, r="blue")

# Sub-labels aligned below CNN backbone
text(X_STEM, 20.8, "Stride 2", sz=SZ_SUB, c=MUTED)
text(X_BODY, 20.8, "3 stages", sz=SZ_SUB, c=MUTED)
text(X_OUT_L + 5.2, 20.8, "16×16×C", sz=SZ_SUB, c=MUTED)

# ---------------------------------------------------------------------------
# Band 2 (Bottom): TouchDojo-JEPA rounded tinted card
# ---------------------------------------------------------------------------
draw_panel_card(CARD_X, 0.7, CARD_W, 16.5, HDR_H, "TouchDojo-JEPA", JEPA, JEPA_BG)

Y_J = 8.1

# Input clip (16 bimanual frames)
draw_clip(X_IN, Y_J, size=4.6, single=False)
arrow([(X_IN + 3.4, Y_J), (X_STEM - 7.8, Y_J)], c=JEPA)

# Two-step tubelet grid in JEPA slate-violet with cell-snapped orange masked patch
TUB_W, TUB_H = 12.2, 5.8
TUB_ROWS, TUB_COLS = 4, 6
TUB_X0 = X_STEM - TUB_W / 2 - 0.5
TUB_Y0 = Y_J - TUB_H / 2 - 0.45
cw_t, ch_t = TUB_W / TUB_COLS, TUB_H / TUB_ROWS
for k, d in enumerate([0.0, 1.0]):
    gx, gy = TUB_X0 + d, TUB_Y0 + d
    rect(gx, gy, TUB_W, TUB_H, "white", ec=JEPA, lw=0.45, z=6 + k * 3)
    for c in range(1, TUB_COLS):
        cv.line([(gx + c * cw_t, gy), (gx + c * cw_t, gy + TUB_H)], color=JEPA_CELL_MID, lw=0.30, z=6 + k * 3 + 0.5)
    for r in range(1, TUB_ROWS):
        cv.line([(gx, gy + r * ch_t), (gx + TUB_W, gy + r * ch_t)], color=JEPA_CELL_MID, lw=0.30, z=6 + k * 3 + 0.5)
    # Highlight one 2x1 masked tubelet patch snapped exactly to gridlines
    rect(gx + 2 * cw_t, gy + 1 * ch_t, cw_t * 2, ch_t * 2, WARM_SOFT, ec=WARM, lw=0.48, z=8 + k * 3)

arrow([(X_STEM + 7.6, Y_J), (X_BODY - 7.7, Y_J)], c=JEPA)
draw_block(X_BODY, Y_J, 15.2, 7.0, "Joint ViT", "12 layers", JEPA, "white")
arrow([(X_BODY + 7.6, Y_J), (X_OUT_L - 0.6, Y_J)], c=JEPA)

# Output token matrix stack (8x128 tokens)
draw_token_stack(X_OUT_L, Y_J - 3.3, 11.4, 5.6, rows=4, cols=6, depth=3)

# Sub-labels aligned on one horizontal baseline inside bottom card
Y_J_LBL = 2.45
text(X_IN, Y_J_LBL, "16 frames", sz=SZ_SUB, c=MUTED)
text(X_STEM, Y_J_LBL, "2×16×16", sz=SZ_SUB, c=MUTED)
text(X_BODY, Y_J_LBL, "Space + time", sz=SZ_SUB, c=MUTED)
text(X_OUT_L + 6.4, Y_J_LBL, "8×128 tokens", sz=SZ_SUB, c=MUTED)

# ---------------------------------------------------------------------------
# Geometric audits & export (PNG + SVG only, no PDF per AGENTS.md)
# ---------------------------------------------------------------------------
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
assert not overlaps and not text_ov and not crossings

out_stem = ROOT / "img" / "fig_architecture"
cv.save(str(out_stem), formats=("png", "svg"))
print(f"Saved: {out_stem}.png, {out_stem}.svg")
