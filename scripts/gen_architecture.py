"""Generate Figure 4: Single-column top-down symmetric TouchDojo-0 architecture (PNG + SVG only).

User Design Notes (Dec 2026):
  - Follow the user's uploaded vertical symmetric tree layout (top-to-bottom flow inside
    a single ACL column, 77 mm wide):
      MANO UV Input (top, outside dashed frame)
        -> [TouchDojo-0 dashed frame: Force Encoder -> Latent Tokens (hero)
            -> 3-way symmetric fork into:
               (1) Projection Head -> Contrastive Loss -> L_InfoNCE
               (2) Rec. Decoder -> Reconstructed (w/ UV tile) -> vs. Input UV -> L_rec
               (3) Delta-Frame Decoder -> Predicted Delta -> vs. GT DeltaUV -> L_Delta
            + centered inline legend inside bottom of dashed frame].
  - Do NOT mention ViT anywhere; do NOT write "Stage 1" (title simply "TouchDojo-0").
  - Keep the exact skewed 3D stack FTP-1 UV input visual (assets/fig4/tiles/B_FTP1/gt.png)
    and mini reconstructed UV thumbnail (hyx_cnn_xl.png).
  - Keep minimalist text only: no implementation sublabels (DW-Sep/Pooled MLP/Pixel Shuffle/
    Temporal/dataset caption/X_t-X_{t-1}), no loss sublabels ("Contrastive Loss",
    "vs. Input UV", "vs. GT DeltaUV"), and no Frozen Probing exit.
  - Unified DejaVu Serif 3-tier typography (SZ_HEAD=7.2, SZ_BODY=6.3, SZ_SUB=5.8 pt) at 1:1 scale.
  - No PDF export per repository rules (PNG + SVG only).

Visual System (cs-paper-figure):
  - Placement: ACL single-column 77 mm x 74 mm (exact 1:1 typography at \\columnwidth).
  - Palette (2 hues + neutral slate):
      * Hero Navy-Blue (#1F4E79, tint #E4EFF7): Latent Tokens hero card.
      * Neutral Slate (#44586A / #8395A9, tint #EDF2F7): cards, container, solid arrows.
      * Warm Terracotta (#B65A2A, tint #FAEFE8): dashed 16-frame temporal Delta-Frame branch.
  - Stroke weights (2): LW_BASE = 0.55 pt, LW_HERO = 0.80 pt.
  - Arrow styles (2): solid slate dataflow; dashed terracotta temporal-only branch.
  - Zero wire crossings.

Usage:
    /usr/bin/python3 scripts/gen_architecture.py
"""
from pathlib import Path
import sys

import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D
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

# ACL single-column canvas (77 mm wide x 74 mm tall, exact 1:1 at \columnwidth)
W, H = 77.0, 74.0
CX = W / 2.0  # 38.5 mm exact center axis
cv = Canvas(W, H, family="serif", size=SZ_BODY)
setup_unified_font()

# Palette (matched to paper TouchDojo-0 theme + user's clean reference image)
INK = "#192F43"          # Primary text & strong card outlines
NAVY = "#1F4E79"         # Hero hue (Latent Tokens)
NAVY_BG = "#E4EFF7"      # Pale hero tint for Latent Tokens card
CONTAINER_BG = "#EDF2F7" # Calm pale cool-grey ground inside dashed container
CONTAINER_EC = "#8395A9" # Dashed container border
SLATE = "#44586A"        # Solid wires & secondary strokes
MUTED = "#556879"        # Subtitles & annotations
ORANGE = "#B65A2A"       # Temporal-only (16-frame) Delta-Frame branch accent
ORANGE_BG = "#FAEFE8"    # Soft warm tint for Delta loss pill

# Strict 2 stroke weights
LW_BASE = 0.55
LW_HERO = 0.80


def txt(x, y, s, sz=SZ_SUB, c=INK, b=False, ha="center", va="center", ls=1.20):
    cv.text(x, y, s, size=sz, color=c, weight="bold" if b else "normal",
            ha=ha, va=va, linespacing=ls)


def poly(points, fill, edge="none", z=5, lw_p=LW_BASE):
    cv.ax.add_patch(Polygon(points, fc=fill, ec=edge, lw=lw_p, zorder=z))


def card(x, y, w, h, fc="white", ec=INK, lw=LW_BASE, r=1.4, z=3, ls="-"):
    """Rounded card registered with canvas wire_crossings audits."""
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    cv.ax.add_patch(patch)
    if ls == "-" and h < 45.0:
        cv.solids.append((x, y, w, h, "card", patch))
    return patch


def pill(cx, cy, w, h, label, fc="white", ec=INK, text_c=INK, lw=LW_BASE, sz=SZ_BODY):
    """Stadium-shaped loss pill."""
    r = h / 2.0
    patch = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=4,
    )
    cv.ax.add_patch(patch)
    cv.solids.append((cx - w / 2.0, cy - h / 2.0, w, h, f"pill:{label}", patch))
    txt(cx, cy, label, sz=sz, c=text_c, b=True)


def arrow(pts, c=SLATE, lw=LW_BASE, head=1.05, dash=False, radius=0.8):
    cv.arrow(pts, color=c, lw=lw, head=head, dashed=dash, radius=radius)


def draw_uv_tile(name, x, y_center, w, skew_deg=12.0, z=9):
    """Skewed 128^2 FTP-1 UV input/reconstruction tile matching the previous Fig. 4."""
    arr = np.asarray(Image.open(ROOT / f"assets/fig4/tiles/B_FTP1/{name}.png").convert("RGB"))
    cv.ax.imshow(
        arr,
        extent=(x, x + w, y_center - w / 2.0, y_center + w / 2.0),
        origin="upper",
        zorder=z,
        transform=Affine2D().translate(-x, 0).skew_deg(0, skew_deg).translate(x, 0) + cv.ax.transData,
    )


def draw_uv_stack(cx, y_center, tile_w=7.8):
    """Exact skewed 3D stack of FTP-1 128^2 UV frames from the previous Figure 4."""
    tan12 = np.tan(np.deg2rad(12.0))
    dy = tile_w * tan12
    offsets = [-2.70, -1.80, -0.90]
    x_front = cx - tile_w / 2.0 + 1.35
    y0 = y_center - dy / 2.0 - tile_w / 2.0
    for dx in offsets:
        xt = x_front + dx
        poly(
            [(xt, y0), (xt + tile_w, y0 + dy),
             (xt + tile_w, y0 + tile_w + dy), (xt, y0 + tile_w)],
            "#233345", "white", z=6, lw_p=LW_BASE * 0.72,
        )
    draw_uv_tile("gt", x_front, y_center - dy / 2.0, tile_w, skew_deg=12.0, z=8)


def draw_token_grid_icon(x, y, size=4.6):
    """4x4 spatial latent token grid icon echoing the 16^2 latent cube."""
    cell = size / 4.0
    palette_4 = ["#71ABCB", "#AFDBD2", "#DCEBF4", "#558EB5"]
    for r in range(4):
        for c in range(4):
            cv.ax.add_patch(
                Rectangle(
                    (x + c * cell, y + (3 - r) * cell),
                    cell, cell,
                    facecolor=palette_4[(c + 2 * r) % 4],
                    edgecolor=NAVY, linewidth=0.22, zorder=7,
                )
            )


# ---------------------------------------------------------------------------
# 1. Top Node (outside dashed frame): compact horizontal MANO UV Input card
# ---------------------------------------------------------------------------
IN_W, IN_H = 48.0, 12.2
IN_X, IN_Y = CX - IN_W / 2.0, 61.0   # 14.5 .. 62.5, 61.0 .. 73.2
card(IN_X, IN_Y, IN_W, IN_H, fc="white", ec=INK, lw=LW_BASE, r=1.4)
draw_uv_stack(IN_X + 10.0, IN_Y + IN_H / 2.0 + 0.1, tile_w=7.4)
TXT_CX = IN_X + 31.8
txt(TXT_CX, IN_Y + 8.8, "MANO UV Input", sz=SZ_BODY, c=INK, b=True)
txt(TXT_CX, IN_Y + 5.5, "128 × 128", sz=SZ_SUB, c=INK)
txt(TXT_CX, IN_Y + 2.4, r"$T \in \{1,\,16\}$ frames", sz=SZ_SUB, c=MUTED)

# ---------------------------------------------------------------------------
# 2. Outer Dashed Container: "TouchDojo-0" (no "Stage 1", no ViT)
# ---------------------------------------------------------------------------
CONT_X, CONT_Y, CONT_W, CONT_H = 0.5, 0.8, W - 1.0, 57.6   # 0.5 .. 76.5, 0.8 .. 58.4
card(CONT_X, CONT_Y, CONT_W, CONT_H, fc=CONTAINER_BG, ec=CONTAINER_EC,
     lw=LW_BASE, r=2.0, z=1, ls=(0, (3.2, 2.2)))

txt(CONT_X + 2.6, CONT_Y + CONT_H - 2.8, "TouchDojo-0", sz=SZ_HEAD, c=INK, b=True, ha="left")
txt(
    CONT_X + CONT_W - 2.6, CONT_Y + CONT_H - 2.8,
    r"$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{rec}} + \lambda_1 \mathcal{L}_{\mathrm{InfoNCE}} + \lambda_2 \mathcal{L}_{\Delta}$",
    sz=SZ_SUB, c=INK, ha="right",
)

# ---------------------------------------------------------------------------
# 3. Vertical Backbone Spine: MANO UV Input -> Force Encoder -> Latent Tokens
# ---------------------------------------------------------------------------
ENC_W, ENC_H, ENC_Y = 28.0, 5.8, 47.2   # 24.5 .. 52.5, 47.2 .. 53.0
card(CX - ENC_W / 2.0, ENC_Y, ENC_W, ENC_H, fc="white", ec=INK, lw=LW_BASE, r=1.4)
txt(CX, ENC_Y + ENC_H / 2.0, "Force Encoder", sz=SZ_BODY, c=INK, b=True)

# Clean vertical connector from MANO UV Input (crossing dashed frame) to Force Encoder
cv.ax.plot([CX, CX], [IN_Y, ENC_Y + ENC_H], color=SLATE, lw=LW_BASE, zorder=2)

LAT_W, LAT_H, LAT_Y = 35.6, 10.0, 34.2   # 20.7 .. 56.3, 34.2 .. 44.2
LAT_X = CX - LAT_W / 2.0
card(LAT_X, LAT_Y, LAT_W, LAT_H, fc=NAVY_BG, ec=NAVY, lw=LW_HERO, r=1.4)
draw_token_grid_icon(LAT_X + 3.2, LAT_Y + (LAT_H - 4.4) / 2.0, size=4.4)
LAT_TXT_X = LAT_X + 21.8
txt(LAT_TXT_X, LAT_Y + 7.6, "Latent Tokens", sz=SZ_BODY, c=INK, b=True)
txt(LAT_TXT_X, LAT_Y + 4.7, r"$[B,\,256,\,C]$", sz=SZ_SUB, c=INK)
txt(LAT_TXT_X, LAT_Y + 2.1, r"$(16^2 \times C)$", sz=SZ_SUB, c=NAVY)

arrow([(CX, ENC_Y), (CX, LAT_Y + LAT_H)], c=SLATE, lw=LW_BASE)

# ---------------------------------------------------------------------------
# 4. Symmetric 3-Column Branch Tree (ZERO wire crossings!)
# ---------------------------------------------------------------------------
COL_GAP = 1.7
W1, W2, W3 = 24.4, 21.6, 24.4   # exact L/R symmetry around CX = 38.5 mm!
X2 = CX - W2 / 2.0              # 27.7 .. 49.3 (center 38.5)
X1 = X2 - COL_GAP - W1          # 1.6  .. 26.0 (center 13.8)
X3 = X2 + W2 + COL_GAP          # 51.0 .. 75.4 (center 63.2)
CX1, CX2, CX3 = X1 + W1 / 2.0, CX, X3 + W3 / 2.0

Y_FORK = 31.1                   # horizontal 3-way split bar
Y_B1, H_B1 = 22.6, 5.8          # Row 1: Projection Head / Rec. Decoder / Delta-Frame Decoder

# Solid trunk -> center & left branch; dashed orange elbow -> right branch
cv.ax.plot([CX, CX], [LAT_Y, Y_FORK], color=SLATE, lw=LW_BASE, zorder=2)
arrow([(CX, Y_FORK), (CX1, Y_FORK), (CX1, Y_B1 + H_B1)], c=SLATE, lw=LW_BASE)
arrow([(CX, Y_FORK), (CX, Y_B1 + H_B1)], c=SLATE, lw=LW_BASE)
arrow([(CX, Y_FORK), (CX3, Y_FORK), (CX3, Y_B1 + H_B1)], c=ORANGE, lw=LW_BASE, dash=True)

# Row 1 cards (title-only module cards)
card(X1, Y_B1, W1, H_B1, fc="white", ec=INK, lw=LW_BASE, r=1.4)
txt(CX1, Y_B1 + H_B1 / 2.0, "Projection Head", sz=SZ_BODY, c=INK, b=True)

card(X2, Y_B1, W2, H_B1, fc="white", ec=INK, lw=LW_BASE, r=1.4)
txt(CX2, Y_B1 + H_B1 / 2.0, "Rec. Decoder", sz=SZ_BODY, c=INK, b=True)

card(X3, Y_B1, W3, H_B1, fc="white", ec=ORANGE, lw=LW_BASE, r=1.4)
txt(CX3, Y_B1 + H_B1 / 2.0, r"$\Delta$-Frame Decoder", sz=SZ_BODY, c=INK, b=True)

# Row 2 cards & aligned loss pills (no loss sublabels per user request)
REC_Y, REC_H = 10.6, 10.4       # 10.6 .. 21.0 (center 15.8)
card(X2, REC_Y, W2, REC_H, fc="white", ec=INK, lw=LW_BASE, r=1.4)
txt(CX2, REC_Y + 8.6, "Reconstructed", sz=SZ_BODY, c=INK, b=True)
draw_uv_tile("hyx_cnn_xl", CX2 - 2.1, REC_Y + 4.8, 4.2, skew_deg=12.0, z=8)
txt(CX2, REC_Y + 1.5, "UV (128 × 128)", sz=SZ_SUB, c=MUTED)

PRED_H = 5.8
PRED_Y = REC_Y + (REC_H - PRED_H) / 2.0
card(X3, PRED_Y, W3, PRED_H, fc="white", ec=ORANGE, lw=LW_BASE, r=1.4)
txt(CX3, PRED_Y + PRED_H / 2.0, r"Predicted $\Delta$", sz=SZ_BODY, c=INK, b=True)

# Connectors straight into the top of the 3 stadium loss pills
Y_PILL_CY, PILL_W, PILL_H = 6.2, 18.6, 4.8
PILL_TOP = Y_PILL_CY + PILL_H / 2.0   # 8.6
arrow([(CX1, Y_B1), (CX1, PILL_TOP)], c=SLATE, lw=LW_BASE)
arrow([(CX2, Y_B1), (CX2, REC_Y + REC_H)], c=SLATE, lw=LW_BASE)
arrow([(CX2, REC_Y), (CX2, PILL_TOP)], c=SLATE, lw=LW_BASE)
arrow([(CX3, Y_B1), (CX3, PRED_Y + PRED_H)], c=ORANGE, lw=LW_BASE, dash=True)
arrow([(CX3, PRED_Y), (CX3, PILL_TOP)], c=ORANGE, lw=LW_BASE, dash=True)

# Three aligned stadium loss pills
pill(CX1, Y_PILL_CY, PILL_W, PILL_H, r"$\mathcal{L}_{\mathrm{InfoNCE}}$",
     fc="white", ec=INK, text_c=INK, lw=LW_BASE, sz=SZ_BODY)
pill(CX2, Y_PILL_CY, PILL_W, PILL_H, r"$\mathcal{L}_{\mathrm{rec}}$",
     fc="white", ec=INK, text_c=INK, lw=LW_BASE, sz=SZ_BODY)
pill(CX3, Y_PILL_CY, PILL_W, PILL_H, r"$\mathcal{L}_{\Delta}$",
     fc=ORANGE_BG, ec=ORANGE, text_c=ORANGE, lw=LW_BASE, sz=SZ_BODY)

# ---------------------------------------------------------------------------
# 5. Inline centered legend inside the bottom of the dashed container
# ---------------------------------------------------------------------------
KEY_Y = 2.4
cv.ax.plot([17.5, 22.8], [KEY_Y, KEY_Y], color=SLATE, lw=LW_BASE, zorder=4)
txt(23.8, KEY_Y, "All models", sz=SZ_SUB, c=MUTED, ha="left")
cv.ax.plot([40.0, 45.3], [KEY_Y, KEY_Y], color=ORANGE, lw=LW_BASE, ls=(0, (2.6, 1.8)), zorder=4)
txt(46.3, KEY_Y, "16-frame only", sz=SZ_SUB, c=ORANGE, ha="left")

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
