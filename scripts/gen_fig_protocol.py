"""Generate Section 4 Figure: Pre-training & Frozen Evaluation Protocol (editable SVG + 600-dpi PNG, no PDF).

User Design Notes:
  - Naming: TouchDojo / TouchDojo-0; name the ViT baseline "ViT" (not "Recon-ViT").
  - Palette (user-guided): unified top-journal SCI palette from Xplore-LAB
    (https://xplore-lab.github.io/palettes/, 第14期 配色 09:
    #87B6A2, #4191C7, #7976A3, #BA5B59, #E39A56, #4B5F66) shared with Fig 1.
    Flat pastel fills (no intra-box gradients): cerulean MANO UV & TouchDojo-0
    hero + sage-teal baselines -> slate-violet Freeze Gate -> terracotta-rose
    Shared Decoder/L0 & warm ochre/gold Standard Probes/L1-L2.
  - Core narrative:
      1. TouchDojo-0 (Ours) pre-trained across XS -> XL scales (validating scaling law).
      2. Strictly decoupled via a vertical Freeze Gate (snowflake) alongside controlled
         and external encoders under shared validity masks & episode splits.
      3. Fair comparison using identical trainable heads (flame): Shared Small Decoder (L0.2)
         and Low-Capacity Probes (L1/L2).
  - No PDF generation per repo rules (PNG + SVG only).

Usage:
    /usr/bin/python3 scripts/gen_fig_protocol.py
"""
import os
import sys

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

for _cand in (
    os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts"),
    os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts"),
):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break
from paperkit import Canvas  # noqa: E402
from palettes import DEFAULT_PALETTE, get_theme  # noqa: E402

# ---------------------------------------------------------------------------
# Visual system constants (matching Fig 1, ACL full-width 156 mm)
# ---------------------------------------------------------------------------
W, H = 156.0, 74.0
T = lambda top_mm: H - top_mm  # top-down mm helper  # noqa: E731

# Unified SCI Palette loaded from scripts/palettes.py (user-guided centralized palette lists)
PALETTE_NAME = DEFAULT_PALETTE  # e.g. "xplore_015_09", "xplore_006_02", "xplore_002_mech"
TH = get_theme(PALETTE_NAME)

C_INK = TH.ink
C_SLATE = TH.slate
C_MUTED = TH.muted
C_RULE = TH.rule

# Controlled & External Baselines
C_BLUE = TH.in_stroke
C_BLUE_FILL = TH.in_fill
C_BLUE_SOFT = TH.in_soft

# Hero: Unified MANO UV & TouchDojo-0
C_INDIGO = TH.hero
C_INDIGO_FILL = TH.hero_fill
C_INDIGO_SOFT = TH.hero_soft

# Freeze Gate
C_LAV = TH.frozen
C_LAV_FILL = TH.frozen_fill
C_LAV_SOFT = TH.frozen_soft

# Shared Decoder & L0 Retention
C_ROSE = TH.warm
C_ROSE_DARK = TH.warm_dark
C_ROSE_FILL = TH.warm_fill
C_ROSE_SOFT = TH.warm_soft

# Standard Probes & L1 Readability
C_ORANGE = TH.l1
C_ORANGE_FILL = TH.l1_fill
C_ORANGE_SOFT = TH.l1_soft

# L2 Generalization
C_AMBER = TH.l2
C_AMBER_FILL = TH.l2_fill
C_AMBER_SOFT = TH.l2_soft

C_FLAME = TH.flame
C_SNOW = TH.snow

LW_BASE = 0.6
LW_HERO = 0.85
SZ_HEAD = 7.6
SZ_BODY = 6.4
SZ_SUB = 5.8


def draw_scaling_staircase(cv, x0, y_base):
    """Draw XS -> XL 5-step ascending encoder blocks + compact scaling law mini-curve."""
    scales = ["XS", "S", "M", "L", "XL"]
    heights = [3.6, 5.2, 7.0, 9.0, 11.0]
    bw = 3.4
    gap = 0.85
    # Lightness ramp within Hero hue for XS -> XL
    fills = list(TH.hero_ramp)
    txt_cols = [C_INDIGO, C_INDIGO, C_INK, "white", "white"]

    for i, (lbl, bh, fc, tc) in enumerate(zip(scales, heights, fills, txt_cols)):
        bx = x0 + i * (bw + gap)
        cv.ax.add_patch(
            FancyBboxPatch(
                (bx, y_base), bw, bh,
                boxstyle="round,pad=0.0,rounding_size=0.35",
                fc=fc, ec=C_INDIGO, lw=0.45, zorder=6,
            )
        )
        cv.text(bx + bw / 2.0, y_base + bh / 2.0, lbl, size=SZ_SUB, weight="bold", color=tc)

    # Compact scaling law mini-plot right beside the staircase (comfortably inside x=64.5)
    px0 = x0 + 5 * (bw + gap) + 1.8
    py0 = y_base + 0.1
    pw, ph = 19.6, 10.9
    cv.ax.add_patch(
        FancyBboxPatch(
            (px0, py0), pw, ph,
            boxstyle="round,pad=0.0,rounding_size=0.6",
            fc="white", ec=C_INDIGO_SOFT, lw=0.5, zorder=5,
        )
    )
    # Mini axes
    ax_l, ax_b = px0 + 2.0, py0 + 1.7
    ax_r, ax_t = px0 + pw - 1.6, py0 + ph - 1.5
    cv.line([(ax_l, ax_b), (ax_l, ax_t)], color=C_SLATE, lw=0.4)
    cv.line([(ax_l, ax_b), (ax_r, ax_b)], color=C_SLATE, lw=0.4)

    # Actual log-scaled param vs. val-loss shape (XS: 2.38e-3 -> XL: 2.5e-4, ~90% drop)
    xs = np.linspace(ax_l + 0.9, ax_r - 0.9, 5)
    ys = ax_b + (ax_t - ax_b) * np.array([0.86, 0.56, 0.36, 0.21, 0.11])
    cv.ax.plot(xs, ys, color=C_INDIGO, lw=0.95, zorder=7)
    for x_pt, y_pt in zip(xs, ys):
        cv.ax.add_patch(Circle((x_pt, y_pt), 0.42, fc=C_INDIGO, ec="white", lw=0.25, zorder=8))

    cv.text(px0 + pw / 2.0 + 1.2, py0 + ph - 2.3, "Val Loss ↓90%", size=SZ_SUB, weight="bold", color=C_INDIGO)
    # Place x-axis label cleanly below the mini-plot box aligned with staircase caption
    cv.text(px0 + pw / 2.0, y_base - 2.3, "Params (0.03M → 3.4M)", size=5.4, color=C_SLATE)


def draw_latent_grid(cv, cx, cy):
    """Draw a compact 2D spatial latent tensor grid icon inside the Freeze Gate."""
    cell = 1.65
    n = 4
    w_tot = n * cell
    x0, y0 = cx - w_tot / 2.0, cy - w_tot / 2.0
    # Subtle violet/indigo intensity pattern
    vals = [
        [0.15, 0.35, 0.75, 0.25],
        [0.20, 0.90, 0.60, 0.15],
        [0.10, 0.45, 0.30, 0.80],
        [0.15, 0.20, 0.50, 0.30],
    ]
    pal = list(TH.frozen_grid)
    for r in range(n):
        for c in range(n):
            v = vals[r][c]
            fc = pal[3] if v > 0.7 else (pal[2] if v > 0.4 else (pal[1] if v > 0.2 else pal[0]))
            cv.ax.add_patch(
                Rectangle(
                    (x0 + c * cell, y0 + (n - 1 - r) * cell), cell, cell,
                    fc=fc, ec=C_LAV, lw=0.35, zorder=6,
                )
            )


def draw_l0_decoder_schematic(cv, cx, cy):
    """Draw Shared Small Decoder (L0.2): latent z -> trapezoid decoder -> reconstructed UV map."""
    lw_s = 0.45
    x0 = cx - 9.2
    # Latent bar z
    cv.ax.add_patch(
        FancyBboxPatch(
            (x0, cy - 2.4), 1.6, 4.8,
            boxstyle="round,pad=0.0,rounding_size=0.25",
            fc=C_LAV_SOFT, ec=C_LAV, lw=lw_s, zorder=6,
        )
    )
    cv.text(x0 + 0.8, cy, "z", size=SZ_SUB, weight="bold", color=C_LAV)
    cv.line([(x0 + 1.6, cy), (x0 + 3.2, cy)], color=C_ROSE, lw=lw_s)

    # Expanding trapezoid decoder
    dec_poly = Polygon(
        [(x0 + 3.2, cy - 1.7), (x0 + 8.6, cy - 3.1), (x0 + 8.6, cy + 3.1), (x0 + 3.2, cy + 1.7)],
        fc="white", ec=C_ROSE, lw=0.6, zorder=6,
    )
    cv.ax.add_patch(dec_poly)
    cv.text(x0 + 5.9, cy, "Dec", size=SZ_SUB, weight="bold", color=C_ROSE_DARK)
    cv.line([(x0 + 8.6, cy), (x0 + 10.4, cy)], color=C_ROSE, lw=lw_s)

    # Mini reconstructed UV contact map
    cv.ax.add_patch(Rectangle((x0 + 10.4, cy - 3.0), 7.8, 6.0, fc=TH.dark_bg, ec=C_ROSE, lw=0.55, zorder=6))
    cv.ax.add_patch(Circle((x0 + 12.8, cy + 0.8), 1.15, fc=TH.accent, alpha=0.92, ec="none", zorder=7))
    cv.ax.add_patch(Circle((x0 + 15.6, cy - 0.7), 0.95, fc=TH.hero_base, alpha=0.90, ec="none", zorder=7))
    cv.ax.add_patch(Circle((x0 + 14.3, cy + 1.5), 0.65, fc=C_ROSE, alpha=0.88, ec="none", zorder=7))


def draw_probe_icons(cv, cx_list, y_icon, y_label):
    """Draw Projected, k-NN, and Attentive probe micro-schematics in warm orange/coral."""
    lw_s = 0.45
    c_proj, c_knn, c_attn = cx_list

    # Col 1: Projected readout
    for dy in (-1.2, 0.0, 1.2):
        cv.ax.add_patch(Circle((c_proj - 1.7, y_icon + dy), 0.3, fc="white", ec=C_SLATE, lw=lw_s, zorder=6))
        cv.line([(c_proj - 1.4, y_icon + dy), (c_proj - 0.4, y_icon)], color=C_MUTED, lw=0.35)
    cv.ax.add_patch(
        FancyBboxPatch(
            (c_proj - 0.4, y_icon - 1.2), 1.1, 2.4,
            boxstyle="round,pad=0.0,rounding_size=0.2",
            fc=C_ORANGE_FILL, ec=C_ORANGE, lw=lw_s, zorder=6,
        )
    )
    cv.line([(c_proj + 0.7, y_icon), (c_proj + 1.45, y_icon)], color=C_ORANGE, lw=lw_s)
    cv.ax.add_patch(Circle((c_proj + 1.75, y_icon), 0.36, fc=C_ORANGE_SOFT, ec=C_ORANGE, lw=lw_s, zorder=7))
    cv.text(c_proj, y_label, "Proj.", size=SZ_SUB, color=C_INK)

    # Col 2: k-NN probe
    cv.ax.add_patch(Circle((c_knn, y_icon), 1.55, fc=C_ORANGE_FILL, ec=C_ORANGE, lw=0.4, ls="--", zorder=5))
    cv.ax.add_patch(Circle((c_knn, y_icon), 0.36, fc=C_ORANGE, ec="none", zorder=7))
    for dx, dy in [(-0.8, 0.7), (0.85, 0.6), (-0.5, -0.9)]:
        cv.ax.add_patch(Circle((c_knn + dx, y_icon + dy), 0.28, fc="white", ec=C_SLATE, lw=lw_s, zorder=6))
    for dx, dy in [(-2.0, -1.25), (1.95, -1.05)]:
        cv.ax.add_patch(Circle((c_knn + dx, y_icon + dy), 0.22, fc=C_ORANGE_SOFT, ec=C_MUTED, lw=0.35, zorder=6))
    cv.text(c_knn, y_label, "k-NN", size=SZ_SUB, color=C_INK)

    # Col 3: Attentive readout
    q_x, q_y = c_attn, y_icon + 1.35
    cv.ax.add_patch(Circle((q_x, q_y), 0.4, fc=C_ORANGE_SOFT, ec=C_ORANGE, lw=lw_s, zorder=7))
    for dx in (-1.55, -0.52, 0.52, 1.55):
        kx, ky = c_attn + dx, y_icon - 1.25
        cv.line([(kx, ky + 0.32), (q_x, q_y - 0.4)], color=C_ORANGE if abs(dx) < 1.0 else C_MUTED, lw=0.4)
        cv.ax.add_patch(Rectangle((kx - 0.3, ky - 0.36), 0.6, 0.68, fc="white", ec=C_SLATE, lw=lw_s, zorder=6))
    cv.text(c_attn, y_label, "Attn.", size=SZ_SUB, color=C_INK)


def draw():
    os.makedirs("img", exist_ok=True)
    os.makedirs("assets/fig_protocol", exist_ok=True)

    cv = Canvas(W, H, family="serif", size=SZ_BODY)

    # -----------------------------------------------------------------------
    # Column Headers (Left -> Center -> Right)
    # -----------------------------------------------------------------------
    cv.text(41.0, T(3.8), "1. Encoder Pre-training & Scaling", size=SZ_HEAD, weight="bold", color=C_INDIGO)
    cv.text(77.0, T(3.8), "2. Freeze Gate", size=SZ_HEAD, weight="bold", color=C_LAV)
    cv.text(122.0, T(3.8), "3. Standardized Trainable Readout & Fair Comparison", size=SZ_HEAD, weight="bold", color=C_ROSE_DARK)

    # -----------------------------------------------------------------------
    # Left Input Strip: Unified MANO UV Corpus (x = 2.0..14.0) — Hero Cerulean matching Fig 1
    # -----------------------------------------------------------------------
    cv.box(2.0, T(65.5), 12.2, 58.0, fill=C_INDIGO_FILL, stroke=C_INDIGO, lw=LW_BASE, radius=1.8, z=3)
    cv.text(8.1, T(13.0), "Unified", size=SZ_BODY, weight="bold", color=C_INDIGO)
    cv.text(8.1, T(16.2), "MANO UV", size=SZ_BODY, weight="bold", color=C_INDIGO)
    cv.text(8.1, T(19.6), "6 Corpora", size=SZ_SUB, color=C_MUTED)

    # Embed real MANO UV mask thumbnail vertically stacked with real UV map thumbnail
    cv.image("assets/fig1/_mano_mask_sample.png", cx=8.1, cy=T(29.0), w=9.8, z=8, knockout_white=False, crop=False)
    cv.ax.add_patch(Rectangle((8.1 - 4.9, T(29.0) - 2.45), 9.8, 4.9, fc="none", ec=C_INDIGO, lw=0.4, zorder=9))
    cv.text(8.1, T(33.8), "Valid Mask", size=5.4, color=C_SLATE)

    cv.image("assets/fig1/_mano_uv_atlas.png", cx=8.1, cy=T(44.5), w=9.8, z=8, knockout_white=False, crop=False)
    cv.ax.add_patch(Rectangle((8.1 - 4.9, T(44.5) - 2.45), 9.8, 4.9, fc="none", ec=C_INDIGO, lw=0.45, zorder=9))
    cv.text(8.1, T(49.5), "128 × 256", size=5.4, weight="bold", color=C_INK)
    cv.text(8.1, T(52.5), "30 FPS", size=5.4, color=C_MUTED)

    cv.rule(3.6, 12.6, T(56.0), lw=0.4, color=C_INDIGO_SOFT)
    cv.text(8.1, T(59.4), "Episode", size=5.4, weight="bold", color=C_INDIGO)
    cv.text(8.1, T(62.4), "Splits", size=5.4, color=C_SLATE)

    # -----------------------------------------------------------------------
    # Stage 1 (x = 17.5..64.5, w = 47.0): Ours (Hero) + Baselines / External
    # -----------------------------------------------------------------------
    # Top Hero Lane: TouchDojo-0 (Ours) — XS -> XL Scaling Law
    cv.box(17.5, T(35.0), 47.0, 27.5, fill=C_INDIGO_FILL, stroke=C_INDIGO, lw=LW_HERO, radius=2.0, z=3)
    cv.text(19.6, T(10.8), "TouchDojo-0 (Ours)", size=SZ_BODY, weight="bold", color=C_INDIGO, ha="left")
    cv.icon_flame(51.8, T(10.8), 2.3, color=C_FLAME)
    cv.text(53.7, T(10.8), "Pre-train", size=SZ_SUB, weight="bold", color=C_FLAME, ha="left")
    cv.text(19.6, T(14.0), "2D Spatial-Latent Encoder · Scaling Law Validation", size=SZ_SUB, color=C_MUTED, ha="left")
    draw_scaling_staircase(cv, 19.6, T(30.4))
    cv.text(30.0, T(32.7), "XS → XL capacity ramp", size=5.4, color=C_SLATE)

    # Bottom Lane: Controlled & External Encoders
    cv.box(17.5, T(65.5), 47.0, 28.0, fill=C_BLUE_FILL, stroke=C_BLUE, lw=LW_BASE, radius=2.0, z=3)
    cv.text(19.6, T(40.6), "Controlled & External Encoders", size=SZ_BODY, weight="bold", color=C_INK, ha="left")

    # Left white sub-card: Controlled Baselines
    cv.box(19.3, T(63.4), 21.4, 20.0, fill="white", stroke=C_BLUE_SOFT, lw=0.5, radius=1.3, z=4)
    cv.icon_flame(21.4, T(46.2), 2.0, color=C_FLAME)
    cv.text(23.1, T(46.2), "UV Pre-trained", size=SZ_SUB, weight="bold", color=C_BLUE, ha="left")
    cv.rule(20.7, 39.3, T(48.7), lw=0.4, color=C_RULE)
    cv.text(21.0, T(51.8), "• Sharpa CNN (512d)", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(21.0, T(55.5), "• ViT (512d)", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(21.0, T(59.2), "• JEPA (1f / 16f)", size=SZ_SUB, color=C_INK, ha="left")

    # Right white sub-card: External & Non-learned
    cv.box(41.9, T(63.4), 20.8, 20.0, fill="white", stroke=C_BLUE_SOFT, lw=0.5, radius=1.3, z=4)
    cv.text(52.3, T(46.2), "External / Baselines", size=SZ_SUB, weight="bold", color=C_SLATE)
    cv.rule(43.3, 61.3, T(48.7), lw=0.4, color=C_RULE)
    cv.text(43.6, T(51.8), "• LingBot-Touch", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(43.6, T(55.5), "• AnyTouch2 / Sparsh", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(43.6, T(59.2), "• Raw / PCA / Rand.", size=SZ_SUB, color=C_MUTED, ha="left")

    # Arrows: Unified MANO UV -> Stage 1 lanes
    cv.arrow([(14.2, T(21.2)), (17.5, T(21.2))], color=C_INDIGO, lw=LW_HERO, head=1.3)
    cv.arrow([(14.2, T(51.5)), (17.5, T(51.5))], color=C_BLUE, lw=LW_BASE, head=1.3)

    # -----------------------------------------------------------------------
    # Stage 2 (x = 68.5..85.5, w = 17.0): Freeze Gate & Offline Feature Cache
    # -----------------------------------------------------------------------
    cv.box(68.5, T(65.5), 17.0, 58.0, fill=C_LAV_FILL, stroke=C_LAV, lw=LW_HERO, radius=2.0, dashed=True, z=3)
    cv.icon_snow(77.0, T(12.2), 3.1, color=C_SNOW, lw=0.6)
    cv.text(77.0, T(17.4), "Freeze", size=SZ_BODY, weight="bold", color=C_LAV)
    cv.text(77.0, T(20.6), "Weights", size=SZ_BODY, weight="bold", color=C_LAV)

    cv.rule(70.5, 83.5, T(24.0), lw=0.45, color=C_LAV_SOFT)

    cv.text(77.0, T(27.8), "Offline Latent", size=SZ_SUB, weight="bold", color=C_INK)
    draw_latent_grid(cv, 77.0, T(35.6))
    cv.text(77.0, T(42.2), "z (frozen)", size=SZ_SUB, color=C_LAV, style="italic")

    cv.rule(70.5, 83.5, T(45.8), lw=0.45, color=C_LAV_SOFT)

    cv.text(77.0, T(49.6), "Shared Protocol", size=SZ_SUB, weight="bold", color=C_INK)
    cv.text(77.0, T(53.4), "• Identical Inputs", size=5.5, color=C_SLATE)
    cv.text(77.0, T(56.8), "• Validity Masks", size=5.5, color=C_SLATE)
    cv.text(77.0, T(60.2), "• Episode Splits", size=5.5, color=C_SLATE)

    # Arrows: Stage 1 -> Freeze Gate
    cv.arrow([(64.5, T(21.2)), (68.5, T(21.2))], color=C_INDIGO, lw=LW_HERO, head=1.3)
    cv.arrow([(64.5, T(51.5)), (68.5, T(51.5))], color=C_BLUE, lw=LW_BASE, head=1.3)

    # -----------------------------------------------------------------------
    # Stage 3 (x = 90.0..154.0): Shared Trainable Heads (Flame) -> L0 / L1 / L2
    # -----------------------------------------------------------------------
    # Top Branch: L0 Shared Small Decoder (x = 90.0..118.5, top = 7.5..33.0)
    cv.box(90.0, T(33.0), 28.5, 25.5, fill=C_ROSE_FILL, stroke=C_ROSE, lw=LW_BASE, radius=2.0, z=3)
    cv.icon_flame(93.4, T(11.0), 2.5, color=C_FLAME)
    cv.text(105.6, T(11.0), "Shared Decoder", size=SZ_BODY, weight="bold", color=C_ROSE_DARK)
    cv.rule(92.0, 116.5, T(14.0), lw=0.45, color=C_ROSE_SOFT)
    draw_l0_decoder_schematic(cv, 104.25, T(21.8))
    cv.text(104.25, T(29.8), "L0.2 Unified · L0.1 Native", size=SZ_SUB, color=C_SLATE)

    # Bottom Branch: L1/L2 Low-Capacity Probes (x = 90.0..118.5, top = 36.5..65.5)
    cv.box(90.0, T(65.5), 28.5, 29.0, fill=C_ORANGE_FILL, stroke=C_ORANGE, lw=LW_BASE, radius=2.0, z=3)
    cv.icon_flame(93.4, T(40.0), 2.5, color=C_FLAME)
    cv.text(105.6, T(40.0), "Standard Probes", size=SZ_BODY, weight="bold", color=C_ORANGE)
    cv.rule(92.0, 116.5, T(43.2), lw=0.45, color=C_ORANGE_SOFT)
    draw_probe_icons(cv, [95.2, 104.25, 113.3], T(50.0), T(55.6))
    cv.rule(92.0, 116.5, T(58.5), lw=0.4, color=C_ORANGE_SOFT)
    cv.text(104.25, T(62.0), "≥ 3 seeds · 95% bootstrap CI", size=SZ_SUB, color=C_SLATE)

    # Arrows: Freeze Gate -> Shared Decoder & Standard Probes
    cv.arrow([(85.5, T(20.2)), (90.0, T(20.2))], color=C_ROSE, lw=LW_HERO, head=1.3)
    cv.arrow([(85.5, T(51.0)), (90.0, T(51.0))], color=C_ORANGE, lw=LW_HERO, head=1.3)

    # Right Eval Targets (x = 122.5..154.0, w = 31.5)
    # L0 Target Card
    cv.box(122.5, T(29.0), 31.5, 21.5, fill=C_ROSE_FILL, stroke=C_ROSE, lw=LW_BASE, radius=1.8, z=3)
    cv.box(122.5, T(29.0), 7.0, 21.5, fill=C_ROSE, stroke="none", radius=1.8, z=4)
    cv.text(126.0, T(18.25), "L0", size=SZ_HEAD, weight="bold", color="white")
    cv.text(131.0, T(12.2), "Retention", size=SZ_BODY, weight="bold", color=C_ROSE, ha="left")
    cv.text(131.0, T(16.8), "UV Contact Recon.", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(131.0, T(21.2), "MAE · Dice · IoU", size=SZ_SUB, color=C_MUTED, ha="left")
    cv.text(131.0, T(25.2), "Peak & Load Err.", size=SZ_SUB, color=C_MUTED, ha="left")

    # L1 Target Card
    cv.box(122.5, T(47.2), 31.5, 16.0, fill=C_ORANGE_FILL, stroke=C_ORANGE, lw=LW_BASE, radius=1.8, z=3)
    cv.box(122.5, T(47.2), 7.0, 16.0, fill=C_ORANGE, stroke="none", radius=1.8, z=4)
    cv.text(126.0, T(39.2), "L1", size=SZ_HEAD, weight="bold", color="white")
    cv.text(131.0, T(34.6), "Readability", size=SZ_BODY, weight="bold", color=C_ORANGE, ha="left")
    cv.text(131.0, T(39.2), "L1a Contact · L1b Force", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(131.0, T(43.2), "L1c ΔF, Event, Slip", size=SZ_SUB, color=C_MUTED, ha="left")

    # L2 Target Card
    cv.box(122.5, T(65.5), 31.5, 16.0, fill=C_AMBER_FILL, stroke=C_AMBER, lw=LW_BASE, radius=1.8, z=3)
    cv.box(122.5, T(65.5), 7.0, 16.0, fill=C_AMBER, stroke="none", radius=1.8, z=4)
    cv.text(126.0, T(57.5), "L2", size=SZ_HEAD, weight="bold", color="white")
    cv.text(131.0, T(52.9), "Generalization", size=SZ_BODY, weight="bold", color=C_AMBER, ha="left")
    cv.text(131.0, T(57.5), "Cross-Src · Hand↔Grip", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(131.0, T(61.5), "Cross-Qty · Perturb.", size=SZ_SUB, color=C_MUTED, ha="left")

    # Arrows: Shared Decoder -> L0; Standard Probes -> L1 & L2
    cv.arrow([(118.5, T(18.25)), (122.5, T(18.25))], color=C_ROSE, lw=LW_BASE, head=1.25)
    cv.line([(118.5, T(48.5)), (120.4, T(48.5))], color=C_ORANGE, lw=LW_BASE)
    cv.line([(120.4, T(39.2)), (120.4, T(57.5))], color=C_ORANGE, lw=LW_BASE)
    cv.arrow([(120.4, T(39.2)), (122.5, T(39.2))], color=C_ORANGE, lw=LW_BASE, head=1.25)
    cv.arrow([(120.4, T(57.5)), (122.5, T(57.5))], color=C_AMBER, lw=LW_BASE, head=1.25)

    # -----------------------------------------------------------------------
    # Bottom Key Strip (matching Fig 1)
    # -----------------------------------------------------------------------
    cv.rule(2.0, 154.0, T(68.2), lw=0.45, color=C_RULE)
    cv.icon_flame(24.0, T(71.2), 2.4, color=C_FLAME)
    cv.text(26.5, T(71.2), "Trainable (pre-training or readout head)", size=SZ_SUB, color=C_MUTED, ha="left")

    cv.icon_snow(82.0, T(71.2), 2.3, color=C_SNOW, lw=0.5)
    cv.text(84.6, T(71.2), "Frozen encoder weights (fair apples-to-apples comparison)", size=SZ_SUB, color=C_MUTED, ha="left")

    # -----------------------------------------------------------------------
    # Geometric audits & export (PNG + SVG only, no PDF per AGENTS.md)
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

    assert not overlaps and not text_ov and not crossings

    out_stem = "img/fig_eval_protocol"
    cv.save(out_stem, formats=("svg", "png"))
    print(f"Saved: {out_stem}.svg, {out_stem}.png")


if __name__ == "__main__":
    draw()
