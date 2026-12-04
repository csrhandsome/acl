"""Generate Figure 1: TouchDojo Overview (editable SVG + 600-dpi PNG, no PDF).

User Design Notes:
  - Benchmark/model naming: TouchDojo / TouchDojo-0.
  - Palette (user-guided): unified top-journal SCI palette from Xplore-LAB
    (https://xplore-lab.github.io/palettes/, 第14期 配色 09:
    #87B6A2, #4191C7, #7976A3, #BA5B59, #E39A56, #4B5F66) shared with
    fig_eval_protocol. Crisp flat pastel fills (no intra-card gradients):
    sage-teal inputs -> cerulean MANO UV hero -> slate-violet frozen encoders
    -> terracotta-rose trainable decoder/probes & L0 -> warm ochre/gold L1-L2.
  - Under TouchDojo-0, do not add "CNN (Ours)" subtitle.
  - Visual semantics & decluttering: remove redundant explanatory text
    ("Pre-trained, then Frozen", "Trainable / Fitted", "Maps valid surface",
    redundant lock icon, redundant schematic caption); use crisp snowflake (frozen)
    and flame (trainable) vector icons with a minimal 2-item bottom key.
  - Keep TouchDojo-0 visible in the Frozen Encoders block alongside CNN/ViT/JEPA.
  - No PDF generation per repo rules (PNG + SVG only).

Usage:
    /usr/bin/python3 scripts/gen_fig1.py
"""
import os
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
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
# Visual system constants (Plate register, ACL full-width 156 mm)
# ---------------------------------------------------------------------------
W, H = 156.0, 67.5
T = lambda top_mm: H - top_mm  # top-down mm helper  # noqa: E731

# Unified SCI Palette loaded from scripts/palettes.py (user-guided centralized palette lists)
PALETTE_NAME = DEFAULT_PALETTE  # e.g. "xplore_015_09", "xplore_006_02", "xplore_002_mech"
TH = get_theme(PALETTE_NAME)

C_INK = TH.ink
C_SLATE = TH.slate
C_MUTED = TH.muted
C_RULE = TH.rule

# Stage 1: Inputs
C_IN_STROKE = TH.in_stroke
C_IN_TOP = TH.in_top
C_IN_BOT = TH.in_bot
C_IN_SOFT = TH.in_soft

# Stage 2 (HERO): Canonical MANO UV Atlas
C_HERO = TH.hero
C_HERO_TOP = TH.hero_top
C_HERO_BOT = TH.hero_bot
C_HERO_SOFT = TH.hero_soft

# Stage 3a: Frozen Encoders
C_ICE_STROKE = TH.frozen
C_ICE_TOP = TH.frozen_top
C_ICE_BOT = TH.frozen_bot
C_ICE_SOFT = TH.frozen_soft
C_SNOW = TH.snow

# Stage 3b: Trainable Decoder / Probes
C_WARM = TH.warm
C_WARM_DARK = TH.warm_dark
C_WARM_TOP = TH.warm_top
C_WARM_BOT = TH.warm_bot
C_WARM_SOFT = TH.warm_soft
C_FLAME = TH.flame

# Stage 4: Evaluation Hierarchy (L0 -> L1 -> L2)
C_EVAL = TH.l2
C_EVAL_L0 = TH.warm
C_EVAL_L0_TOP = TH.warm_top
C_EVAL_L0_BOT = TH.warm_bot

C_EVAL_L1 = TH.l1
C_EVAL_L1_TOP = TH.l1_top
C_EVAL_L1_BOT = TH.l1_bot

C_EVAL_L2 = TH.l2
C_EVAL_L2_TOP = TH.l2_top
C_EVAL_L2_BOT = TH.l2_bot
C_EVAL_SOFT = TH.l2_soft

C_ACCENT = TH.accent

# Budget: 2 stroke weights, 3 text sizes (all >= 5.8 pt)
LW_BASE = 0.6
LW_HERO = 0.85
SZ_HEAD = 7.8
SZ_BODY = 6.5
SZ_SUB = 5.8


def draw_grad_card(cv, x, y, w, h, top_hex, bot_hex, stroke, lw=LW_BASE, radius=1.8, z=3):
    """Draw a rounded card with a crisp flat pastel fill (midpoint of top/bot) + outline.

    User preference: no gradient inside a single box; progression happens across boxes.
    """
    top_rgb = np.array(mcolors.to_rgb(top_hex), dtype=np.float32)
    bot_rgb = np.array(mcolors.to_rgb(bot_hex), dtype=np.float32)
    flat_hex = mcolors.to_hex(0.45 * top_rgb + 0.55 * bot_rgb)
    cv.box(x, y, w, h, fill=flat_hex, stroke=stroke, lw=lw, radius=radius, z=z)


def make_mano_mask_asset(out_dir):
    """Extract the official bimanual MANO UV mask from _mano_uv_atlas.png."""
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    atlas_path = os.path.join(out_dir, "_mano_uv_atlas.png")
    mask_path = os.path.join(out_dir, "_mano_mask_sample.png")

    arr = np.asarray(Image.open(atlas_path).convert("RGB"))
    left = arr[:, : arr.shape[1] // 2]
    bg = left[0, 0].astype(np.float32)
    diff = np.linalg.norm(left.astype(np.float32) - bg, axis=-1)
    hand_mask = diff > 40.0
    bimanual_mask = np.concatenate([hand_mask, hand_mask], axis=1)

    mask_rgb = np.zeros((bimanual_mask.shape[0], bimanual_mask.shape[1], 3), dtype=np.float32)
    mask_rgb[bimanual_mask] = [0.95, 0.97, 1.0]
    mask_rgb[~bimanual_mask] = [0.09, 0.12, 0.18]
    plt.imsave(mask_path, mask_rgb)

    return mask_path


def place_rgba_image(cv, path, cx, cy, w, z=8):
    """Place a transparent RGBA PNG directly onto the canvas without white-background compositing."""
    from PIL import Image

    im = Image.open(path).convert("RGBA")
    h = w * (im.height / im.width)
    arr = np.asarray(im)
    cv.ax.imshow(
        arr,
        extent=[cx - w / 2.0, cx + w / 2.0, cy - h / 2.0, cy + h / 2.0],
        origin="upper",
        interpolation="lanczos",
        zorder=z,
    )
    return h


def draw_dexterous_hands(cv, cx, cy):
    """Place URDF-rendered Wuji Hand and Sharpa Wave with 3D surface-mapped fingertip halos."""
    place_rgba_image(cv, "assets/fig1/_urdf_wuji.png", cx=cx - 6.8, cy=cy, w=9.8, z=8)
    place_rgba_image(cv, "assets/fig1/_urdf_sharpa.png", cx=cx + 6.8, cy=cy, w=9.0, z=8)


def draw_parallel_gripper(cv, cx, cy):
    """Place URDF/CAD-rendered GelSight Mini + WSG 50 with 3D pad halo and contact thumbnails."""
    gx = cx - 7.6
    wg = 10.6
    hg = place_rgba_image(cv, "assets/fig1/_urdf_gelsight.png", cx=gx, cy=cy, w=wg, z=8)

    x0 = gx - wg / 2.0
    y0 = cy - hg / 2.0

    # Callout zoom triangle from the visible left 3D GelSight pad halo to contact thumbnails
    tx0, ty0 = x0 + 0.44 * wg, y0 + 0.83 * hg
    cv.ax.add_patch(
        Polygon(
            [(tx0, ty0), (cx + 1.2, cy + 4.8), (cx + 1.2, cy - 0.3)],
            fc=C_IN_SOFT, alpha=0.35, ec=C_IN_STROKE, lw=0.35, zorder=7,
        )
    )

    cv.image("assets/fig1/_tactile_dot.png", cx=cx + 4.1, cy=cy + 2.2, w=5.3, z=9, knockout_white=True, crop=False)
    cv.image("assets/fig1/_tactile_grating.png", cx=cx + 1.1, cy=cy - 2.9, w=4.9, z=9, knockout_white=True, crop=False)
    cv.image("assets/fig1/_tactile_force.png", cx=cx + 7.0, cy=cy - 2.9, w=4.9, z=9, knockout_white=True, crop=False)


def draw_encoder_schematics(cv, x0, y_td0, y_vit, y_jepa):
    """Draw compact vector micro-schematics for TouchDojo-0 (Ours), ViT, and JEPA."""
    lw_s = 0.45
    sx = x0 + 13.0  # generous gap after "TouchDojo-0"

    # Row 1: TouchDojo-0 (2D spatial-latent encoder, highlighted in hero indigo)
    cv.text(x0, y_td0, "TouchDojo-0", size=SZ_SUB, weight="bold", color=C_HERO, ha="left")
    for idx, (dx, bw, bh) in enumerate([(0.0, 1.35, 3.2), (2.25, 1.35, 2.3), (4.5, 1.35, 1.5)]):
        cv.ax.add_patch(
            FancyBboxPatch(
                (sx + dx, y_td0 - bh / 2.0), bw, bh,
                boxstyle="round,pad=0.0,rounding_size=0.22",
                fc=C_HERO_SOFT if idx == 2 else "white", ec=C_HERO, lw=lw_s, zorder=6,
            )
        )
        if idx < 2:
            x_a = sx + dx + bw
            cv.line([(x_a, y_td0), (x_a + 0.9, y_td0)], color=C_HERO, lw=lw_s)
    cv.line([(sx + 5.85, y_td0), (sx + 6.9, y_td0)], color=C_HERO, lw=lw_s)

    # Row 2: ViT / CNN (2x2 patch tokens -> Transformer block)
    cv.text(x0, y_vit, "ViT / CNN", size=SZ_SUB, weight="bold", color=C_INK, ha="left")
    for r in range(2):
        for c in range(2):
            px = sx + c * 1.0
            py = y_vit - 0.9 + r * 1.0
            cv.ax.add_patch(
                Rectangle((px, py), 0.8, 0.8, fc="white", ec=C_SLATE, lw=lw_s, zorder=6)
            )
    cv.line([(sx + 1.85, y_vit), (sx + 2.75, y_vit)], color=C_SLATE, lw=lw_s)
    cv.ax.add_patch(
        FancyBboxPatch(
            (sx + 2.75, y_vit - 1.4), 3.15, 2.8,
            boxstyle="round,pad=0.0,rounding_size=0.3",
            fc="white", ec=C_SLATE, lw=lw_s, zorder=6,
        )
    )
    cv.line([(sx + 3.3, y_vit + 0.48), (sx + 5.35, y_vit + 0.48)], color=C_MUTED, lw=0.4)
    cv.line([(sx + 3.3, y_vit - 0.48), (sx + 5.35, y_vit - 0.48)], color=C_MUTED, lw=0.4)
    cv.line([(sx + 5.9, y_vit), (sx + 6.9, y_vit)], color=C_SLATE, lw=lw_s)

    # Row 3: JEPA / External (online encoder + predictor vs. EMA target)
    cv.text(x0, y_jepa, "JEPA / Ext.", size=SZ_SUB, weight="bold", color=C_INK, ha="left")
    y_top = y_jepa + 0.92
    y_bot = y_jepa - 0.92
    cv.ax.add_patch(
        FancyBboxPatch(
            (sx, y_top - 0.55), 1.8, 1.1,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            fc="white", ec=C_SLATE, lw=lw_s, zorder=6,
        )
    )
    cv.line([(sx + 1.8, y_top), (sx + 2.55, y_top)], color=C_SLATE, lw=lw_s)
    cv.ax.add_patch(
        FancyBboxPatch(
            (sx + 2.55, y_top - 0.55), 1.75, 1.1,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            fc=C_HERO_SOFT, ec=C_HERO, lw=lw_s, zorder=6,
        )
    )
    cv.ax.add_patch(
        FancyBboxPatch(
            (sx, y_bot - 0.55), 1.8, 1.1,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            fc="white", ec=C_MUTED, lw=lw_s, ls="--", zorder=6,
        )
    )
    lat_x = sx + 5.45
    cv.line([(sx + 4.3, y_top), (lat_x, y_jepa + 0.3)], color=C_HERO, lw=lw_s)
    cv.line([(sx + 1.8, y_bot), (lat_x, y_bot), (lat_x, y_jepa - 0.3)], color=C_MUTED, lw=lw_s, dashed=True)
    cv.ax.add_patch(Circle((lat_x, y_jepa), 0.48, fc=C_ICE_TOP, ec=C_HERO, lw=lw_s, zorder=7))
    cv.line([(lat_x + 0.48, y_jepa), (sx + 6.9, y_jepa)], color=C_SLATE, lw=lw_s)


def draw_probe_schematics(cv, cx_list, y_icon, y_label):
    """Draw 1-row x 3-col micro-schematics for Projected, k-NN, and Attentive probes in warm coral accents."""
    lw_s = 0.45
    c_proj, c_knn, c_attn = cx_list

    # Col 1: Projected (input vector -> linear layer -> output)
    for dy in (-1.1, 0.0, 1.1):
        cv.ax.add_patch(Circle((c_proj - 1.5, y_icon + dy), 0.28, fc="white", ec=C_SLATE, lw=lw_s, zorder=6))
        cv.line([(c_proj - 1.22, y_icon + dy), (c_proj - 0.35, y_icon)], color=C_MUTED, lw=0.35)
    cv.ax.add_patch(
        FancyBboxPatch(
            (c_proj - 0.35, y_icon - 1.1), 1.0, 2.2,
            boxstyle="round,pad=0.0,rounding_size=0.2",
            fc=C_WARM_TOP, ec=C_WARM, lw=lw_s, zorder=6,
        )
    )
    cv.line([(c_proj + 0.65, y_icon), (c_proj + 1.35, y_icon)], color=C_WARM, lw=lw_s)
    cv.ax.add_patch(Circle((c_proj + 1.6, y_icon), 0.35, fc=C_WARM_SOFT, ec=C_WARM, lw=lw_s, zorder=7))
    cv.text(c_proj, y_label, "Proj.", size=SZ_SUB, color=C_INK)

    # Col 2: k-NN (query point + dashed neighborhood circle + k nearest neighbors)
    cv.ax.add_patch(
        Circle((c_knn, y_icon), 1.45, fc=C_WARM_TOP, ec=C_WARM, lw=0.4, ls="--", zorder=5)
    )
    cv.ax.add_patch(Circle((c_knn, y_icon), 0.35, fc=C_WARM, ec="none", zorder=7))
    for dx, dy in [(-0.75, 0.65), (0.8, 0.55), (-0.45, -0.85)]:
        cv.ax.add_patch(Circle((c_knn + dx, y_icon + dy), 0.26, fc="white", ec=C_SLATE, lw=lw_s, zorder=6))
    for dx, dy in [(-1.9, -1.2), (1.85, -1.0)]:
        cv.ax.add_patch(Circle((c_knn + dx, y_icon + dy), 0.22, fc=C_WARM_SOFT, ec=C_MUTED, lw=0.35, zorder=6))
    cv.text(c_knn, y_label, "k-NN", size=SZ_SUB, color=C_INK)

    # Col 3: Attentive (query node attending to multiple token keys)
    q_x, q_y = c_attn, y_icon + 1.25
    cv.ax.add_patch(Circle((q_x, q_y), 0.38, fc=C_WARM_SOFT, ec=C_WARM, lw=lw_s, zorder=7))
    for dx in (-1.45, -0.48, 0.48, 1.45):
        kx, ky = c_attn + dx, y_icon - 1.2
        cv.line([(kx, ky + 0.3), (q_x, q_y - 0.38)], color=C_WARM if abs(dx) < 1.0 else C_MUTED, lw=0.4)
        cv.ax.add_patch(
            Rectangle((kx - 0.28, ky - 0.35), 0.56, 0.65, fc="white", ec=C_SLATE, lw=lw_s, zorder=6)
        )
    cv.text(c_attn, y_label, "Attn.", size=SZ_SUB, color=C_INK)


def draw_hierarchy_schematics(cv, x_center, y_l0, y_l1, y_l2):
    """Draw compact vector micro-schematics on the right side of L0, L1, and L2."""
    lw_s = 0.45

    # L0: Latent z -> Decoder trapezoid -> Reconstructed contact map
    x0 = x_center - 4.0
    cv.ax.add_patch(
        FancyBboxPatch(
            (x0, y_l0 - 1.6), 1.0, 3.2,
            boxstyle="round,pad=0.0,rounding_size=0.2",
            fc=C_EVAL_SOFT, ec=C_EVAL_L0, lw=lw_s, zorder=6,
        )
    )
    cv.line([(x0 + 1.0, y_l0), (x0 + 1.8, y_l0)], color=C_EVAL_L0, lw=lw_s)
    dec_poly = Polygon(
        [(x0 + 1.8, y_l0 - 1.1), (x0 + 3.6, y_l0 - 1.9), (x0 + 3.6, y_l0 + 1.9), (x0 + 1.8, y_l0 + 1.1)],
        fc=C_WARM_TOP, ec=C_WARM, lw=lw_s, zorder=6,
    )
    cv.ax.add_patch(dec_poly)
    cv.line([(x0 + 3.6, y_l0), (x0 + 4.4, y_l0)], color=C_EVAL_L0, lw=lw_s)
    cv.ax.add_patch(Rectangle((x0 + 4.4, y_l0 - 2.0), 3.8, 4.0, fc=TH.dark_bg, ec=C_EVAL_L0, lw=lw_s, zorder=6))
    cv.ax.add_patch(Circle((x0 + 5.7, y_l0 + 0.5), 0.85, fc=C_ACCENT, alpha=0.90, ec="none", zorder=7))
    cv.ax.add_patch(Circle((x0 + 6.9, y_l0 - 0.5), 0.65, fc=TH.hero_base, alpha=0.90, ec="none", zorder=7))

    # L1: Force / Temporal Dynamics sparkline
    ax_x0, ax_y0 = x_center - 3.8, y_l1 - 2.4
    ax_w, ax_h = 7.6, 4.8
    cv.ax.add_patch(Rectangle((ax_x0, ax_y0), ax_w, ax_h, fc="white", ec=C_EVAL_SOFT, lw=0.4, zorder=5))
    cv.line([(ax_x0 + 0.6, ax_y0 + 0.6), (ax_x0 + 0.6, ax_y0 + ax_h - 0.5)], color=C_SLATE, lw=0.4)
    cv.line([(ax_x0 + 0.6, ax_y0 + 0.6), (ax_x0 + ax_w - 0.5, ax_y0 + 0.6)], color=C_SLATE, lw=0.4)
    xs = np.linspace(ax_x0 + 0.9, ax_x0 + ax_w - 0.7, 14)
    ys = ax_y0 + 1.0 + 2.4 * np.exp(-((xs - (ax_x0 + 3.6)) / 1.8) ** 2) + 0.35 * np.sin((xs - ax_x0) * 2.2)
    cv.ax.plot(xs, ys, color=C_EVAL_L1, lw=0.75, zorder=7)
    px_i = int(np.argmax(ys))
    cv.ax.add_patch(Circle((xs[px_i], ys[px_i]), 0.38, fc=C_FLAME, ec="none", zorder=8))

    # L2: Cross-Source (Hand <-> Gripper)
    gx = x_center - 2.4
    hx = x_center + 2.4
    cv.ax.add_patch(Circle((gx, y_l2), 1.65, fc="white", ec=C_EVAL_L2, lw=lw_s, zorder=6))
    cv.line([(gx - 0.6, y_l2 - 0.8), (gx - 0.6, y_l2 + 0.7)], color=C_SLATE, lw=0.55)
    cv.line([(gx + 0.6, y_l2 - 0.8), (gx + 0.6, y_l2 + 0.7)], color=C_SLATE, lw=0.55)
    cv.line([(gx - 0.6, y_l2 - 0.8), (gx + 0.6, y_l2 - 0.8)], color=C_SLATE, lw=0.55)
    cv.ax.add_patch(Circle((hx, y_l2), 1.65, fc="white", ec=C_EVAL_L2, lw=lw_s, ls="--", zorder=6))
    cv.ax.add_patch(Circle((hx, y_l2 - 0.3), 0.45, fc=C_EVAL_SOFT, ec=C_SLATE, lw=0.4, zorder=7))
    for ang in (-0.85, -0.3, 0.25, 0.8):
        cv.line(
            [
                (hx + 0.35 * np.sin(ang), y_l2 - 0.1 + 0.35 * np.cos(ang)),
                (hx + 1.05 * np.sin(ang), y_l2 - 0.1 + 1.05 * np.cos(ang)),
            ],
            color=C_SLATE, lw=0.45,
        )
    cv.arrow([(gx + 1.75, y_l2), (hx - 1.75, y_l2)], color=C_EVAL_L2, lw=0.55, head=0.75, both=True)


def draw():
    asset_dir = "assets/fig1"
    out_dir = "img"
    mask_path = make_mano_mask_asset(asset_dir)
    uv_path = os.path.join(asset_dir, "_mano_uv_atlas.png")

    cv = Canvas(W, H, family="serif", size=SZ_BODY)

    # -----------------------------------------------------------------------
    # Column 1: Heterogeneous Inputs (x = 2..33.5, Soft Sky Blue gradient)
    # -----------------------------------------------------------------------
    cv.text(17.75, T(4.0), "1. Tactile Inputs", size=SZ_HEAD, weight="bold", color=C_IN_STROKE)

    draw_grad_card(cv, 2.0, T(32.5), 31.5, 24.7, C_IN_TOP, C_IN_BOT, C_IN_STROKE, lw=LW_BASE, radius=1.8, z=3)
    cv.text(17.75, T(10.5), "Route A: Dexterous Hands", size=SZ_BODY, weight="bold", color=C_INK)
    cv.text(17.75, T(13.5), "FK + Inverse Retargeting", size=SZ_SUB, color=C_MUTED)
    draw_dexterous_hands(cv, 17.75, T(22.2))
    cv.text(17.75, T(30.4), "5 corpora (22-DoF, 3–5 fingers)", size=SZ_SUB, color=C_SLATE)

    draw_grad_card(cv, 2.0, T(60.0), 31.5, 24.7, C_IN_TOP, C_IN_BOT, C_IN_STROKE, lw=LW_BASE, radius=1.8, z=3)
    cv.text(17.75, T(38.0), "Route B: Parallel Grippers", size=SZ_BODY, weight="bold", color=C_INK)
    cv.text(17.75, T(41.1), "Static Surface Mapping", size=SZ_SUB, color=C_MUTED)
    draw_parallel_gripper(cv, 17.75, T(50.3))
    cv.text(17.75, T(57.9), "Visuo-tactile pads (Thumb / Index)", size=SZ_SUB, color=C_SLATE)

    # -----------------------------------------------------------------------
    # Column 2 (HERO): Canonical MANO UV Atlas (x = 37.5..73.0, Cobalt Blue)
    # -----------------------------------------------------------------------
    cv.text(55.25, T(4.0), "2. Unified Representation", size=SZ_HEAD, weight="bold", color=C_HERO)

    draw_grad_card(cv, 37.5, T(60.0), 35.5, 52.2, C_HERO_TOP, C_HERO_BOT, C_HERO, lw=LW_HERO, radius=2.2, z=3)
    cv.text(55.25, T(11.0), "Canonical MANO UV Atlas", size=SZ_BODY, weight="bold", color=C_HERO)
    cv.text(55.25, T(14.3), "Bimanual 128 × 256 · 30 FPS", size=SZ_SUB, color=C_INK)

    # Step 1: MANO UV Validity Mask (centered label + centered downward arrow)
    cv.image(mask_path, cx=55.25, cy=T(22.4), w=22.0, z=8, knockout_white=False, crop=False)
    cv.ax.add_patch(
        Rectangle((55.25 - 11.0, T(22.4) - 5.5), 22.0, 11.0, fc="none", ec=C_IN_STROKE, lw=0.45, zorder=9)
    )
    cv.text(55.25, T(29.8), "MANO UV Mask", size=SZ_SUB, weight="bold", color=C_INK)
    cv.arrow([(55.25, T(31.6)), (55.25, T(35.8))], color=C_HERO, lw=LW_HERO, head=1.3)

    # Step 2: Canonical UV Contact Map (split Left = Hand Layout, Right = Actual UV Input)
    uv_w, uv_h = 31.4, 15.7
    uv_cy = T(48.2)
    uv_x0 = 55.25 - uv_w / 2.0
    uv_y0 = uv_cy - uv_h / 2.0

    cv.text(55.25 - uv_w / 4.0, T(38.2), "Hand Layout", size=SZ_SUB, color=C_MUTED)
    cv.text(55.25 + uv_w / 4.0, T(38.2), "Actual UV Input", size=SZ_SUB, weight="bold", color=C_HERO)

    cv.image(uv_path, cx=55.25, cy=uv_cy, w=uv_w, z=8, knockout_white=False, crop=False)
    cv.ax.add_patch(
        Rectangle((uv_x0, uv_y0), uv_w / 2.0, uv_h, fc="none", ec=C_IN_STROKE, lw=0.45, zorder=9)
    )
    cv.ax.add_patch(
        Rectangle((55.25, uv_y0), uv_w / 2.0, uv_h, fc="none", ec=C_HERO, lw=0.75, zorder=10)
    )
    cv.ax.plot([55.25, 55.25], [uv_y0, uv_y0 + uv_h], color="white", lw=0.5, ls="--", alpha=0.75, zorder=11)

    # Arrows: Route A & B -> Hero
    cv.arrow([(33.5, T(20.2)), (37.5, T(20.2))], color=C_IN_STROKE, lw=LW_BASE, head=1.3)
    cv.arrow([(33.5, T(47.8)), (37.5, T(47.8))], color=C_IN_STROKE, lw=LW_BASE, head=1.3)

    # -----------------------------------------------------------------------
    # Column 3: Frozen Encoders (Ice Blue + Snow) & Trainable Probes (Coral + Flame)
    # (x = 77.0..105.0, w = 28.0)
    # -----------------------------------------------------------------------
    cv.text(91.0, T(4.0), "3. Frozen Probing", size=SZ_HEAD, weight="bold", color=C_WARM_DARK)

    # Top card: Frozen Encoders (Soft Lavender-Orchid)
    draw_grad_card(cv, 77.0, T(35.8), 28.0, 28.0, C_ICE_TOP, C_ICE_BOT, C_ICE_STROKE, lw=LW_BASE, radius=1.8, z=3)
    cv.icon_snow(81.0, T(11.3), 2.5, color=C_SNOW, lw=0.55)
    cv.text(92.4, T(11.3), "Frozen Encoders", size=SZ_BODY, weight="bold", color=C_INK)
    cv.rule(79.0, 103.0, T(14.5), lw=0.45, color=C_ICE_SOFT)
    draw_encoder_schematics(cv, 78.6, T(19.0), T(25.5), T(31.8))

    # Bottom card: Trainable Decoder / Probes (Warm Coral-Rose + Flame SVG)
    draw_grad_card(cv, 77.0, T(60.0), 28.0, 20.2, C_WARM_TOP, C_WARM_BOT, C_WARM, lw=LW_BASE, radius=1.8, z=3)
    cv.icon_flame(80.6, T(43.3), 2.7, color=C_FLAME)
    cv.text(92.5, T(43.3), "Decoder / Probes", size=SZ_BODY, weight="bold", color=C_WARM_DARK)
    cv.rule(79.0, 103.0, T(46.6), lw=0.45, color=C_WARM_SOFT)
    draw_probe_schematics(cv, [82.6, 91.0, 99.4], T(51.8), T(57.2))

    # Arrows: Hero -> Frozen Encoders -> Trainable Decoder / Probes
    cv.arrow([(73.0, T(20.2)), (77.0, T(20.2))], color=C_HERO, lw=LW_HERO, head=1.35)
    cv.arrow([(91.0, T(35.8)), (91.0, T(39.8))], color=C_WARM, lw=LW_BASE, head=1.3)

    # -----------------------------------------------------------------------
    # Column 4: Evaluation Hierarchy L0-L2 (Warm Rose -> Orange -> Amber ramp)
    # -----------------------------------------------------------------------
    cv.text(131.75, T(4.0), "4. TouchDojo Hierarchy", size=SZ_HEAD, weight="bold", color=C_EVAL)

    # L0 band (User guidance: drop L0.1/L0.2 split because L0.2 overlaps with L1a probing)
    draw_grad_card(cv, 109.5, T(21.5), 44.5, 13.7, C_EVAL_L0_TOP, C_EVAL_L0_BOT, C_EVAL_L0, lw=LW_BASE, radius=1.8, z=3)
    cv.box(109.5, T(21.5), 8.2, 13.7, fill=C_EVAL_L0, stroke="none", radius=1.8, z=4)
    cv.text(113.6, T(14.65), "L0", size=SZ_HEAD, weight="bold", color="white")
    cv.text(119.2, T(11.1), "Information Retention", size=SZ_BODY, weight="bold", color=C_EVAL_L0, ha="left")
    cv.text(119.2, T(15.1), "Latent-only UV Recon.", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(119.2, T(18.5), "Contact MAE, Dice, IoU", size=SZ_SUB, color=C_MUTED, ha="left")

    # L1 band
    draw_grad_card(cv, 109.5, T(43.0), 44.5, 19.0, C_EVAL_L1_TOP, C_EVAL_L1_BOT, C_EVAL_L1, lw=LW_BASE, radius=1.8, z=3)
    cv.box(109.5, T(43.0), 8.2, 19.0, fill=C_EVAL_L1, stroke="none", radius=1.8, z=4)
    cv.text(113.6, T(33.5), "L1", size=SZ_HEAD, weight="bold", color="white")
    cv.text(119.2, T(27.0), "Frozen Readability", size=SZ_BODY, weight="bold", color=C_EVAL_L1, ha="left")
    cv.text(119.2, T(31.2), "L1a Contact (load, area)", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(119.2, T(35.0), "L1b Force / Wrench", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(119.2, T(38.8), "L1c Dynamics (ΔF, slip)", size=SZ_SUB, color=C_INK, ha="left")

    # L2 band
    draw_grad_card(cv, 109.5, T(60.0), 44.5, 14.5, C_EVAL_L2_TOP, C_EVAL_L2_BOT, C_EVAL_L2, lw=LW_BASE, radius=1.8, z=3)
    cv.box(109.5, T(60.0), 8.2, 14.5, fill=C_EVAL_L2, stroke="none", radius=1.8, z=4)
    cv.text(113.6, T(52.75), "L2", size=SZ_HEAD, weight="bold", color="white")
    cv.text(119.2, T(48.6), "Generalization & Robustness", size=SZ_BODY, weight="bold", color=C_EVAL_L2, ha="left")
    cv.text(119.2, T(52.8), "Cross-Src · Hand ↔ Gripper", size=SZ_SUB, color=C_INK, ha="left")
    cv.text(119.2, T(56.4), "Cross-Qty · Perturbations", size=SZ_SUB, color=C_MUTED, ha="left")

    draw_hierarchy_schematics(cv, 148.0, T(15.0), T(34.5), T(53.8))

    # Fan-out arrows from Decoder / Probes to L0, L1, L2
    cv.line([(105.0, T(49.5)), (107.2, T(49.5))], color=C_WARM, lw=LW_BASE)
    cv.line([(107.2, T(14.7)), (107.2, T(52.8))], color=C_EVAL_L1, lw=LW_BASE)
    for target_y, col in [(T(14.7), C_EVAL_L0), (T(33.5), C_EVAL_L1), (T(52.8), C_EVAL_L2)]:
        cv.arrow([(107.2, target_y), (109.5, target_y)], color=col, lw=LW_BASE, head=1.2)

    # -----------------------------------------------------------------------
    # Minimal 2-item Bottom Key Strip (Snowflake = Frozen, Flame = Trainable)
    # -----------------------------------------------------------------------
    cv.rule(2.0, 154.0, T(62.2), lw=0.45, color=C_RULE)
    cv.icon_snow(46.0, T(65.0), 2.3, color=C_SNOW, lw=0.5)
    cv.text(48.6, T(65.0), "Frozen encoder weights", size=SZ_SUB, color=C_MUTED, ha="left")

    cv.icon_flame(89.5, T(65.0), 2.5, color=C_FLAME)
    cv.text(92.0, T(65.0), "Trainable decoder / probes", size=SZ_SUB, color=C_MUTED, ha="left")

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

    out_stem = os.path.join(out_dir, "fig1_overview_v2")
    cv.save(out_stem, formats=("svg", "png"))
    print(f"Saved: {out_stem}.svg, {out_stem}.png")


if __name__ == "__main__":
    draw()
