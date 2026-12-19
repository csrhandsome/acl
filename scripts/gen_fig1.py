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
  - User update (Dec 2026): Remove L0/L1/L2 labels; reframe Column 4 into:
      1) Training-Time Evaluation (latent-only UV reconstruction & scaling)
      2) Frozen Benchmark Probing (multi-encoder comparison: contact, force, dynamics)
      3) Sim & Real Validation (downstream simulation & real-world rollouts)
  - User update (Dec 2026): Unified 2-color system (Blue C_HERO for Inputs,
    Representation, and Frozen Encoders; Red C_WARM for Trainable Decoder/Probes
    and Evaluation Suite) with border == fill solid pastel cards and 0.8/0.9 mm
    corner radii.
  - User update (Dec 2026): Column 4 (Evaluation Suite) decluttered and aligned:
      1) Training-Time Eval: remove "Latent-only UV"; embed compact REAL GT ->
         Enc/z/Dec -> REAL Reconstructed UV tiles (6.4 mm, assets/fig4/tiles/B_FTP1/)
         centered below the title.
      2) Frozen Benchmark: replace Contact / Verified Force / Temporal Dynamics
         with vertically stacked unboxed bold dimension names + aligned muted
         short semantic cues (Spatial, Physical, Predictive), no sparkline.
      3) Sim & Real Validation: remove "Policy Rollouts" and "Simulation · Real-World"
         subtitles; place Sim | Real placeholders below the title for future
         simulation and real-world rollout photos.
  - User update (Dec 2026): Column 3 Frozen Encoders updated to match final paper taxonomy:
      1) TouchDojo-0 (in-house 2D spatial-latent CNN, hero blue)
      2) TouchDojo-JEPA (in-house spatiotemporal JEPA, moved to 2nd position)
      3) Ext. Baselines (sub: "LingBot-Touch, ...") using a muted JEPA silhouette
         since external baselines (LingBot-Touch, Tactile-JEPA DECO) also follow JEPA.
    Widened Column 3 slightly (28.0 -> 31.0 mm) so "TouchDojo-JEPA" fits on one line
    at SZ_SUB = 5.8 pt bold without shrinking typography.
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
from palettes import (  # noqa: E402
    DEFAULT_PALETTE,
    SZ_BODY,
    SZ_HEAD,
    SZ_SUB,
    get_theme,
    setup_unified_font,
)

FONT_FAMILY = setup_unified_font()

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

# Lighter rose-crimson for Evaluation Suite (25% tint of C_WARM toward white)
# User preference (Dec 2026): soften the deep crimson in Evaluation Suite.
C_EVAL_RED = mcolors.to_hex(0.75 * np.array(mcolors.to_rgb(C_WARM)) + 0.25 * np.array([1.0, 1.0, 1.0]))

C_ACCENT = TH.accent

# Budget: 2 stroke weights, 3 text sizes (SZ_HEAD=7.2, SZ_BODY=6.3, SZ_SUB=5.8 from palettes.py)
LW_BASE = 0.6
LW_HERO = 0.85


def draw_grad_card(cv, x, y, w, h, top_hex, bot_hex, stroke, lw=LW_BASE, radius=0.8, z=3):
    """Draw a rounded card with a flat solid pastel fill and matching border (border == fill).

    User preference (Dec 2026): solid card where border and fill are the exact same
    color, eliminating dark borders while keeping soft region grouping.
    """
    top_rgb = np.array(mcolors.to_rgb(top_hex), dtype=np.float32)
    bot_rgb = np.array(mcolors.to_rgb(bot_hex), dtype=np.float32)
    flat_hex = mcolors.to_hex(0.45 * top_rgb + 0.55 * bot_rgb)
    cv.box(x, y, w, h, fill=flat_hex, stroke=flat_hex, lw=lw, radius=radius, z=z)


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
            fc=C_HERO_SOFT, alpha=0.35, ec=C_HERO, lw=0.35, zorder=7,
        )
    )

    cv.image("assets/fig1/_tactile_dot.png", cx=cx + 4.1, cy=cy + 2.2, w=5.3, z=9, knockout_white=True, crop=False)
    cv.image("assets/fig1/_tactile_grating.png", cx=cx + 1.1, cy=cy - 2.9, w=4.9, z=9, knockout_white=True, crop=False)
    cv.image("assets/fig1/_tactile_force.png", cx=cx + 7.0, cy=cy - 2.9, w=4.9, z=9, knockout_white=True, crop=False)


def _draw_jepa_icon(cv, sx, y_c, ec_main, ec_sub, fc_pred, lw_s=0.45, dashed_ext=False, tokenizer=False):
    """Draw compact online encoder + predictor vs. EMA target JEPA micro-schematic."""
    y_top = y_c + 0.92
    y_bot = y_c - 0.92
    ls_main = "--" if dashed_ext else "-"
    x_enc = sx
    enc_w = 1.75
    if tokenizer:
        # Tiny input-adapter square representing external modality-specific tokenization
        cv.ax.add_patch(
            Rectangle((sx - 0.95, y_top - 0.42), 0.65, 0.84, fc="white", ec=ec_sub, lw=lw_s, zorder=6)
        )
        cv.line([(sx - 0.30, y_top), (x_enc, y_top)], color=ec_sub, lw=lw_s)
    cv.ax.add_patch(
        FancyBboxPatch(
            (x_enc, y_top - 0.55), enc_w, 1.1,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            fc="white", ec=ec_main, lw=lw_s, ls=ls_main, zorder=6,
        )
    )
    cv.line([(x_enc + enc_w, y_top), (x_enc + 2.50, y_top)], color=ec_main, lw=lw_s)
    cv.ax.add_patch(
        FancyBboxPatch(
            (x_enc + 2.50, y_top - 0.55), 1.70, 1.1,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            fc=fc_pred, ec=ec_main, lw=lw_s, ls=ls_main, zorder=6,
        )
    )
    cv.ax.add_patch(
        FancyBboxPatch(
            (x_enc, y_bot - 0.55), enc_w, 1.1,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            fc="white", ec=ec_sub, lw=lw_s, ls="--", zorder=6,
        )
    )
    lat_x = x_enc + 5.35
    cv.line([(x_enc + 4.20, y_top), (lat_x, y_c + 0.3)], color=ec_main, lw=lw_s)
    cv.line([(x_enc + enc_w, y_bot), (lat_x, y_bot), (lat_x, y_c - 0.3)], color=ec_sub, lw=lw_s, dashed=True)
    cv.ax.add_patch(Circle((lat_x, y_c), 0.48, fc=C_ICE_TOP if not dashed_ext else "white", ec=ec_main, lw=lw_s, zorder=7))
    cv.line([(lat_x + 0.48, y_c), (x_enc + 6.75, y_c)], color=ec_main, lw=lw_s)


def draw_encoder_schematics(cv, x0, sx, y_td0, y_jepa, y_ext):
    """Draw compact vector micro-schematics for TouchDojo-0, TouchDojo-JEPA, and Ext. Baselines."""
    lw_s = 0.45

    # Row 1: TouchDojo-0 (in-house 2D spatial-latent CNN, hero blue)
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
    cv.line([(sx + 5.85, y_td0), (sx + 6.75, y_td0)], color=C_HERO, lw=lw_s)

    # Row 2: TouchDojo-JEPA (in-house spatiotemporal JEPA, moved to 2nd position)
    cv.text(x0, y_jepa, "TouchDojo-JEPA", size=SZ_SUB, weight="bold", color=C_HERO, ha="left")
    _draw_jepa_icon(cv, sx, y_jepa, ec_main=C_HERO, ec_sub=C_SLATE, fc_pred=C_HERO_SOFT, lw_s=lw_s, dashed_ext=False)

    # Row 3: External Baselines (e.g., LingBot-Touch, Tactile-JEPA DECO — also JEPA architecture)
    cv.text(x0, y_ext + 1.05, "Ext. Baselines", size=SZ_SUB, weight="bold", color=C_INK, ha="left")
    cv.text(x0, y_ext - 1.35, "LingBot-Touch, ...", size=SZ_SUB, color=C_SLATE, ha="left")
    _draw_jepa_icon(cv, sx, y_ext + 0.15, ec_main=C_SLATE, ec_sub=C_MUTED, fc_pred="white", lw_s=lw_s, dashed_ext=True, tokenizer=True)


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


def draw_hierarchy_schematics(cv, y_t1, y_t3):
    """Draw compact visual strips inside Column 4 cards 1 (Training-Time Eval) and 3 (Sim & Real)."""
    lw_s = 0.45

    # 1. Training-Time Eval: compact Real GT UV -> Enc / z / Dec -> Real Recon UV (6.4 mm tiles)
    # Shrunk per user feedback for better proportion inside Tier 1, centered at x = 135.4 mm.
    tile_w = 6.4
    gt_cx, recon_cx = 124.8, 146.0
    gt_path = "assets/fig4/tiles/B_FTP1/gt.png"
    recon_path = "assets/fig4/tiles/B_FTP1/hyx_cnn_xl.png"

    cv.image(gt_path, cx=gt_cx, cy=y_t1, w=tile_w, z=7, knockout_white=False, crop=False)
    cv.ax.add_patch(
        Rectangle(
            (gt_cx - tile_w / 2.0, y_t1 - tile_w / 2.0),
            tile_w, tile_w, fc="none", ec=C_EVAL_RED, lw=lw_s, zorder=8,
        )
    )
    cv.image(recon_path, cx=recon_cx, cy=y_t1, w=tile_w, z=7, knockout_white=False, crop=False)
    cv.ax.add_patch(
        Rectangle(
            (recon_cx - tile_w / 2.0, y_t1 - tile_w / 2.0),
            tile_w, tile_w, fc="none", ec=C_EVAL_RED, lw=lw_s, zorder=8,
        )
    )

    # Proportionally scaled Enc -> z -> Dec bottleneck centered at x = 135.4 mm
    cv.arrow([(gt_cx + tile_w / 2.0 + 0.35, y_t1), (130.4, y_t1)], color=C_EVAL_RED, lw=lw_s, head=0.85)
    enc_poly = Polygon(
        [(130.6, y_t1 - 1.75), (133.3, y_t1 - 1.0), (133.3, y_t1 + 1.0), (130.6, y_t1 + 1.75)],
        fc=C_HERO_TOP, ec=C_HERO, lw=lw_s, zorder=6,
    )
    cv.ax.add_patch(enc_poly)
    cv.line([(133.3, y_t1), (134.6, y_t1)], color=C_EVAL_RED, lw=lw_s)
    cv.ax.add_patch(
        FancyBboxPatch(
            (134.6, y_t1 - 1.2), 1.6, 2.4,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            fc=C_WARM_SOFT, ec=C_EVAL_RED, lw=lw_s, zorder=6,
        )
    )
    cv.line([(136.2, y_t1), (137.5, y_t1)], color=C_EVAL_RED, lw=lw_s)
    dec_poly = Polygon(
        [(137.5, y_t1 - 1.0), (140.2, y_t1 - 1.75), (140.2, y_t1 + 1.75), (137.5, y_t1 + 1.0)],
        fc=C_WARM_TOP, ec=C_EVAL_RED, lw=lw_s, zorder=6,
    )
    cv.ax.add_patch(dec_poly)
    cv.arrow([(140.4, y_t1), (recon_cx - tile_w / 2.0 - 0.35, y_t1)], color=C_EVAL_RED, lw=lw_s, head=0.85)

    # 3. Sim & Real Validation: two side-by-side placeholder frames across [118.6, 152.2]
    pw, ph, gap_p = 16.0, 7.2, 1.6
    sx0 = 118.6
    rx0 = sx0 + pw + gap_p
    py0 = y_t3 - ph / 2.0
    cv.ax.add_patch(
        FancyBboxPatch(
            (sx0, py0), pw, ph,
            boxstyle="round,pad=0.0,rounding_size=0.5",
            fc="white", ec=C_EVAL_RED, lw=lw_s, ls="--", zorder=6,
        )
    )
    cv.text(sx0 + pw / 2.0, y_t3, "Sim", size=SZ_SUB, weight="bold", color=C_EVAL_RED)
    cv.ax.add_patch(
        FancyBboxPatch(
            (rx0, py0), pw, ph,
            boxstyle="round,pad=0.0,rounding_size=0.5",
            fc="white", ec=C_EVAL_RED, lw=lw_s, ls="--", zorder=6,
        )
    )
    cv.text(rx0 + pw / 2.0, y_t3, "Real", size=SZ_SUB, weight="bold", color=C_EVAL_RED)


def draw():
    asset_dir = "assets/fig1"
    out_dir = "img"
    mask_path = make_mano_mask_asset(asset_dir)
    uv_path = os.path.join(asset_dir, "_mano_uv_atlas.png")

    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()

    # -----------------------------------------------------------------------
    # Column 1: Heterogeneous Inputs (Blue)
    # -----------------------------------------------------------------------
    cv.text(17.75, T(4.0), "1. Tactile Inputs", size=SZ_HEAD, weight="bold", color="black")

    draw_grad_card(cv, 1.0, T(32.5), 34.0, 24.7, C_HERO_TOP, C_HERO_BOT, C_HERO, lw=LW_BASE, radius=0.8, z=3)
    cv.text(18.0, T(11.0), "Route A: Dexterous Hands", size=SZ_BODY, weight="bold", color=C_HERO)
    draw_dexterous_hands(cv, 18.0, T(20.6))
    cv.text(18.0, T(29.8), "Kinematic Retargeting", size=SZ_SUB, color=C_SLATE)

    draw_grad_card(cv, 1.0, T(60.0), 34.0, 24.7, C_HERO_TOP, C_HERO_BOT, C_HERO, lw=LW_BASE, radius=0.8, z=3)
    cv.text(18.0, T(38.5), "Route B: Parallel Grippers", size=SZ_BODY, weight="bold", color=C_HERO)
    draw_parallel_gripper(cv, 18.0, T(48.4))
    cv.text(18.0, T(57.3), "Static UV Mapping", size=SZ_SUB, color=C_SLATE)

    # -----------------------------------------------------------------------
    # Column 2 (HERO): Canonical MANO UV Atlas (x = 37.5..73.0, Cobalt Blue)
    # -----------------------------------------------------------------------
    cv.text(55.25, T(4.0), "2. Unified Representation", size=SZ_HEAD, weight="bold", color="black")

    draw_grad_card(cv, 37.5, T(60.0), 35.5, 52.2, C_HERO_TOP, C_HERO_BOT, C_HERO, lw=LW_HERO, radius=0.9, z=3)
    cv.text(55.25, T(11.0), "Canonical MANO UV Atlas", size=SZ_BODY, weight="bold", color=C_HERO)
    cv.text(55.25, T(14.3), "Bimanual 128 × 256", size=SZ_SUB, color=C_INK)

    # Step 1: MANO UV Validity Mask (centered label + centered downward arrow)
    cv.image(mask_path, cx=55.25, cy=T(22.4), w=22.0, z=8, knockout_white=False, crop=False)
    cv.ax.add_patch(
        Rectangle((55.25 - 11.0, T(22.4) - 5.5), 22.0, 11.0, fc="none", ec=C_HERO, lw=0.45, zorder=9)
    )
    cv.text(55.25, T(29.8), "MANO UV Mask", size=SZ_SUB, weight="bold", color=C_INK)
    cv.arrow([(55.25, T(31.6)), (55.25, T(35.8))], color=C_HERO, lw=LW_HERO, head=1.3)

    # Step 2: Canonical UV Contact Map (split Left = Hand Layout, Right = Actual UV Input)
    uv_w, uv_h = 31.4, 15.7
    uv_cy = T(48.2)
    uv_x0 = 55.25 - uv_w / 2.0
    uv_y0 = uv_cy - uv_h / 2.0

    cv.text(55.25 - uv_w / 4.0 - 0.5, T(38.2), "Hand Layout", size=SZ_SUB, color=C_MUTED)
    cv.text(55.25 + uv_w / 4.0 + 0.4, T(38.2), "Actual UV Input", size=SZ_SUB, weight="bold", color=C_HERO)

    cv.image(uv_path, cx=55.25, cy=uv_cy, w=uv_w, z=8, knockout_white=False, crop=False)
    cv.ax.add_patch(
        Rectangle((uv_x0, uv_y0), uv_w / 2.0, uv_h, fc="none", ec=C_HERO, lw=0.45, zorder=9)
    )
    cv.ax.add_patch(
        Rectangle((55.25, uv_y0), uv_w / 2.0, uv_h, fc="none", ec=C_HERO, lw=0.75, zorder=10)
    )
    cv.ax.plot([55.25, 55.25], [uv_y0, uv_y0 + uv_h], color="white", lw=0.5, ls="--", alpha=0.75, zorder=11)

    # Arrows: Route A & B -> Hero
    cv.arrow([(35.0, T(20.2)), (37.5, T(20.2))], color=C_HERO, lw=LW_BASE, head=1.3)
    cv.arrow([(35.0, T(47.8)), (37.5, T(47.8))], color=C_HERO, lw=LW_BASE, head=1.3)

    # -----------------------------------------------------------------------
    # Column 3: Frozen Encoders (Ice Blue + Snow) & Trainable Probes (Coral + Flame)
    # Widened to 31.0 mm (x = 76.0..107.0) so TouchDojo-JEPA fits on one line at SZ_SUB.
    # -----------------------------------------------------------------------
    cv.text(91.5, T(4.0), "3. Frozen Probing", size=SZ_HEAD, weight="bold", color="black")

    # Top card: Frozen Encoders (Ice Blue)
    draw_grad_card(cv, 76.0, T(35.8), 31.0, 28.0, C_HERO_TOP, C_HERO_BOT, C_HERO, lw=LW_BASE, radius=0.8, z=3)
    cv.icon_snow(80.6, T(11.3), 2.3, color=C_HERO, lw=0.55)
    cv.text(93.1, T(11.3), "Frozen Encoders", size=SZ_BODY, weight="bold", color=C_HERO)
    cv.rule(78.0, 105.0, T(14.5), lw=0.45, color=C_HERO_SOFT)
    draw_encoder_schematics(cv, x0=77.4, sx=98.3, y_td0=T(18.8), y_jepa=T(24.9), y_ext=T(31.4))

    # Bottom card: Trainable Decoder / Probes (Warm Coral-Rose + Flame SVG)
    draw_grad_card(cv, 76.0, T(60.0), 31.0, 20.2, C_WARM_TOP, C_WARM_BOT, C_WARM, lw=LW_BASE, radius=0.8, z=3)
    cv.icon_flame(80.5, T(43.3), 2.5, color=C_WARM)
    cv.text(93.1, T(43.3), "Decoder / Probes", size=SZ_BODY, weight="bold", color=C_WARM)
    cv.rule(78.0, 105.0, T(46.6), lw=0.45, color=C_WARM_SOFT)
    draw_probe_schematics(cv, [82.3, 91.5, 100.7], T(51.8), T(57.2))

    # Arrows: Hero -> Frozen Encoders -> Trainable Decoder / Probes
    cv.arrow([(73.0, T(20.2)), (76.0, T(20.2))], color=C_HERO, lw=LW_HERO, head=1.35)
    cv.arrow([(91.5, T(35.8)), (91.5, T(39.8))], color=C_WARM, lw=LW_BASE, head=1.3)

    # -----------------------------------------------------------------------
    # Column 4: Evaluation Suite (Unified Red C_WARM, x = 110.5..154.0, w = 43.5)
    # -----------------------------------------------------------------------
    cv.text(132.25, T(4.0), "4. Evaluation Suite", size=SZ_HEAD, weight="bold", color="black")

    # Tier 1: Training-Time Eval (header + compact real GT -> Enc/z/Dec -> real Recon strip)
    draw_grad_card(cv, 110.5, T(22.8), 43.5, 15.0, C_WARM_TOP, C_WARM_BOT, C_WARM, lw=LW_BASE, radius=0.8, z=3)
    cv.box(110.5, T(22.8), 6.4, 15.0, fill=C_EVAL_RED, stroke="none", radius=0.8, z=4)
    cv.text(113.7, T(15.3), "1", size=SZ_HEAD, weight="bold", color="white")
    cv.text(118.5, T(10.6), "Training-Time Eval", size=SZ_BODY, weight="bold", color=C_EVAL_RED, ha="left")

    # Tier 2: Frozen Benchmark (Option A: unboxed bold dimension names + aligned muted cues, no sparkline)
    draw_grad_card(cv, 110.5, T(42.6), 43.5, 17.6, C_WARM_TOP, C_WARM_BOT, C_WARM, lw=LW_BASE, radius=0.8, z=3)
    cv.box(110.5, T(42.6), 6.4, 17.6, fill=C_EVAL_RED, stroke="none", radius=0.8, z=4)
    cv.text(113.7, T(33.8), "2", size=SZ_HEAD, weight="bold", color="white")
    cv.text(118.5, T(27.8), "Frozen Benchmark", size=SZ_BODY, weight="bold", color=C_EVAL_RED, ha="left")
    for y_row, dim_name, desc in (
        (T(31.8), "Spatial", "· Area, load, contact"),
        (T(35.4), "Physical", "· Force & wrench (SI)"),
        (T(39.0), "Predictive", "· ΔF, event, phase"),
    ):
        cv.text(118.5, y_row, dim_name, size=SZ_SUB, weight="bold", color=C_INK, ha="left")
        cv.text(131.2, y_row, desc, size=SZ_SUB, color=C_SLATE, ha="left")

    # Tier 3: Sim & Real Validation (header + Sim | Real placeholders)
    draw_grad_card(cv, 110.5, T(60.0), 43.5, 15.2, C_WARM_TOP, C_WARM_BOT, C_WARM, lw=LW_BASE, radius=0.8, z=3)
    cv.box(110.5, T(60.0), 6.4, 15.2, fill=C_EVAL_RED, stroke="none", radius=0.8, z=4)
    cv.text(113.7, T(52.4), "3", size=SZ_HEAD, weight="bold", color="white")
    cv.text(118.5, T(47.6), "Sim & Real Validation", size=SZ_BODY, weight="bold", color=C_EVAL_RED, ha="left")

    draw_hierarchy_schematics(cv, T(17.5), T(54.4))

    # Fan-out arrows from Decoder / Probes to Evaluation Suite
    cv.line([(107.0, T(49.5)), (108.7, T(49.5))], color=C_EVAL_RED, lw=LW_BASE)
    cv.line([(108.7, T(15.3)), (108.7, T(52.4))], color=C_EVAL_RED, lw=LW_BASE)
    for target_y in (T(15.3), T(33.8), T(52.4)):
        cv.arrow([(108.7, target_y), (110.5, target_y)], color=C_EVAL_RED, lw=LW_BASE, head=1.2)

    # -----------------------------------------------------------------------
    # Minimal 2-item Bottom Key Strip (Snowflake = Frozen, Flame = Trainable)
    # -----------------------------------------------------------------------
    cv.rule(2.0, 154.0, T(62.2), lw=0.45, color=C_RULE)
    cv.icon_snow(49.5, T(65.0), 2.3, color=C_HERO, lw=0.5)
    cv.text(52.1, T(65.0), "Frozen weights", size=SZ_SUB, color=C_MUTED, ha="left")

    cv.icon_flame(83.0, T(65.0), 2.5, color=C_WARM)
    cv.text(85.5, T(65.0), "Trainable weights", size=SZ_SUB, color=C_MUTED, ha="left")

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
