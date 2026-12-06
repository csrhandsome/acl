"""Generate Evaluation Protocol Figure: Connected 3-Stage Pipeline (PNG + SVG only).

User Design Notes:
  - Address previous critique: do NOT separate the 3 stages into disconnected islands,
    and do NOT hand-draw toy MANO UV thumbnails when real assets exist in assets/fig1/.
  - Connect the 3 evaluation stages along a clear left-to-right spine (inspired by Fig 1):
      1) Stage 1 (Training-Time Evaluation): Real MANO UV Atlas -> Trainable Encoder
         (TouchDojo-0 XS-XL / SharpaWave Deform Encoder / ViT, flame) + Trainable Decoder (flame) -> verify
         Reconstruction Loss & Scaling.
      2) Freeze Gate (snowflake): Explicitly freezes the trained Encoder and brings in
         External Frozen Encoders (LingBot-Touch, Tactile-JEPA, etc.) on the same spine.
      3) Stage 2 (Frozen Benchmark Probing, top-right) & Stage 3 (Sim & Real Validation,
         bottom-right): Both consume the SAME Frozen Encoders!
         - Stage 2 trains lightweight Probes (Proj., k-NN, Attn.) for Contact, Force, Dynamics.
         - Stage 3 trains a Policy Head (flame) and evaluates in Simulation & Real-World
           (with two BLANK dashed image slots for user-supplied Sim/Real screenshots).
  - Unified PingFang SC font (assets/shared/fonts/) + strict 3-tier font sizes
    (SZ_HEAD=7.8, SZ_BODY=6.5, SZ_SUB=5.8) from palettes.py.
  - No L0/L1/L2 labels; no PDF generation per AGENTS.md.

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
# Visual system constants (ACL full-width 156 mm)
# ---------------------------------------------------------------------------
W, H = 156.0, 78.0
T = lambda top_mm: H - top_mm  # top-down mm helper  # noqa: E731

TH = get_theme(DEFAULT_PALETTE)
C_INK = TH.ink
C_SLATE = TH.slate
C_MUTED = TH.muted
C_RULE = TH.rule

# Stage 1: Training-Time Evaluation (Sage-Teal)
C_TRAIN = TH.in_stroke
C_TRAIN_FILL = TH.in_fill
C_TRAIN_SOFT = TH.in_soft

# Freeze Gate (Slate-Violet)
C_FROZ = TH.frozen
C_FROZ_FILL = TH.frozen_fill
C_FROZ_SOFT = TH.frozen_soft

# Stage 2: Frozen Benchmark Probing (Cerulean Blue Hero)
C_BENCH = TH.hero
C_BENCH_FILL = TH.hero_fill
C_BENCH_SOFT = TH.hero_soft

# Stage 3: Sim & Real Validation (Warm Ochre/Amber)
C_SIM = TH.l2
C_SIM_FILL = TH.l2_fill
C_SIM_SOFT = TH.l2_soft

C_FLAME = TH.flame
C_SNOW = TH.snow
C_ACCENT = TH.accent

LW_OUTER = 0.75
LW_INNER = 0.55


def draw_encoder_icon(cv, cx, cy, stroke, fc="white"):
    """3-layer spatial encoder trapezoid/block icon."""
    xs = [cx - 4.2, cx - 1.4, cx + 1.2]
    hs = [5.0, 3.8, 2.6]
    ws = [2.2, 2.0, 1.8]
    for xi, wi, hi in zip(xs, ws, hs):
        cv.ax.add_patch(
            FancyBboxPatch(
                (xi, cy - hi / 2.0), wi, hi,
                boxstyle="round,pad=0.0,rounding_size=0.25",
                fc=fc, ec=stroke, lw=0.5, zorder=6,
            )
        )


def draw_decoder_icon(cv, cx, cy, stroke):
    """Symmetric decoder trapezoid + small reconstructed patch."""
    cv.ax.add_patch(
        Polygon(
            [(cx - 3.6, cy + 1.4), (cx - 0.6, cy + 2.4), (cx - 0.6, cy - 2.4), (cx - 3.6, cy - 1.4)],
            closed=True, fc="white", ec=stroke, lw=0.5, zorder=6,
        )
    )
    cv.ax.add_patch(Rectangle((cx + 0.4, cy - 2.2), 3.6, 4.4, fc=TH.dark_bg, ec=stroke, lw=0.5, zorder=6))
    cv.ax.add_patch(Circle((cx + 1.8, cy + 0.6), 0.75, fc=C_ACCENT, ec="none", zorder=7))
    cv.ax.add_patch(Circle((cx + 2.8, cy - 0.6), 0.55, fc=TH.hero_base, ec="none", zorder=7))


def draw_probe_triad(cv, cx, cy):
    """Standardized low-capacity probe icons (Proj., k-NN, Attn.)."""
    px = cx - 5.2
    for dy in (-1.1, 1.1):
        cv.ax.add_patch(Circle((px - 1.2, cy + dy), 0.45, fc="white", ec=C_BENCH, lw=0.45, zorder=6))
        cv.ax.add_patch(Circle((px + 1.2, cy + dy), 0.45, fc="white", ec=C_BENCH, lw=0.45, zorder=6))
    cv.line([(px - 0.8, cy - 1.1), (px + 0.8, cy + 1.1)], color=C_BENCH, lw=0.4)
    cv.line([(px - 0.8, cy + 1.1), (px + 0.8, cy - 1.1)], color=C_BENCH, lw=0.4)

    kx = cx
    cv.ax.add_patch(Circle((kx, cy), 1.8, fc="white", ec=C_BENCH, lw=0.45, ls="--", zorder=6))
    for dx, dy in [(-0.6, 0.5), (0.6, 0.6), (0.4, -0.6), (-0.5, -0.5)]:
        cv.ax.add_patch(Circle((kx + dx, cy + dy), 0.32, fc=C_BENCH, ec="none", zorder=7))

    ax = cx + 5.2
    cv.ax.add_patch(
        Polygon([(ax, cy + 1.5), (ax - 1.4, cy - 1.2), (ax + 1.4, cy - 1.2)], closed=True, fc="white", ec=C_BENCH, lw=0.45, zorder=6)
    )


def draw():
    os.makedirs("assets/fig_protocol", exist_ok=True)
    uv_path = os.path.join("assets", "fig1", "_mano_uv_atlas.png")
    assert os.path.exists(uv_path), f"Missing real MANO UV asset: {uv_path}"

    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()

    # Top section headers (3-tier hierarchy: SZ_HEAD = 7.8)
    cv.text(24.5, T(4.0), "1. Training-Time Evaluation", size=SZ_HEAD, weight="bold", color=C_TRAIN)
    cv.text(60.5, T(4.0), "2. Freeze Gate", size=SZ_HEAD, weight="bold", color=C_FROZ)
    cv.text(114.5, T(4.0), "3. Downstream Frozen Evaluation", size=SZ_HEAD, weight="bold", color=C_BENCH)

    # =======================================================================
    # STAGE 1: Training-Time Evaluation (x = 2.0 .. 47.0, y = T(68.5)..T(7.5))
    # =======================================================================
    s1_x, s1_w = 2.0, 45.0
    s1_y, s1_h = T(68.5), 61.0
    cv.box(s1_x, s1_y, s1_w, s1_h, fill=C_TRAIN_FILL, stroke=C_TRAIN, lw=LW_OUTER, radius=2.2, z=2)

    # Top card: Real Unified MANO UV Input
    cv.box(4.5, T(27.5), 40.0, 18.0, fill="white", stroke=C_TRAIN_SOFT, lw=LW_INNER, radius=1.6, z=3)
    cv.text(24.5, T(11.8), "Unified MANO UV Input", size=SZ_BODY, weight="bold", color=C_INK)
    cv.image(uv_path, cx=24.5, cy=T(19.6), w=23.0, z=6, knockout_white=False, crop=False)
    cv.ax.add_patch(Rectangle((24.5 - 11.5, T(19.6) - 5.75), 23.0, 11.5, fc="none", ec=C_TRAIN, lw=0.45, zorder=7))

    # Middle card: Trainable Encoder (connected directly to Freeze Gate!)
    cv.box(4.5, T(46.0), 40.0, 15.0, fill="white", stroke=C_TRAIN, lw=0.65, radius=1.6, z=3)
    cv.icon_flame(8.0, T(34.2), 2.3, color=C_FLAME)
    cv.text(25.5, T(34.2), "Trainable Encoder", size=SZ_BODY, weight="bold", color=C_INK)
    # Use the official encoder name and an ampersand for the separate ViT baseline.
    cv.text(24.5, T(38.3), "TouchDojo-0 (XS–XL)", size=SZ_SUB, weight="bold", color=C_TRAIN)
    cv.text(24.5, T(41.35), "SharpaWave Deform Encoder", size=SZ_SUB, color=C_MUTED)
    cv.text(24.5, T(44.2), "ViT & JEPA", size=SZ_SUB, color=C_MUTED)

    # Bottom card: Trainable Decoder -> Recon Loss & Scaling Check
    cv.box(4.5, T(66.0), 40.0, 16.5, fill="white", stroke=C_TRAIN_SOFT, lw=LW_INNER, radius=1.6, z=3)
    cv.icon_flame(8.0, T(52.5), 2.3, color=C_FLAME)
    cv.text(25.5, T(52.5), "Recon. Decoder & Loss", size=SZ_BODY, weight="bold", color=C_INK)
    draw_decoder_icon(cv, 10.2, T(59.8), C_TRAIN)
    cv.text(28.5, T(58.0), "Latent-Only UV Recon.", size=SZ_SUB, color=C_INK)
    cv.text(28.5, T(61.8), "Val Loss · Scaling", size=SZ_SUB, color=C_MUTED)

    # Internal vertical arrows in Stage 1
    cv.arrow([(24.5, T(27.5)), (24.5, T(31.0))], color=C_TRAIN, lw=0.65, head=1.15)
    cv.arrow([(24.5, T(46.0)), (24.5, T(49.5))], color=C_TRAIN, lw=0.65, head=1.15)

    # =======================================================================
    # FREEZE GATE (x = 50.5 .. 70.5) — Connects Stage 1 Encoder to Stage 2 & 3
    # =======================================================================
    fg_x, fg_w = 50.5, 20.0
    cv.ax.add_patch(
        FancyBboxPatch(
            (fg_x, s1_y), fg_w, s1_h,
            boxstyle="round,pad=0.0,rounding_size=2.2",
            fc=C_FROZ_FILL, ec=C_FROZ, lw=LW_OUTER, ls="--", zorder=2,
        )
    )
    cv.icon_snow(60.5, T(13.5), 3.4, color=C_SNOW, lw=0.6)
    cv.text(60.5, T(19.5), "Freeze", size=SZ_BODY, weight="bold", color=C_FROZ)

    # Top sub-box: Frozen Trained Encoder (from Stage 1!)
    cv.box(52.3, T(38.5), 16.4, 14.0, fill="white", stroke=C_FROZ, lw=0.6, radius=1.4, z=3)
    draw_encoder_icon(cv, 60.5, T(28.5), C_FROZ)
    cv.text(60.5, T(34.0), "Trained", size=SZ_SUB, weight="bold", color=C_INK)
    cv.text(60.5, T(36.8), "Encoder", size=SZ_SUB, color=C_MUTED)

    # Plus External Frozen Encoders entering the benchmark!
    cv.text(60.5, T(42.0), "+ External", size=SZ_SUB, weight="bold", color=C_FROZ)
    cv.box(52.3, T(65.5), 16.4, 20.0, fill="white", stroke=C_FROZ_SOFT, lw=LW_INNER, radius=1.4, z=3)
    cv.icon_snow(55.0, T(48.8), 2.0, color=C_SNOW, lw=0.5)
    cv.text(62.0, T(48.8), "Baselines", size=SZ_SUB, weight="bold", color=C_INK)
    cv.rule(54.0, 67.0, T(51.8), lw=0.4, color=C_FROZ_SOFT)
    cv.text(60.5, T(55.2), "LingBot-Touch", size=SZ_SUB, color=C_MUTED)
    cv.text(60.5, T(58.8), "Tactile-JEPA", size=SZ_SUB, color=C_MUTED)
    cv.text(60.5, T(62.4), "AnyTouch2/Sparsh", size=SZ_SUB, color=C_MUTED)

    # Spine Arrow: Stage 1 Trainable Encoder -> Freeze Gate Frozen Encoder
    cv.arrow([(44.5, T(38.5)), (50.5, T(38.5))], color=C_FROZ, lw=0.8, head=1.3)

    # =======================================================================
    # STAGE 2 (Top-Right): Frozen Benchmark Probing (x = 75.0 .. 154.0)
    # =======================================================================
    s2_x, s2_w = 75.0, 79.0
    s2_y, s2_h = T(36.5), 29.0
    cv.box(s2_x, s2_y, s2_w, s2_h, fill=C_BENCH_FILL, stroke=C_BENCH, lw=LW_OUTER, radius=2.2, z=2)
    cv.text(77.5, T(10.8), "Frozen Benchmark Probing", size=SZ_BODY, weight="bold", color=C_BENCH, ha="left")
    cv.text(151.5, T(10.8), "Multi-Encoder Fair Eval", size=SZ_SUB, color=C_MUTED, ha="right")

    # Card 2a: Standardized Probes (Flame)
    cv.box(77.2, T(34.5), 24.5, 20.5, fill="white", stroke=C_BENCH_SOFT, lw=LW_INNER, radius=1.5, z=3)
    draw_probe_triad(cv, 89.45, T(19.0))
    cv.icon_flame(79.0, T(25.2), 1.9, color=C_FLAME)
    cv.text(90.8, T(25.2), "Standard Probes", size=SZ_BODY, weight="bold", color=C_INK)
    cv.text(89.45, T(29.0), "Proj. · k-NN · Attn.", size=SZ_SUB, color=C_MUTED)
    cv.text(89.45, T(32.2), "Fixed Episode Splits", size=SZ_SUB, color=C_MUTED)

    # Card 2b: Physical & Temporal Targets
    cv.box(104.5, T(34.5), 26.5, 20.5, fill="white", stroke=C_BENCH_SOFT, lw=LW_INNER, radius=1.5, z=3)
    cv.text(117.75, T(17.5), "Readout Targets", size=SZ_BODY, weight="bold", color=C_INK)
    cv.rule(107.0, 128.5, T(20.5), lw=0.4, color=C_BENCH_SOFT)
    cv.text(117.75, T(24.0), "Contact (load, area)", size=SZ_SUB, color=C_INK)
    cv.text(117.75, T(27.8), "Verified Force / Wrench", size=SZ_SUB, color=C_INK)
    cv.text(117.75, T(31.6), "Temporal (ΔF, event, slip)", size=SZ_SUB, color=C_MUTED)

    # Card 2c: Metrics
    cv.box(133.8, T(34.5), 18.0, 20.5, fill="white", stroke=C_BENCH_SOFT, lw=LW_INNER, radius=1.5, z=3)
    cv.text(142.8, T(18.5), "R² / MAE", size=SZ_BODY, weight="bold", color=C_BENCH)
    cv.text(142.8, T(22.5), "NRMSE / F1", size=SZ_BODY, weight="bold", color=C_BENCH)
    cv.rule(136.0, 149.5, T(25.5), lw=0.4, color=C_BENCH_SOFT)
    cv.text(142.8, T(28.8), "3 Seeds", size=SZ_SUB, color=C_INK)
    cv.text(142.8, T(32.0), "95% Boot. CI", size=SZ_SUB, color=C_MUTED)

    cv.arrow([(101.7, T(24.2)), (104.5, T(24.2))], color=C_BENCH, lw=0.65, head=1.1)
    cv.arrow([(131.0, T(24.2)), (133.8, T(24.2))], color=C_BENCH, lw=0.65, head=1.1)

    # =======================================================================
    # STAGE 3 (Bottom-Right): Sim & Real Validation (x = 75.0 .. 154.0)
    # =======================================================================
    s3_y, s3_h = T(68.5), 29.0
    cv.box(s2_x, s3_y, s2_w, s3_h, fill=C_SIM_FILL, stroke=C_SIM, lw=LW_OUTER, radius=2.2, z=2)
    cv.text(77.5, T(42.8), "Sim & Real Validation", size=SZ_BODY, weight="bold", color=C_SIM, ha="left")
    cv.text(151.5, T(42.8), "Downstream Policy Rollouts", size=SZ_SUB, color=C_MUTED, ha="right")

    # Card 3a: Policy Head (Flame)
    cv.box(77.2, T(66.5), 18.0, 20.5, fill="white", stroke=C_SIM_SOFT, lw=LW_INNER, radius=1.5, z=3)
    cv.icon_flame(80.2, T(49.8), 2.1, color=C_FLAME)
    cv.text(87.8, T(49.8), "Policy", size=SZ_BODY, weight="bold", color=C_INK)
    cv.rule(79.5, 92.8, T(53.0), lw=0.4, color=C_SIM_SOFT)
    cv.text(86.2, T(56.8), "Frozen Enc.", size=SZ_SUB, color=C_FROZ)
    cv.text(86.2, T(60.2), "+ Action Head", size=SZ_SUB, color=C_MUTED)
    cv.text(86.2, T(63.6), "(BC / DP / ACT)", size=SZ_SUB, color=C_MUTED)

    # Card 3b: Two BLANK Placeholder Slots for Simulation & Real-World Images
    ph_w, ph_h = 17.5, 16.5
    ph_top = T(62.5)
    # Simulation blank slot
    cv.ax.add_patch(
        FancyBboxPatch(
            (98.0, ph_top), ph_w, ph_h,
            boxstyle="round,pad=0.0,rounding_size=1.0",
            fc="white", ec=C_SIM, lw=0.7, ls="--", zorder=4,
        )
    )
    cv.text(98.0 + ph_w / 2.0, ph_top + ph_h / 2.0, "Simulation\n[Image Slot]", size=SZ_SUB, color=C_MUTED)
    cv.text(98.0 + ph_w / 2.0, T(65.0), "Simulation", size=SZ_BODY, weight="bold", color=C_INK)

    # Real-World blank slot
    cv.ax.add_patch(
        FancyBboxPatch(
            (117.0, ph_top), ph_w, ph_h,
            boxstyle="round,pad=0.0,rounding_size=1.0",
            fc="white", ec=C_SIM, lw=0.7, ls="--", zorder=4,
        )
    )
    cv.text(117.0 + ph_w / 2.0, ph_top + ph_h / 2.0, "Real-World\n[Image Slot]", size=SZ_SUB, color=C_MUTED)
    cv.text(117.0 + ph_w / 2.0, T(65.0), "Real-World", size=SZ_BODY, weight="bold", color=C_INK)

    # Card 3c: Outcomes (TBD)
    cv.box(137.3, T(66.5), 14.5, 20.5, fill="white", stroke=C_SIM_SOFT, lw=LW_INNER, radius=1.5, z=3)
    cv.text(144.55, T(50.5), "Metrics", size=SZ_BODY, weight="bold", color=C_SIM)
    cv.text(144.55, T(54.2), "/ Loss", size=SZ_BODY, weight="bold", color=C_SIM)
    cv.rule(139.5, 149.6, T(57.2), lw=0.4, color=C_SIM_SOFT)
    cv.text(144.55, T(60.5), "Success /", size=SZ_SUB, color=C_MUTED)
    cv.text(144.55, T(63.8), "Ctrl (TBD)", size=SZ_SUB, color=C_MUTED)

    cv.arrow([(95.2, T(54.2)), (98.0, T(54.2))], color=C_SIM, lw=0.65, head=1.1)
    cv.arrow([(134.5, T(54.2)), (137.3, T(54.2))], color=C_SIM, lw=0.65, head=1.1)

    # =======================================================================
    # BRANCHING ARROWS FROM FREEZE GATE -> STAGE 2 & STAGE 3
    # =======================================================================
    cv.line([(70.5, T(38.5)), (72.8, T(38.5))], color=C_FROZ, lw=0.8)
    cv.line([(72.8, T(24.2)), (72.8, T(54.2))], color=C_FROZ, lw=0.8)
    cv.arrow([(72.8, T(24.2)), (75.0, T(24.2))], color=C_BENCH, lw=0.8, head=1.25)
    cv.arrow([(72.8, T(54.2)), (75.0, T(54.2))], color=C_SIM, lw=0.8, head=1.25)

    # =======================================================================
    # BOTTOM KEY STRIP
    # =======================================================================
    cv.rule(2.0, 154.0, T(71.5), lw=0.45, color=C_RULE)
    cv.icon_snow(38.0, T(74.8), 2.3, color=C_SNOW, lw=0.5)
    cv.text(40.8, T(74.8), "Frozen encoder weights", size=SZ_SUB, color=C_MUTED, ha="left")

    cv.icon_flame(82.0, T(74.8), 2.5, color=C_FLAME)
    cv.text(84.6, T(74.8), "Trainable encoder / decoder / probes / policy", size=SZ_SUB, color=C_MUTED, ha="left")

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

    out_stem = os.path.join("img", "fig_eval_protocol")
    cv.save(out_stem, formats=("svg", "png"))
    print(f"Saved: {out_stem}.svg, {out_stem}.png")


if __name__ == "__main__":
    draw()
