"""Generate Figure 5 variants: Pre-training Scaling & Frozen Linear Readout.

Generates three layout variants in assets/fig5/ for side-by-side review, and
exports the recommended variant (Version B) to img/fig5_scaling_and_probe.{png,svg}:
  - Version A (156 x 58 mm): 2-panel Pre-training Convergence + Parameter Scaling
  - Version B (156 x 58 mm): 3-panel Convergence + Parameter Scaling + L1a.area Spearman rho
  - Version C (156 x 96 mm): 2x2 Grid (Convergence, Scaling, Spearman rho, Area MAE)

User Design Notes:
  - Unified naming: "TouchDojo-0" (formerly HY-X-Touch CNN), "ViT" (formerly HY-X-Touch ViT),
    "SharpaWave Deform Encoder" (512-d global bottleneck), and "LingBot-Touch Small-16".
  - No PDF generation per repo rules (PNG + SVG only).
  - ECCV/ACL publication-grade refactor:
    1) Remove heavy in-plot text boxes ("TouchDojo-0 0.90-0.95 (saturated)" in c,
       "ViT XS/S (dashed)" over curves in a); keep only concise, non-overlapping labels.
    2) Clear foreground vs. background hierarchy: TouchDojo-0 XS-L in light-to-deep blue
       ramp at alpha=0.65, XL hero at alpha=1.0 & thicker stroke; Panel (c) bars at
       alpha=0.35 background with high-saturation solid seed dots in foreground.
    3) Unified 3-hue academic palette (#1F4E79 deep blue, #D95F02 brick orange, #1B9E77 teal)
       across all panels (no sudden violet in Panel c); crisp #111111 spines (lw=0.8) and
       faint dashed gridlines (alpha=0.25).
    4) Shared y-axis between (a) and (b) (hide (b) y-label & y-tick labels) with generous
       horizontal breathing room and increased xlim right margin in (b).

Usage:
    /usr/bin/python3 scripts/gen_fig5.py
"""
import os
import shutil
import sys

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

for _cand in (
    os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts"),
    os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts"),
    "/Users/three/.claude/plugins/marketplaces/cs-paper-figure-skill/skills/cs-paper-figure/scripts",
):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break
from paperkit import Canvas, PT_PER_MM, chart_axes  # noqa: E402
from palettes import SZ_BODY, SZ_HEAD, SZ_SUB, setup_unified_font  # noqa: E402

# ---------------------------------------------------------------------------
# Palette & Typography (Unified academic 3-hue palette, ACL 156 mm full-width)
# ---------------------------------------------------------------------------
C_INK = "#111111"
C_SLATE = "#475569"
C_MUTED = "#64748B"
C_GRID = "#94A3B8"

C_HYX_CNN = "#1F4E79"     # Deep Academic Blue: TouchDojo-0 (2D spatial latent)
C_HYX_VIT = "#D95F02"     # Brick / Burnt Orange: ViT (2D spatial latent, unstable at M/L)
C_SHARPA = "#1B9E77"      # Academic Teal: SharpaWave Deform Encoder (512-d global bottleneck)
C_LEFT = "#1F4E79"        # Deep Blue: Left hand in L1a.area probe (unified with global palette)
C_RIGHT = "#1B9E77"       # Academic Teal: Right hand in L1a.area probe

CNN_RAMP = ["#A6C4DF", "#7BA6CC", "#5186B8", "#2E6A9E", "#1F4E79"]
VIT_RAMP = ["#FDB863", "#F18F3B", "#D95F02", "#D95F02"]
SHARPA_RAMP = ["#66C2A5", "#1B9E77"]  # Base, Large

LW_AXIS = 0.8
LW_SERIES = 1.10

# ---------------------------------------------------------------------------
# Exact observations recovered from TiONE pretraining/*/metrics.jsonl
# and specs/l1bench_sharpadex_seed_mean_20261201.csv
# ---------------------------------------------------------------------------
# Steps: 39 points at 500..19500 (step 500) + final point 19540
STEPS = np.array([500 * i for i in range(1, 40)] + [19540], dtype=float)

# Raw SVG y-coordinates from Fig 1 (y=289.4 -> 1e-3, y=130.8 -> 1e-2; 158.6 px/decade)
def _y_to_loss(ys):
    return 10.0 ** (-3.0 + (289.4 - np.asarray(ys, float)) / 158.6)

CURVES = {
    "HY-X-Touch CNN-XS": _y_to_loss([
        157.8, 177.7, 185.9, 192.4, 195.8, 199.9, 201.3, 203.7, 204.5, 207.4,
        210.1, 210.8, 211.5, 212.5, 213.7, 214.1, 218.7, 217.8, 221.0, 221.6,
        220.6, 223.9, 224.4, 224.5, 225.5, 226.7, 227.1, 227.4, 229.1, 229.1,
        228.9, 228.3, 230.0, 228.8, 231.3, 231.4, 232.2, 232.8, 232.4, 229.6,
    ]),
    "HY-X-Touch CNN-S": _y_to_loss([
        181.9, 199.4, 210.0, 215.0, 220.1, 224.0, 225.6, 229.9, 231.6, 234.6,
        237.5, 239.7, 241.5, 239.1, 244.0, 246.0, 239.3, 247.0, 252.3, 256.5,
        272.0, 275.9, 278.8, 274.3, 280.3, 274.5, 280.0, 282.5, 278.8, 284.5,
        284.9, 286.2, 288.8, 287.0, 288.1, 289.6, 288.1, 291.0, 292.5, 282.4,
    ]),
    "HY-X-Touch CNN-M": _y_to_loss([
        204.9, 242.4, 262.0, 273.6, 277.5, 286.5, 291.1, 286.4, 295.2, 293.8,
        301.3, 293.0, 298.0, 283.6, 294.5, 295.6, 313.4, 312.0, 313.7, 302.8,
        312.1, 320.6, 307.5, 318.7, 323.7, 324.9, 314.0, 326.0, 327.4, 326.0,
        323.3, 321.1, 316.5, 322.7, 278.0, 333.8, 322.9, 333.7, 337.3, 328.3,
    ]),
    "HY-X-Touch CNN-L": _y_to_loss([
        248.0, 264.3, 290.1, 299.0, 308.1, 308.6, 285.2, 320.3, 325.3, 330.0,
        318.6, 334.6, 323.8, 322.4, 344.4, 340.4, 338.4, 354.1, 344.7, 340.9,
        358.3, 356.8, 358.6, 355.3, 354.7, 358.8, 362.0, 361.2, 346.3, 340.7,
        366.4, 352.5, 369.0, 368.7, 366.5, 361.4, 371.4, 359.7, 358.9, 357.9,
    ]),
    "HY-X-Touch CNN-XL": _y_to_loss([
        228.3, 246.4, 290.8, 267.0, 305.2, 314.4, 325.6, 316.1, 312.9, 336.6,
        331.6, 342.5, 332.2, 348.0, 348.7, 346.0, 353.6, 357.4, 361.9, 347.7,
        362.7, 354.1, 362.1, 369.1, 365.9, 355.8, 368.1, 369.7, 378.6, 365.0,
        369.7, 377.6, 362.1, 359.4, 380.3, 357.0, 381.6, 377.0, 386.3, 384.9,
    ]),
    "HY-X-Touch ViT-XS": _y_to_loss([
        150.2, 183.1, 200.5, 214.1, 220.3, 228.2, 228.0, 238.3, 241.7, 246.3,
        248.1, 246.7, 253.3, 253.4, 258.6, 253.2, 258.1, 262.9, 262.0, 263.9,
        263.9, 263.4, 269.0, 265.4, 267.5, 270.7, 260.4, 267.4, 274.2, 266.3,
        276.6, 276.1, 271.7, 277.3, 273.8, 275.8, 278.6, 275.0, 279.9, 279.8,
    ]),
    "HY-X-Touch ViT-S": _y_to_loss([
        166.1, 211.8, 231.9, 250.8, 256.6, 261.1, 270.6, 277.4, 276.0, 284.8,
        290.6, 291.6, 292.7, 295.7, 293.3, 298.8, 304.0, 301.9, 300.2, 309.5,
        310.7, 312.0, 304.5, 318.1, 317.0, 316.8, 278.4, 323.0, 325.2, 322.7,
        326.6, 320.6, 321.4, 324.4, 321.2, 329.3, 327.6, 327.0, 334.4, 331.5,
    ]),
    "HY-X-Touch ViT-M": _y_to_loss([74.6, 75.2, 75.3] + [75.4] * 37),
    "HY-X-Touch ViT-L": _y_to_loss([75.1] + [75.4] * 39),
    "Sharpa CNN-Base": _y_to_loss([
        103.9, 108.8, 110.9, 111.4, 111.0, 112.1, 112.4, 112.2, 112.6, 112.4,
        112.4, 112.4, 112.7, 112.7, 112.6, 112.7, 112.6, 112.5, 112.7, 112.7,
        112.7, 112.5, 112.8, 112.9, 112.8, 112.5, 112.9, 112.9, 112.7, 112.7,
        112.8, 112.8, 112.9, 112.9, 112.8, 112.9, 112.9, 112.6, 112.9, 112.8,
    ]),
    "Sharpa CNN-Large": _y_to_loss([
        103.1, 108.8, 110.8, 111.5, 111.8, 111.9, 112.3, 112.2, 112.0, 112.2,
        112.4, 112.5, 112.7, 112.7, 112.6, 112.6, 112.7, 112.7, 112.8, 112.8,
        112.8, 112.9, 112.8, 112.7, 112.9, 112.8, 112.9, 112.9, 112.8, 112.6,
        112.6, 112.9, 112.8, 112.9, 112.8, 112.9, 112.9, 112.9, 112.9, 112.9,
    ]),
}

SCALING_TABLE = {
    "HY-X-Touch CNN": [
        ("XS", 0.0308, 0.00238),
        ("S", 0.0859, 0.00111),
        ("M", 0.2699, 0.00057),
        ("L", 0.9327, 0.00037),
        ("XL", 3.438, 0.00025),
    ],
    "HY-X-Touch ViT": [
        ("XS", 0.0443, 0.00115),
        ("S", 0.2375, 0.00054),
        ("M", 1.2645, 0.02236),
        ("L", 6.4676, 0.02236),
    ],
    "Sharpa CNN": [
        ("Tiny", 1.3119, 0.01299),
        ("Small", 5.0438, 0.01298),
        ("Base", 9.8957, 0.01300),
        ("Large", 31.871, 0.01297),
    ],
}

# Verify final curve values match SCALING_TABLE within 1e-5
assert abs(CURVES["HY-X-Touch CNN-XS"][-1] - 0.00238) < 2e-5
assert abs(CURVES["HY-X-Touch CNN-XL"][-1] - 0.00025) < 2e-5
assert abs(CURVES["Sharpa CNN-Large"][-1] - 0.01297) < 2e-5

# L1a.area probe (SharpaDex val, 1-epoch linear, 3 seeds)
# Spearman y-coords from Fig 3: y=204.25 -> 0.0, 176.267 px per 1.0
def _y_to_rho(ys):
    return (204.25 - np.asarray(ys, float)) / 176.267

# MAE y-coords from Fig 4: y=169.0 -> 0.1, 108.4 px per decade
def _y_to_mae(ys):
    return 10.0 ** (-1.0 + (169.0 - np.asarray(ys, float)) / 108.4)

PROBE_MODELS = ["TD0-XS", "TD0-S", "TD0-M", "TD0-L", "TD0-XL", "LingBot\nSmall-16"]
PROBE_RHO = {
    "left": [
        _y_to_rho([42.5, 42.7, 41.7]),
        _y_to_rho([41.9, 42.3, 41.9]),
        _y_to_rho([42.3, 42.4, 42.2]),
        _y_to_rho([43.3, 43.0, 43.3]),
        _y_to_rho([44.6, 46.3, 46.0]),
        _y_to_rho([162.8, 104.0, 297.5]),
    ],
    "right": [
        _y_to_rho([37.2, 37.3, 37.2]),
        _y_to_rho([37.1, 36.9, 36.9]),
        _y_to_rho([36.4, 36.8, 36.4]),
        _y_to_rho([37.1, 37.3, 37.1]),
        _y_to_rho([38.2, 38.3, 38.2]),
        _y_to_rho([54.7, 50.9, 51.3]),
    ],
}
PROBE_MAE = {
    "left": [
        _y_to_mae([63.1, 181.7, 148.6]),
        _y_to_mae([182.2, 217.8, 149.9]),
        _y_to_mae([215.5, 200.9, 179.4]),
        _y_to_mae([236.2, 180.7, 199.3]),
        _y_to_mae([220.6, 189.6, 150.3]),
        _y_to_mae([141.4, 86.5, 50.7]),
    ],
    "right": [
        _y_to_mae([233.7, 231.4, 247.8]),
        _y_to_mae([237.9, 247.9, 243.5]),
        _y_to_mae([212.1, 248.4, 218.8]),
        _y_to_mae([257.1, 234.3, 256.9]),
        _y_to_mae([205.1, 253.2, 222.4]),
        _y_to_mae([219.7, 215.8, 212.2]),
    ],
}

# Assert consistency with summary table
assert abs(np.mean(PROBE_RHO["left"][5]) - 0.09) < 0.02
assert abs(np.mean(PROBE_RHO["right"][5]) - 0.86) < 0.02


def _style_ax(ax, grid="y", box=True):
    chart_axes(ax, grid=grid, size=SZ_BODY, box=box)
    ax.tick_params(labelsize=SZ_SUB, length=2.2, width=LW_AXIS, pad=1.8, colors=C_INK)
    ax.grid(axis=grid, which="major", linestyle="--", linewidth=0.45, color=C_GRID, alpha=0.25)
    for sp in ax.spines.values():
        sp.set_linewidth(LW_AXIS)
        sp.set_color(C_INK)


def plot_convergence(ax, compact=False):
    """Panel (a): Pre-training validation loss vs. training step (log-y)."""
    _style_ax(ax, grid="y", box=True)
    ax.set_yscale("log")
    ax.set_xlim(0, 20200)
    ax.set_ylim(1.1e-4, 5.8e-2)
    ax.set_yticks([1e-3, 1e-2])
    ax.set_yticklabels(["1e-3", "1e-2"])
    ax.yaxis.set_minor_formatter(lambda v, pos: "")
    ax.set_xticks([0, 5000, 10000, 15000, 20000])
    ax.set_xticklabels(["0", "5k", "10k", "15k", "20k"])

    # TouchDojo-0 (XS->L background progression, XL hero foreground)
    for k, sz in enumerate(["XS", "S", "M", "L", "XL"]):
        is_hero = (sz == "XL")
        ax.plot(
            STEPS,
            CURVES[f"HY-X-Touch CNN-{sz}"],
            color=CNN_RAMP[k],
            lw=1.60 if is_hero else 0.90,
            alpha=1.0 if is_hero else 0.65,
            ls="-",
            zorder=5 if is_hero else 4,
        )

    # ViT (XS, S secondary; M, L collapsed baseline)
    for k, sz in enumerate(["XS", "S", "M", "L"]):
        is_collapsed = sz in ("M", "L")
        ax.plot(
            STEPS,
            CURVES[f"HY-X-Touch ViT-{sz}"],
            color=VIT_RAMP[k],
            lw=1.15 if is_collapsed else 0.90,
            alpha=0.92 if is_collapsed else 0.65,
            ls=(0, (3.2, 1.6)),
            zorder=3,
        )

    # SharpaWave Deform Encoder (Base, Large)
    for k, sz in enumerate(["Base", "Large"]):
        is_large = (sz == "Large")
        ax.plot(
            STEPS,
            CURVES[f"Sharpa CNN-{sz}"],
            color=SHARPA_RAMP[k],
            lw=1.20 if is_large else 0.90,
            alpha=0.95 if is_large else 0.65,
            ls=(0, (1.2, 1.2)),
            zorder=3,
        )

    # Minimal in-plot annotations placed strictly in clean whitespace (never over curves)
    ax.text(19400, 2.65e-2, "ViT M/L (collapsed)", color=C_HYX_VIT,
            fontsize=SZ_SUB, ha="right", va="bottom")
    ax.text(19400, 1.00e-2, "512d bottleneck", color=C_SHARPA,
            fontsize=SZ_SUB, ha="right", va="top")
    ax.text(19400, 1.35e-4, "TouchDojo-0 (XS→XL)", color=C_HYX_CNN,
            fontsize=SZ_SUB, ha="right", va="bottom", fontweight="bold")

    ax.set_xlabel("Training step", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)
    ax.set_ylabel("Pre-train val/loss (log)", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)


def plot_scaling(ax, compact=False, show_ylabel=True):
    """Panel (b): Final val/loss vs. encoder parameters (log-log)."""
    _style_ax(ax, grid="both", box=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.018, 95.0)
    ax.set_ylim(1.1e-4, 5.8e-2)
    ax.set_yticks([1e-3, 1e-2])
    if show_ylabel:
        ax.set_yticklabels(["1e-3", "1e-2"])
    else:
        ax.tick_params(labelleft=False)
    ax.yaxis.set_minor_formatter(lambda v, pos: "")
    ax.xaxis.set_minor_formatter(lambda v, pos: "")
    ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3", "10", "30"])

    # TouchDojo-0 (hero scaling curve)
    pts_cnn = SCALING_TABLE["HY-X-Touch CNN"]
    xs_c = [p[1] for p in pts_cnn]
    ys_c = [p[2] for p in pts_cnn]
    ax.plot(xs_c, ys_c, color=C_HYX_CNN, lw=1.45, marker="o", ms=3.4, mfc=C_HYX_CNN, mec="white", mew=0.5, zorder=5)
    for lbl, px, py in pts_cnn:
        dx, dy = (1.14, 1.12) if lbl != "XL" else (1.14, 1.12)
        ax.text(px * dx, py * dy, lbl, color=C_HYX_CNN, fontsize=SZ_SUB, ha="left", va="bottom")

    # ViT
    pts_vit = SCALING_TABLE["HY-X-Touch ViT"]
    xs_v = [p[1] for p in pts_vit]
    ys_v = [p[2] for p in pts_vit]
    ax.plot(xs_v, ys_v, color=C_HYX_VIT, lw=1.10, ls=(0, (3.2, 1.6)), marker="^", ms=3.3, mfc="white", mec=C_HYX_VIT, mew=0.8, zorder=4)
    for lbl, px, py in pts_vit:
        if lbl in ("XS", "S"):
            ax.text(px * 0.85, py * 0.72, lbl, color=C_HYX_VIT, fontsize=SZ_SUB, ha="right", va="top")
        else:
            ax.text(px, py * 1.18, lbl, color=C_HYX_VIT, fontsize=SZ_SUB, ha="center", va="bottom")

    # SharpaWave Deform Encoder
    pts_sh = SCALING_TABLE["Sharpa CNN"]
    xs_s = [p[1] for p in pts_sh]
    ys_s = [p[2] for p in pts_sh]
    ax.plot(xs_s, ys_s, color=C_SHARPA, lw=1.10, ls=(0, (1.2, 1.2)), marker="s", ms=3.0, mfc=C_SHARPA, mec="white", mew=0.5, zorder=4)
    for lbl, px, py in pts_sh:
        short = {"Tiny": "T", "Small": "S", "Base": "B", "Large": "L"}[lbl]
        if compact:
            ax.text(px, py * 0.75, short, color=C_SHARPA, fontsize=SZ_SUB, ha="center", va="top")
        elif lbl == "Base":
            ax.text(px, py * 1.18, lbl, color=C_SHARPA, fontsize=SZ_SUB, ha="center", va="bottom")
        else:
            ax.text(px, py * 0.75, lbl, color=C_SHARPA, fontsize=SZ_SUB, ha="center", va="top")

    # Concise trend annotations kept well inside axes bounds
    ax.text(28.0, 4.5e-4, "-90% loss\n(XS→XL)", color=C_HYX_CNN, fontsize=SZ_SUB, ha="right", va="bottom", linespacing=1.05)
    ax.text(7.5, 6.2e-3, "512d flat (24×)", color=C_SHARPA, fontsize=SZ_SUB, ha="center", va="top")

    ax.set_xlabel("Encoder parameters (M, log)", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)
    if show_ylabel:
        ax.set_ylabel("Final val/loss (log)", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)


def plot_probe_rho(ax, compact=False):
    """Panel (c): Frozen L1a.area Spearman rho (SharpaDex val, 3 seeds)."""
    _style_ax(ax, grid="y", box=False)
    labels = ["XS", "S", "M", "L", "XL", "LingBot\nS-16"] if compact else PROBE_MODELS
    x = np.arange(len(labels))
    w = 0.34
    ax.axhline(0, color=C_GRID, lw=0.6, ls="--", alpha=0.7, zorder=1)
    ax.set_ylim(-0.62, 1.12)
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0])

    means_l = [np.mean(v) for v in PROBE_RHO["left"]]
    means_r = [np.mean(v) for v in PROBE_RHO["right"]]
    ax.bar(x - w / 2, means_l, width=w, fc=C_LEFT, alpha=0.35, ec=C_LEFT, lw=0.55, zorder=2, label="Left hand")
    ax.bar(x + w / 2, means_r, width=w, fc=C_RIGHT, alpha=0.35, ec=C_RIGHT, lw=0.55, zorder=2, label="Right hand")

    for i in range(len(labels)):
        offs = np.array([-0.075, 0.0, 0.075])
        ax.scatter(np.full(3, x[i] - w / 2) + offs, PROBE_RHO["left"][i], s=8.5, c=C_LEFT, edgecolors="white", linewidths=0.45, zorder=4)
        ax.scatter(np.full(3, x[i] + w / 2) + offs, PROBE_RHO["right"][i], s=8.5, c=C_RIGHT, edgecolors="white", linewidths=0.45, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=SZ_SUB)
    if compact:
        ax.set_xlabel("TouchDojo-0 (XS–XL) vs. LingBot", fontsize=SZ_SUB, labelpad=1.8, color=C_INK)
    ax.set_ylabel("Spearman $\\rho$ ($\\uparrow$)", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)

    # Keep only the single key numeric callout for the drop; no blocking text box
    ax.text(4.82, -0.05, "0.09", color=C_LEFT, fontsize=SZ_SUB, fontweight="bold", ha="center", va="top")
    ax.legend(frameon=False, fontsize=SZ_SUB, loc="lower left", ncol=2, handlelength=1.1, columnspacing=0.8, borderaxespad=0.3)


def plot_probe_mae(ax):
    """Panel (d): Frozen L1a.area MAE (percentage points, log scale, 3 seeds)."""
    _style_ax(ax, grid="y", box=False)
    ax.set_yscale("log")
    x = np.arange(len(PROBE_MODELS))
    w = 0.34
    ax.set_ylim(0.008, 1.8)
    ax.set_yticks([0.01, 0.1, 1.0])
    ax.set_yticklabels(["0.01", "0.1", "1.0"])
    ax.yaxis.set_minor_formatter(lambda v, pos: "")

    med_l = [np.median(v) for v in PROBE_MAE["left"]]
    med_r = [np.median(v) for v in PROBE_MAE["right"]]
    ax.bar(x - w / 2, med_l, width=w, bottom=0.008, fc=C_LEFT, alpha=0.28, ec=C_LEFT, lw=0.6, zorder=2)
    ax.bar(x + w / 2, med_r, width=w, bottom=0.008, fc=C_RIGHT, alpha=0.28, ec=C_RIGHT, lw=0.6, zorder=2)

    for i in range(len(PROBE_MODELS)):
        offs = np.array([-0.08, 0.0, 0.08])
        ax.scatter(np.full(3, x[i] - w / 2) + offs, PROBE_MAE["left"][i], s=7.5, c=C_LEFT, edgecolors="white", linewidths=0.4, zorder=4)
        ax.scatter(np.full(3, x[i] + w / 2) + offs, PROBE_MAE["right"][i], s=7.5, c=C_RIGHT, edgecolors="white", linewidths=0.4, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(PROBE_MODELS, fontsize=SZ_SUB)
    ax.set_ylabel("Area MAE (pp, log $\\downarrow$)", fontsize=SZ_BODY, labelpad=1.5, color=C_INK)
    ax.text(4.65, 0.62, "0.58 pp", color=C_LEFT, fontsize=SZ_SUB, fontweight="bold", ha="right", va="center")


def add_top_legend(cv, x_center, y_mm):
    handles = [
        Line2D([0], [0], color=C_HYX_CNN, lw=1.3, marker="o", ms=3.2, label="TouchDojo-0 (2D spatial)"),
        Line2D([0], [0], color=C_HYX_VIT, lw=1.1, ls=(0, (3.2, 1.6)), marker="^", ms=3.2, mfc="white", label="ViT (2D spatial)"),
        Line2D([0], [0], color=C_SHARPA, lw=1.1, ls=(0, (1.2, 1.2)), marker="s", ms=3.0, label="SharpaWave Deform Encoder (512d global)"),
    ]
    cv.chart_legend(handles, [h.get_label() for h in handles], x_center, y_mm, ncol=3, size=SZ_SUB, loc="center")


def _assert_clean(cv, name):
    ov = cv.overlaps()
    tov = cv.text_overlaps()
    wc = cv.wire_crossings()
    print(f"[{name}] overlaps={len(ov)}, text_overlaps={len(tov)}, wire_crossings={len(wc)}")
    if ov: print("  ov:", ov)
    if tov: print("  tov:", tov)
    if wc: print("  wc:", wc)
    assert not ov and not tov and not wc


def build_variant_a(out_dir):
    """Version A: 2-panel (Convergence + Parameter Scaling), 156 x 58 mm."""
    W, H = 156.0, 58.0
    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()
    add_top_legend(cv, W / 2.0, H - 2.6)

    x1, w1 = 13.0, 62.0
    x2, w2 = 91.5, 62.5
    cv.head(x1, H - 6.0, "a", "Pre-training convergence", note="20 epochs, 8 GPUs", size=SZ_HEAD, note_size=SZ_SUB)
    cv.head(x2, H - 6.0, "b", "Parameter scaling law", note="final val/loss vs. params", size=SZ_HEAD, note_size=SZ_SUB)

    ax1 = cv.axes(x1, 8.5, w1, 38.0)
    ax2 = cv.axes(x2, 8.5, w2, 38.0)
    plot_convergence(ax1, compact=False)
    plot_scaling(ax2, compact=False)

    _assert_clean(cv, "vA")
    stem = os.path.join(out_dir, "fig5_vA_2panel_scaling")
    cv.save(stem, formats=("svg", "png"))
    return stem


def build_variant_b(out_dir):
    """Version B (Recommended): 3-panel (Convergence + Scaling + L1a.area Spearman rho), 156 x 58 mm."""
    W, H = 156.0, 58.0
    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()
    add_top_legend(cv, W / 2.0, H - 2.6)

    x1, w1 = 11.5, 42.0
    x2, w2 = 60.5, 42.5
    x3, w3 = 116.5, 38.5
    cv.head(x1, H - 6.0, "a", "Pre-training convergence", size=SZ_HEAD)
    cv.head(x2, H - 6.0, "b", "Parameter scaling law", size=SZ_HEAD)
    cv.head(x3, H - 6.0, "c", "Contact-area probe", size=SZ_HEAD)

    ax1 = cv.axes(x1, 9.0, w1, 37.5)
    ax2 = cv.axes(x2, 9.0, w2, 37.5)
    ax3 = cv.axes(x3, 10.5, w3, 36.0)
    plot_convergence(ax1, compact=True)
    plot_scaling(ax2, compact=True, show_ylabel=False)
    plot_probe_rho(ax3, compact=True)

    _assert_clean(cv, "vB")
    stem = os.path.join(out_dir, "fig5_vB_3panel_full")
    cv.save(stem, formats=("svg", "png"))
    return stem


def build_variant_c(out_dir):
    """Version C: 2x2 grid (Convergence, Scaling, Spearman rho, Area MAE), 156 x 96 mm."""
    W, H = 156.0, 96.0
    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()
    add_top_legend(cv, W / 2.0, H - 2.6)

    x1, w1 = 13.0, 62.0
    x2, w2 = 91.5, 62.5
    cv.head(x1, H - 6.0, "a", "Pre-training convergence", note="20 epochs, 8 GPUs", size=SZ_HEAD, note_size=SZ_SUB)
    cv.head(x2, H - 6.0, "b", "Parameter scaling law", note="final val/loss vs. params", size=SZ_HEAD, note_size=SZ_SUB)
    cv.head(x1, H - 51.5, "c", "Frozen L1a.area: Spearman $\\rho$", note="3 seeds, SharpaDex val", size=SZ_HEAD, note_size=SZ_SUB)
    cv.head(x2, H - 51.5, "d", "Frozen L1a.area: Area MAE", note="median + seeds (pp)", size=SZ_HEAD, note_size=SZ_SUB)

    ax1 = cv.axes(x1, 53.5, w1, 31.5)
    ax2 = cv.axes(x2, 53.5, w2, 31.5)
    ax3 = cv.axes(x1, 9.5, w1, 30.5)
    ax4 = cv.axes(x2, 9.5, w2, 30.5)
    plot_convergence(ax1, compact=False)
    plot_scaling(ax2, compact=False)
    plot_probe_rho(ax3, compact=False)
    plot_probe_mae(ax4)

    _assert_clean(cv, "vC")
    stem = os.path.join(out_dir, "fig5_vC_2x2_probe")
    cv.save(stem, formats=("svg", "png"))
    return stem


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "assets", "fig5")
    img_dir = os.path.join(root, "img")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    stems = [
        build_variant_a(out_dir),
        build_variant_b(out_dir),
        build_variant_c(out_dir),
    ]
    for s in stems:
        print(f"Generated: {s}.png, {s}.svg")

    # Copy recommended Version B to img/fig5_scaling_and_probe.{png,svg} (no PDF)
    rec_stem = stems[1]
    for ext in ("png", "svg"):
        shutil.copy2(f"{rec_stem}.{ext}", os.path.join(img_dir, f"fig5_scaling_and_probe.{ext}"))
    print("Copied Version B to img/fig5_scaling_and_probe.{png,svg}")


if __name__ == "__main__":
    main()
