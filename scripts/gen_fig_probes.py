"""Generate Figure: Multi-Probe Readability Comparison across Representative Encoders.

Exports a compact 2-panel grouped bar figure (156 x 54 mm) to
assets/fig_probes/fig_probe_comparison.{png,svg} and copies it to
img/fig_probe_comparison.{png,svg} (no PDF per repo rules).

User Design Notes:
  - Offloads the 6-probe comparison (Lin., Attn., Gated, MLP, Ridge*, kNN*)
    from the slimmed main Table 2 into a clean grouped bar chart.
  - Uses the exact same unified palette (C_TD0, C_TEMP, C_JEPA, C_SLATE) and
    DejaVu Serif 3-tier typography (SZ_HEAD, SZ_BODY, SZ_SUB) as gen_fig5.py.
  - All values are exact measured SharpaDex validation numbers from Appendix
    Table tab:l1_full_scaling (converted to percentages for readability).

Usage:
    /usr/bin/python3 scripts/gen_fig_probes.py
"""
import os
import shutil
import sys

import numpy as np
from matplotlib.patches import Patch

for _cand in (
    os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts"),
    os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts"),
    "/Users/three/.claude/plugins/marketplaces/cs-paper-figure-skill/skills/cs-paper-figure/scripts",
):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break
from paperkit import Canvas, chart_axes  # noqa: E402
from palettes import SZ_BODY, SZ_HEAD, SZ_SUB, setup_unified_font  # noqa: E402

# ---------------------------------------------------------------------------
# Palette & Typography (matches gen_fig5.py & AGENTS.md)
# ---------------------------------------------------------------------------
C_INK = "#1F2937"
C_SPINE = "#4B5563"
C_FACE = "#FAFBFC"
C_GRID = "#CBD5E1"

C_TD0 = "#1F4E79"       # Deep Blue:    TouchDojo-0-XL (Static 2D)
C_TEMP = "#1B9E77"      # Teal:         TouchDojo-0-Temp-L (Temporal 2D)
C_JEPA = "#7976A3"      # Slate-Violet: LingBot-Touch Small16
C_SLATE = "#94A3B8"     # Neutral Slate: JEPA reference (TD-JEPA-B / DECO)

LW_AXIS = 0.65

# ---------------------------------------------------------------------------
# Exact measured values from Appendix Table tab:l1_full_scaling (SharpaDex val)
# ---------------------------------------------------------------------------
PROBES_L1B = ["Lin.", "Attn.", "Gated", "MLP", "Ridge*", "kNN*"]
DATA_L1B = [
    ("TD0-XL (Static)", C_TD0,   [65.79, 66.61, 69.48, 72.24, 76.49, 78.70]),
    ("TD0-Temp-L",      C_TEMP,  [62.39, 63.29, 68.28, 70.34, 74.04, 76.87]),
    ("LingBot-S16",     C_JEPA,  [67.44, 65.91, 68.11, 68.48, 71.53, 73.18]),
    ("TD-JEPA-B",       C_SLATE, [37.03, 38.45, 37.88, 38.90, 60.19, 54.93]),
]

PROBES_L1C = ["Lin.", "Attn.", "Gated", "MLP", "kNN*"]
DATA_L1C = [
    ("TD0-Temp-L",      C_TEMP,  [49.46, 80.90, 72.59, 85.46, 69.65]),
    ("TD0-XL (Static)", C_TD0,   [39.21, 37.56, 35.95, 35.96, 41.55]),
    ("LingBot-S16",     C_JEPA,  [44.13, 43.83, 44.78, 46.79, 54.19]),
    ("DECO (JEPA)",     C_SLATE, [32.39, 32.71, 32.72, 32.74, 59.23]),
]


def style_bar_axes(ax, x_labels, y_label, y_lim, y_ticks):
    chart_axes(ax, grid="y", size=SZ_BODY, box=False)
    ax.set_facecolor(C_FACE)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_SPINE)
        ax.spines[sp].set_linewidth(LW_AXIS)

    x = np.arange(len(x_labels))
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=SZ_BODY, color=C_INK)
    ax.set_ylim(*y_lim)
    ax.set_yticks(y_ticks)
    ax.tick_params(axis="y", labelsize=SZ_SUB, colors=C_INK, length=2.5, width=0.55)
    ax.tick_params(axis="x", length=0, pad=3.5)
    ax.set_ylabel(y_label, fontsize=SZ_BODY, color=C_INK, labelpad=3)
    return x


def draw_grouped_bars(ax, x, series, bar_w=0.185, highlight_idx=None):
    n = len(series)
    offsets = (np.arange(n) - (n - 1) / 2.0) * bar_w
    for idx, (label, color, vals) in enumerate(series):
        ax.bar(
            x + offsets[idx],
            vals,
            width=bar_w * 0.92,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
            label=label,
        )
        # Annotate peak bar in the hero series to anchor the reader's eye
        if highlight_idx is not None and idx == 0:
            peak_i = int(np.argmax(vals))
            ax.text(
                x[peak_i] + offsets[idx],
                vals[peak_i] + 1.4,
                f"{vals[peak_i]:.1f}",
                ha="center",
                va="bottom",
                fontsize=SZ_SUB,
                fontweight="bold",
                color=color,
            )


def main():
    W, H = 156.0, 56.0
    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()

    out_dir = "assets/fig_probes"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("img", exist_ok=True)

    x1, w1 = 13.0, 62.0
    x2, w2 = 89.0, 62.0
    y_ax, h_ax = 12.5, 34.0

    cv.head(x1, H - 4.2, "a", "Static force readability (6 probes)", size=SZ_HEAD)
    cv.head(x2, H - 4.2, "b", "16-frame phase readability (5 probes)", size=SZ_HEAD)

    # Panel (a): L1b Per-Finger Force R^2 across 6 probes
    ax_a = cv.axes(x1, y_ax, w1, h_ax)
    x_a = style_bar_axes(ax_a, PROBES_L1B, r"Per-Finger Force $R^2$ (%)", (20, 88), [20, 40, 60, 80])
    draw_grouped_bars(ax_a, x_a, DATA_L1B, bar_w=0.19, highlight_idx=0)

    # Panel (b): L1c Contact Phase F1 across 5 probes
    ax_b = cv.axes(x2, y_ax, w2, h_ax)
    x_b = style_bar_axes(ax_b, PROBES_L1C, "Contact Phase F1 (%)", (20, 96), [20, 40, 60, 80])
    draw_grouped_bars(ax_b, x_b, DATA_L1C, bar_w=0.19, highlight_idx=0)

    # Shared compact bottom legend across both panels
    legend_handles = [
        Patch(facecolor=C_TD0, edgecolor="none", label="TD0-XL (Static)"),
        Patch(facecolor=C_TEMP, edgecolor="none", label="TD0-Temp-L (Temp.)"),
        Patch(facecolor=C_JEPA, edgecolor="none", label="LingBot-S16"),
        Patch(facecolor=C_SLATE, edgecolor="none", label="JEPA Ref. (TD-JEPA-B / DECO)"),
    ]
    cv.fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.005),
        ncol=4,
        frameon=False,
        fontsize=SZ_SUB,
        handlelength=1.2,
        handletextpad=0.45,
        columnspacing=1.2,
    )

    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    stem = os.path.join(out_dir, "fig_probe_comparison")
    cv.save(stem, formats=("svg", "png"))

    shutil.copy2(f"{stem}.png", "img/fig_probe_comparison.png")
    shutil.copy2(f"{stem}.svg", "img/fig_probe_comparison.svg")
    print(f"Saved {stem}.{{png,svg}} and copied to img/.")


if __name__ == "__main__":
    main()
