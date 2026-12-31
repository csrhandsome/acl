"""Generate Figure 5: Pre-training Parameter Scaling & Encoder Paradigm Landscape.

Exports the 2-panel figure (156 x 64 mm) to assets/fig5/fig5_scaling_paradigm.{png,svg}
and copies it to img/fig5_scaling_and_probe.{png,svg} (no PDF per repo rules).

User Design Notes:
  - Panel (a) focuses strictly on the pre-training parameter scaling law
    (Final val loss vs. Encoder parameters, log-log) with an explicit y-axis
    label ("Final val loss (log)").
  - Panel (b) is modeled after assets/image.png:
      1) Organic rounded convex-hull envelopes (Chaikin-smoothed in normalized
         axes space) with fine dashed same-hue borders around each of the 3
         paradigm clusters: Temporal 2D CNN (Temp-S/M/L), Static 2D CNN
         (XS/M/XL), and JEPA-based (LingBot Tiny/S-16/S-32, Tactile-JEPA,
         TD-JEPA-B).
      2) Generous right-hand xlim margin (0.355) so TD0-Temp-L never crowds
         the right spine; short, subtle light-grey leader lines (#94A3B8).
      3) High-contrast dark charcoal labels (#1F2937) across all points (bold
         only on hero models TD0-Temp-L and TD0-XL), keeping unified DejaVu
         Serif typography per AGENTS.md.
      4) Every single scatter point is labeled (zero unnamed points) with a
         uniform clean naming format (no mixed parameter suffixes).
      5) Lighter dark-grey spines (lw=0.65, #4B5563) and subtle #FAFBFC plot
         ground for a crisp, airy academic finish.

  - Single-column export (2026-12-14): Per user request, Panel (a) is also
    exported as a standalone ACL single-column figure (76 x 54 mm) at
    img/fig_scaling_law.{png,svg} for placement in Sec. 5.2, while Panel (b)
    is commented out in the paper pending potential redesign/combination with
    Figure 5.

Usage:
    /usr/bin/python3 scripts/gen_fig5.py
"""
import os
from matplotlib.collections import PolyCollection
import sys

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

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
# Palette & Typography (ACL 156 mm full-width, 3 chromatic hues + neutral)
# ---------------------------------------------------------------------------
C_INK = "#1F2937"       # High-contrast charcoal for all labels & titles
C_SPINE = "#4B5563"     # Lighter dark-grey axis spines
C_FACE = "#FAFBFC"      # Subtle airy off-white axes ground
C_GRID = "#94A3B8"
C_LEADER = "#94A3B8"    # Subtle light-grey leader lines

C_TD0 = "#1F4E79"       # Deep Blue:    TouchDojo-0 (Static 2D CNN)
C_TEMP = "#1B9E77"      # Teal:         TouchDojo-0-Temp (Temporal 2D CNN)
C_VIT = "#D95F02"       # Brick Orange: ViT (panel a)
C_JEPA = "#7976A3"      # Slate-Violet: JEPA-based encoders (panel b)
C_SLATE = "#64748B"     # Neutral Slate: SharpaWave 512d global bottleneck (panel a)

LW_AXIS = 0.65
LW_MAIN = 1.35
LW_SEC = 1.05

# ---------------------------------------------------------------------------
# Exact measured data from pre-training logs & Table 1 (SharpaDex val)
# ---------------------------------------------------------------------------
SCALING_PRETRAIN = {
    "TouchDojo-0": [
        ("XS", 0.0308, 0.00238),
        ("S", 0.0859, 0.00111),
        ("M", 0.2699, 0.00057),
        ("L", 0.9327, 0.00037),
        ("XL", 3.438, 0.00025),
    ],
    "ViT": [
        ("XS", 0.0443, 0.00115),
        ("S", 0.2375, 0.00054),
        ("M", 1.2645, 0.02236),
        ("L", 6.4676, 0.02236),
    ],
    "SharpaWave": [
        ("T", 1.3119, 0.01299),
        ("S", 5.0438, 0.01298),
        ("B", 9.8957, 0.01300),
        ("L", 31.871, 0.01297),
    ],
}

# Panel (b) exact (Force NRMSE kNN, Contact Phase F1 MLP) coordinates from Table 1
PARADIGM_POINTS = {
    "temp": [
        ("TD0-Temp-L", 0.4719, 0.8546),
        ("TD0-Temp-M", 0.4753, 0.7921),
        ("TD0-Temp-S", 0.4726, 0.5172),
    ],
    "static": [
        ("TD0-XL", 0.4526, 0.3596),
        ("TD0-M", 0.4719, 0.3595),
        ("TD0-XS", 0.5010, 0.3595),
    ],
    "jepa": [
        ("LingBot S-16", 0.5064, 0.4679),
        ("LingBot S-32", 0.4991, 0.4205),
        ("LingBot Tiny", 0.5189, 0.4447),
        ("Tactile-JEPA\n(DECO)", 0.6222, 0.3274),
        ("TD-JEPA-B", 0.6667, 0.3304),
    ],
}


def _convex_hull_2d(pts):
    """Andrew's monotone chain 2D convex hull (returns CCW vertices)."""
    pts = sorted(set((float(x), float(y)) for x, y in pts))
    if len(pts) <= 2:
        return np.array(pts, dtype=float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def _chaikin_closed(pts, iters=4):
    """Smooth closed polygon via Chaikin corner-cutting."""
    p = np.asarray(pts, dtype=float)
    for _ in range(iters):
        nxt = []
        n = len(p)
        for i in range(n):
            p0, p1 = p[i], p[(i + 1) % n]
            nxt.append(0.75 * p0 + 0.25 * p1)
            nxt.append(0.25 * p0 + 0.75 * p1)
        p = np.asarray(nxt, dtype=float)
    return p


def _draw_organic_hull(ax, data_pts, color, pad_norm=0.052, fill_alpha=0.12, edge_alpha=0.58):
    """Draw a smooth, rounded padded envelope around data_pts in normalized axes space."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    # Map data -> [0, 1]^2 (respects inverted x-axis automatically)
    norm_pts = np.array([((px - x0) / (x1 - x0), (py - y0) / (y1 - y0)) for px, py in data_pts])
    # Expand each point with a 16-gon disc of radius pad_norm (Minkowski sum -> smooth capsule/blob)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    # Compensate slightly for axes aspect ratio (~65.5 mm wide x 44.5 mm tall => ratio ~1.47)
    rx = pad_norm / 1.35
    ry = pad_norm
    ring = np.column_stack([rx * np.cos(angles), ry * np.sin(angles)])
    cloud = np.vstack([p + ring for p in norm_pts])
    hull = _convex_hull_2d(cloud)
    smooth = _chaikin_closed(hull, iters=3)
    # Map back to data coordinates
    poly_data = np.column_stack([x0 + smooth[:, 0] * (x1 - x0), y0 + smooth[:, 1] * (y1 - y0)])

    patch_fill = Polygon(poly_data, closed=True, facecolor=color, edgecolor="none", alpha=fill_alpha, zorder=1)
    patch_edge = Polygon(poly_data, closed=True, facecolor="none", edgecolor=color,
                         linestyle=(0, (2.6, 1.8)), linewidth=0.65, alpha=edge_alpha, zorder=2)
    ax.add_patch(patch_fill)
    ax.add_patch(patch_edge)


def _style_ax(ax, grid="both", box=True):
    chart_axes(ax, grid=grid, size=SZ_BODY, box=box)
    ax.set_facecolor(C_FACE)
    ax.tick_params(labelsize=SZ_SUB, length=2.2, width=LW_AXIS, pad=1.8, colors=C_SPINE)
    ax.grid(axis=grid, which="major", linestyle="--", linewidth=0.45, color=C_GRID, alpha=0.25)
    for sp in ax.spines.values():
        sp.set_linewidth(LW_AXIS)
        sp.set_color(C_SPINE)


def plot_panel_a(ax):
    """(a) Pre-training parameter scaling law (final val loss vs. encoder params)."""
    _style_ax(ax, grid="y", box=False)
    ax.set_facecolor("white")
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0)
    ax.grid(False, which="both")
    ax.grid(axis="y", color="#DCE6F1", lw=0.45, ls="-", alpha=1)
    # Match the reference with a downward fade following each log-log segment.
    # These are decorative shadows, so keep the same depth for every series.
    for pts, color in zip(SCALING_PRETRAIN.values(), (C_TD0, C_VIT, C_SLATE)):
        _, x, y = zip(*pts)
        x, y = np.array(x), np.array(y)
        bands = []
        for t in np.linspace(0, 1, 100, endpoint=False):
            bands.append(np.column_stack((np.r_[x, x[::-1]],
                np.r_[y * 10**(-t), y[::-1] * 10**(-t-0.01)])))
        ax.add_collection(PolyCollection(bands, facecolors=color, edgecolors="none",
            antialiased=False, alpha=0.16 * np.linspace(1, 0, 100)**2, zorder=1))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.018, 70.0)
    ax.set_ylim(1.2e-4, 5.5e-2)
    ax.set_yticks([1e-3, 1e-2])
    ax.set_yticklabels(["1e-3", "1e-2"])
    ax.yaxis.set_minor_formatter(lambda v, pos: "")
    ax.xaxis.set_minor_formatter(lambda v, pos: "")
    # Show compact parameter counts directly, keeping actual model positions.
    ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
    ax.set_xticklabels(["30K", "100K", "300K", "1M", "3M", "10M", "30M"])

    # TouchDojo-0
    pts = SCALING_PRETRAIN["TouchDojo-0"]
    ax.plot(
        [p[1] for p in pts], [p[2] for p in pts],
        color=C_TD0, lw=LW_MAIN, marker="o", ms=3.0, mfc="white", mec=C_TD0, mew=0.85, zorder=5,
    )
    _, x_best, y_best = pts[-1]
    ax.scatter(x_best, y_best, s=49, color="#D7E8FA", zorder=6)
    ax.scatter(x_best, y_best, s=25, color=C_TD0, edgecolors="white", lw=0.6, zorder=7)
    for lbl, px, py in pts:
        ax.text(px * 1.19, py * 1.12, lbl, color=C_TD0, fontsize=SZ_SUB, ha="left", va="bottom")

    # ViT
    pts_v = SCALING_PRETRAIN["ViT"]
    ax.plot(
        [p[1] for p in pts_v], [p[2] for p in pts_v],
        color=C_VIT, lw=LW_SEC, ls=(0, (3.2, 1.6)), marker="^", ms=2.9, mfc="white", mec=C_VIT, mew=0.8, zorder=4,
    )
    for lbl, px, py in pts_v:
        if lbl in ("XS", "S"):
            ax.text(px * 0.82, py * 0.72, lbl, color=C_VIT, fontsize=SZ_SUB, ha="right", va="top")
        else:
            ax.text(px, py * 1.18, lbl, color=C_VIT, fontsize=SZ_SUB, ha="center", va="bottom")

    # SharpaWave Deform Encoder
    pts_s = SCALING_PRETRAIN["SharpaWave"]
    ax.plot(
        [p[1] for p in pts_s], [p[2] for p in pts_s],
        color=C_SLATE, lw=LW_SEC, ls=(0, (1.2, 1.2)), marker="s", ms=3.0, mfc=C_SLATE, mec="white", mew=0.45, zorder=4,
    )
    for lbl, px, py in pts_s:
        ax.text(px, py * 0.70, lbl, color=C_SLATE, fontsize=SZ_SUB, ha="center", va="top")

    ax.text(46.0, 2.2e-4, "-90% loss\n(XS→XL)", color=C_TD0, fontsize=SZ_SUB, ha="right", va="bottom", linespacing=1.05)
    ax.text(10.5, 4.7e-3, "512d flat (24×)", color=C_SLATE, fontsize=SZ_SUB, ha="center", va="top")

    handles = [
        Line2D([0], [0], color=C_TD0, lw=1.25, marker="o", ms=3.0, mfc="white", label="TouchDojo-0"),
        Line2D([0], [0], color=C_VIT, lw=1.0, ls=(0, (3.2, 1.6)), marker="^", ms=3.0, mfc="white", label="ViT"),
        Line2D([0], [0], color=C_SLATE, lw=1.0, ls=(0, (1.2, 1.2)), marker="s", ms=2.8, label="SharpaWave"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=SZ_SUB, loc="upper left",
              ncol=1, handlelength=1.4, labelspacing=0.25, borderaxespad=0.3)

    ax.set_xlabel("Encoder parameters (log)", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)
    ax.set_ylabel("Final val loss (log)", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)


def plot_panel_b(ax):
    """(b) Encoder Paradigm Landscape (modeled after assets/image.png):
    Force NRMSE (kNN, right is better) vs. Contact Phase F1 (MLP, higher is better).
    """
    _style_ax(ax, grid="both", box=True)
    # Inverted x-axis with generous right-hand margin so TD0-Temp-L never touches spine
    ax.set_xlim(0.715, 0.355)
    ax.set_ylim(0.18, 0.94)
    # Show compact parameter counts directly, keeping actual model positions.
    ax.set_xticks([0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40])
    ax.set_xticklabels(["0.70", "0.65", "0.60", "0.55", "0.50", "0.45", "0.40"])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"])

    # Organic rounded envelopes with fine dashed same-hue borders
    _draw_organic_hull(ax, [(x, y) for _, x, y in PARADIGM_POINTS["temp"]], C_TEMP, pad_norm=0.055)
    _draw_organic_hull(ax, [(x, y) for _, x, y in PARADIGM_POINTS["static"]], C_TD0, pad_norm=0.048)
    _draw_organic_hull(ax, [(x, y) for _, x, y in PARADIGM_POINTS["jepa"]], C_JEPA, pad_norm=0.052)

    # Plot markers per paradigm
    for _, px, py in PARADIGM_POINTS["temp"]:
        ax.scatter(px, py, s=24, c=C_TEMP, marker="s", edgecolors="white", linewidths=0.6, zorder=5)
    for _, px, py in PARADIGM_POINTS["static"]:
        ax.scatter(px, py, s=25, c=C_TD0, marker="o", edgecolors="white", linewidths=0.6, zorder=5)
    for _, px, py in PARADIGM_POINTS["jepa"]:
        ax.scatter(px, py, s=25, c=C_JEPA, marker="D", edgecolors="white", linewidths=0.6, zorder=5)

    # High-contrast charcoal labels (#1F2937); strict SZ_SUB size per AGENTS.md
    def _lbl(text, xy, xytext, ha="center", va="center", weight="normal"):
        # Draw short subtle leader line + crisp text (avoids annotate arrow-bbox inflation)
        ax.plot([xy[0], xytext[0]], [xy[1], xytext[1]],
                color=C_LEADER, lw=0.55, zorder=4)
        ax.text(xytext[0], xytext[1], text, fontsize=SZ_SUB, color=C_INK,
                fontweight=weight, ha=ha, va=va, linespacing=1.02, zorder=6)

    # Temporal 2D CNN (all 3 labeled; hero TD0-Temp-L bold)
    _lbl("TD0-Temp-L", (0.4719, 0.8546), (0.448, 0.865), ha="left", va="center", weight="bold")
    _lbl("TD0-Temp-M", (0.4753, 0.7921), (0.448, 0.775), ha="left", va="center")
    _lbl("TD0-Temp-S", (0.4726, 0.5172), (0.448, 0.525), ha="left", va="center")

    # Static 2D CNN (all 3 labeled: XL, M, XS; hero TD0-XL bold)
    _lbl("TD0-XL", (0.4526, 0.3596), (0.422, 0.365), ha="left", va="center", weight="bold")
    _lbl("TD0-M", (0.4719, 0.3595), (0.468, 0.255), ha="center", va="top")
    _lbl("TD0-XS", (0.5010, 0.3595), (0.532, 0.255), ha="center", va="top")

    # JEPA-based (all 5 labeled cleanly, short leaders, alternating up/down)
    _lbl("LingBot S-16", (0.5064, 0.4679), (0.506, 0.575), ha="center", va="bottom")
    _lbl("LingBot Tiny", (0.5189, 0.4447), (0.562, 0.495), ha="right", va="center")
    _lbl("LingBot S-32", (0.4991, 0.4205), (0.555, 0.405), ha="right", va="center")
    _lbl("Tactile-JEPA\n(DECO)", (0.6222, 0.3274), (0.620, 0.255), ha="center", va="top")
    _lbl("TD-JEPA-B", (0.6667, 0.3304), (0.668, 0.435), ha="center", va="bottom")

    # Paradigm legend box (upper-left clean area, strict SZ_SUB)
    handles = [
        Line2D([0], [0], color="none", marker="s", ms=3.5, mfc=C_TEMP, mec="white", mew=0.4, label="Temporal 2D CNN"),
        Line2D([0], [0], color="none", marker="o", ms=3.5, mfc=C_TD0, mec="white", mew=0.4, label="Static 2D CNN"),
        Line2D([0], [0], color="none", marker="D", ms=2.9, mfc=C_JEPA, mec="white", mew=0.4, label="JEPA-based"),
    ]
    ax.legend(handles=handles, frameon=True, facecolor="white", edgecolor="#CBD5E1",
              framealpha=0.95, fontsize=SZ_SUB, loc="upper left",
              ncol=1, handlelength=0.9, labelspacing=0.22, borderpad=0.35)

    ax.set_xlabel("Per-finger Force NRMSE (kNN $\\downarrow$, right is better)", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)
    ax.set_ylabel("Contact Phase F1 (MLP $\\uparrow$)", fontsize=SZ_BODY, labelpad=1.8, color=C_INK)


def _assert_clean(cv, name):
    ov = cv.overlaps()
    tov = cv.text_overlaps()
    wc = cv.wire_crossings()
    print(f"[{name}] overlaps={len(ov)}, text_overlaps={len(tov)}, wire_crossings={len(wc)}")
    if ov:
        print("  ov:", ov)
    if tov:
        print("  tov:", tov)
    if wc:
        print("  wc:", wc)
    assert not ov and not tov and not wc


def build_fig5(out_dir):
    """2-panel Figure 5 (156 x 64 mm): Scaling Law + Paradigm Landscape."""
    W, H = 156.0, 64.0
    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()

    x1, w1 = 13.0, 59.0
    x2, w2 = 86.5, 67.0
    y_ax, h_ax = 10.0, 44.5

    cv.head(x1, H - 4.2, "a", "Pre-training parameter scaling law", size=SZ_HEAD)
    cv.head(x2, H - 4.2, "b", "Encoder paradigm landscape", size=SZ_HEAD)

    ax1 = cv.axes(x1, y_ax, w1, h_ax)
    ax2 = cv.axes(x2, y_ax, w2, h_ax)

    plot_panel_a(ax1)
    plot_panel_b(ax2)

    _assert_clean(cv, "fig5_scaling_paradigm")
    stem = os.path.join(out_dir, "fig5_scaling_paradigm")
    cv.save(stem, formats=("svg", "png"))
    return stem


def build_scaling_single_col(out_dir):
    """Standalone single-column Figure 6 (77 x 44 mm): Pre-training parameter scaling law.

    User feedback (Dec 2026):
      1) Fill the full ACL single-column width horizontally while keeping printed height
         (~44 mm) compact so Fig. 7 remains pinned at the top of Page 8.
      2) Center the figure symmetrically inside the column: the previous ax=(12.2, 8.8,
         63.2, 33.4) left 3.39 mm whitespace on the left vs. 1.40 mm on the right, making
         Fig. 6 look shifted rightward relative to its caption and text column. Tightening
         y-axis label/tick padding slightly and shifting/widening the axes balances both
         left/right outer margins (~0.6-0.7 mm, matching Fig. 4's 0.59/0.55 mm).
    """
    W, H = 77.0, 44.0
    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()

    # The shared helper currently defaults to Comic Sans. Use the paper serif here.
    import matplotlib as mpl
    from matplotlib import font_manager
    from pathlib import Path
    for font in (Path(__file__).resolve().parents[1] / "assets/shared/fonts").glob("DejaVuSerif*.ttf"):
        font_manager.fontManager.addfont(font)
    mpl.rcParams["font.family"] = ["DejaVu Serif"]

    # Balanced margins inside the 77 mm ACL column so full content (ylabel..right spine)
    # aligns symmetrically with the column edges and caption (~0.6 mm L/R, ~1.4 mm T/B).
    ax = cv.axes(8.90, 7.30, 67.30, 35.20)
    plot_panel_a(ax)
    ax.tick_params(axis="y", pad=1.3)
    ax.set_ylabel("Final val loss (log)", fontsize=SZ_BODY, labelpad=1.0, color=C_INK)
    ax.tick_params(axis="x", pad=1.4)
    ax.set_xlabel("Encoder parameters (log)", fontsize=SZ_BODY, labelpad=1.2, color=C_INK)

    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    stem = os.path.join(out_dir, "fig_scaling_law")
    cv.save(stem, formats=("svg", "png"))
    return stem


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img_dir = os.path.join(root, "img")
    os.makedirs(img_dir, exist_ok=True)
    print("Generated", build_scaling_single_col(img_dir))


if __name__ == "__main__":
    main()
