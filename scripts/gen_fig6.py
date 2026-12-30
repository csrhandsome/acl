"""Generate Figure 6: Scale-Dependent Reconstruction Detail & Probe Stability Diagnostics.

Reads real exported arrays from paper_vis_exports/group2_scale_detail/ and real
per-seed statistics from paper_vis_exports/group3_l1a_scatter/summary.json:
  - Panel (a): HY-X-Touch CNN XS -> XL zoomed 32x32 peak-contact crop (y=70..102, x=0..32)
               and corresponding pixelwise |Pred - GT| residual maps.
  - Panel (b): L1a.area 1-epoch linear probe stability across seeds 0/1/2 (SharpaDex val,
               N=101,832): (b1) per-seed Spearman rho; (b2) pred_mean +/- pred_std vs. GT.

User Design Notes:
  - Unified naming: "TouchDojo-0" (formerly HY-X-Touch CNN) and "LingBot-Touch Small-16".
  - No PDF generation per repo rules (PNG + SVG only).
  - Visual system aligned with Fig 1, 2, 4, 5 (ACL 156 mm full width).

Usage:
    /usr/bin/python3 scripts/gen_fig6.py
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

for _cand in (
    os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts"),
    os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts"),
    "/Users/three/.claude/plugins/marketplaces/cs-paper-figure-skill/skills/cs-paper-figure/scripts",
):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break
from paperkit import Canvas, chart_axes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT_DIR = os.path.join(ROOT, "assets", "fig6")

W, H = 156.0, 92.0
C_INK = "#0F172A"
C_MUTED = "#64748B"
C_BORDER = "#CBD5E1"
C_HYX_M = "#1D4ED8"
C_HYX_XL = "#0F766E"
C_LING = "#D97706"

SZ_HEAD = 7.6
SZ_BODY = 6.4
SZ_TICK = 5.6

SCALES = [
    ("xs", "XS", "MAE 1.33e-3"),
    ("s", "S", "MAE 7.7e-4"),
    ("m", "M", "MAE 3.4e-4"),
    ("l", "L", "MAE 1.85e-4"),
    ("xl", "XL", "MAE 1.54e-4"),
]


def draw():
    with open(os.path.join(EXPORT_DIR, "group3_l1a_scatter", "summary.json")) as f:
        summary = json.load(f)

    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    # Match the main figures in Comic Sans MS.
    from palettes import setup_unified_font
    setup_unified_font()

    # -----------------------------------------------------------------------
    # Panel (a): Ground Truth (spanning full height) + 5-scale Pred/Error grid
    # -----------------------------------------------------------------------
    x_gt = 3.0
    tile_gt = 29.0
    x_left = 50.0
    tile = 17.8
    gap_x = 1.8
    gap_y = 2.2
    y_pred = H - 10.5 - tile
    y_err = y_pred - gap_y - tile
    grid_h = 2 * tile + gap_y
    y_gt = y_err + (grid_h - tile_gt) / 2.0

    cv.head(x_gt, H - 2.0, "a", "TouchDojo-0 scaling detail", note="SharpaDex ep2868 f136, 20x20 peak-contact crop", size=SZ_HEAD, note_size=SZ_TICK)

    cmap_pred = plt.get_cmap("inferno")
    cmap_err = plt.get_cmap("magma")

    y0_c, y1_c, x0_c, x1_c = 76, 96, 2, 22
    g2_dir = os.path.join(EXPORT_DIR, "group2_scale_detail")

    # Left Hero: Ground Truth spanning both rows vertically
    gt_npy = os.path.join(g2_dir, "gt.npy")
    if os.path.exists(gt_npy):
        gt_arr = np.load(gt_npy)[y0_c:y1_c, x0_c:x1_c]
        cv.ax.imshow(np.clip(gt_arr, 0, 1), extent=(x_gt, x_gt + tile_gt, y_gt, y_gt + tile_gt),
                     cmap=cmap_pred, vmin=0, vmax=1, interpolation="nearest", zorder=3)
    else:
        from PIL import Image
        gt_img = np.asarray(Image.open(os.path.join(EXPORT_DIR, "tiles", "gt.png")))
        cv.ax.imshow(gt_img, extent=(x_gt, x_gt + tile_gt, y_gt, y_gt + tile_gt),
                     interpolation="nearest", zorder=3)
    cv.ax.add_patch(Rectangle((x_gt, y_gt), tile_gt, tile_gt, fc="none", ec="#334155", lw=0.75, zorder=5))
    cv.text(x_gt + tile_gt / 2.0, y_gt + tile_gt + 1.5, "Ground Truth", size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="bottom")
    cv.text(x_gt + tile_gt / 2.0, y_gt - 1.3, "peak = 1.00", size=SZ_TICK, color=C_MUTED, ha="center", va="top")

    # Row labels between GT and the 5-column grid
    cv.text(x_left - 1.8, y_pred + tile / 2.0, "Prediction\n[0, 1]", size=SZ_TICK, weight="bold", color=C_INK, ha="right", va="center", linespacing=1.1)
    cv.text(x_left - 1.8, y_err + tile / 2.0, "|Pred - GT|\n[0, 0.2]\n(darker=better)", size=SZ_TICK - 0.3, weight="bold", color=C_INK, ha="right", va="center", linespacing=1.1)

    for idx, (key, title, mae_str) in enumerate(SCALES):
        x0 = x_left + idx * (tile + gap_x)
        cv.text(x0 + tile / 2.0, y_pred + tile + 1.5, title, size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="bottom")

        pred_npy = os.path.join(g2_dir, f"pred_{key}.npy")
        if os.path.exists(pred_npy):
            pred = np.load(pred_npy)[y0_c:y1_c, x0_c:x1_c]
            err = np.load(os.path.join(g2_dir, f"err_{key}.npy"))[y0_c:y1_c, x0_c:x1_c]
            cv.ax.imshow(np.clip(pred, 0, 1), extent=(x0, x0 + tile, y_pred, y_pred + tile), cmap=cmap_pred, vmin=0, vmax=1, interpolation="nearest", zorder=3)
            cv.ax.imshow(np.clip(err / 0.20, 0, 1), extent=(x0, x0 + tile, y_err, y_err + tile), cmap=cmap_err, vmin=0, vmax=1, interpolation="nearest", zorder=3)
        else:
            from PIL import Image
            pred_img = np.asarray(Image.open(os.path.join(EXPORT_DIR, "tiles", f"pred_{key}.png")))
            err_img = np.asarray(Image.open(os.path.join(EXPORT_DIR, "tiles", f"err_{key}.png")))
            cv.ax.imshow(pred_img, extent=(x0, x0 + tile, y_pred, y_pred + tile), interpolation="nearest", zorder=3)
            cv.ax.imshow(err_img, extent=(x0, x0 + tile, y_err, y_err + tile), interpolation="nearest", zorder=3)

        ec = C_HYX_M if key == "xl" else C_BORDER
        lw = 0.85 if key == "xl" else 0.55
        cv.ax.add_patch(Rectangle((x0, y_pred), tile, tile, fc="none", ec=ec, lw=lw, zorder=5))
        cv.ax.add_patch(Rectangle((x0, y_err), tile, tile, fc="none", ec=ec, lw=lw, zorder=5))
        cv.text(x0 + 0.7, y_err + 0.7, mae_str, size=SZ_TICK - 0.6, color="#F8FAFC", ha="left", va="bottom",
                bbox=dict(fc="#0F172A", alpha=0.68, ec="none", pad=0.3), z=8)

    # Colorbars for Panel (a)
    cb_x = x_left + len(SCALES) * (tile + gap_x) + 0.4
    cb_w = 2.2
    grad = np.linspace(1.0, 0.0, 128)[:, None]
    for y_cb, cm_cb, top_lbl in [(y_pred, cmap_pred, "1.0"), (y_err, cmap_err, "0.2")]:
        cv.ax.imshow(grad, extent=(cb_x, cb_x + cb_w, y_cb, y_cb + tile), cmap=cm_cb, aspect="auto", zorder=3)
        cv.ax.add_patch(Rectangle((cb_x, y_cb), cb_w, tile, fc="none", ec=C_BORDER, lw=0.45, zorder=5))
        cv.text(cb_x + cb_w + 0.9, y_cb + tile - 0.4, top_lbl, size=SZ_TICK - 0.3, color=C_MUTED, ha="left", va="top")
        cv.text(cb_x + cb_w + 0.9, y_cb + 0.4, "0", size=SZ_TICK - 0.3, color=C_MUTED, ha="left", va="bottom")

    # -----------------------------------------------------------------------
    # Panel (b): L1a.area cross-seed stability diagnostics (SharpaDex val)
    # -----------------------------------------------------------------------
    x_b1, w_b1 = 18.0, 56.0
    x_b2, w_b2 = 90.0, 62.0
    cv.head(x_b1, 38.5, "b", "L1a.area seed stability (Spearman $\\rho$)", size=SZ_HEAD)
    cv.head(x_b2, 38.5, "c", "Predicted area distribution (mean $\\pm$ std)", size=SZ_HEAD)

    ax1 = cv.axes(x_b1, 8.5, w_b1, 24.0)
    ax2 = cv.axes(x_b2, 8.5, w_b2, 24.0)
    for ax in (ax1, ax2):
        chart_axes(ax, grid="y", size=SZ_BODY, box=True)
        ax.tick_params(labelsize=SZ_TICK, length=2.0, width=0.6, pad=1.5)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
            sp.set_color("#64748B")

    # Organize summary.json by (model, hand)
    by_mh = {}
    for row in summary:
        by_mh.setdefault((row["model"], row["hand"]), {})[row["seed"]] = row

    models_cfg = [
        ("hyx_cnn_m", "TouchDojo-0-M", C_HYX_M, "o", -0.18),
        ("hyx_cnn_xl", "TouchDojo-0-XL", C_HYX_XL, "s", 0.0),
        ("lingbot_small_clip16", "LingBot-Touch S-16", C_LING, "^", 0.18),
    ]

    # X groups: 0 = Left hand, 1 = Right hand; within each, seeds 0, 1, 2
    # We plot x = hand_offset + seed_offset
    ax1.axhline(0.0, color="#94A3B8", lw=0.6, ls="--", zorder=1)
    ax1.axvline(2.5, color="#CBD5E1", lw=0.6, ls="-", zorder=1)
    ax2.axvline(2.5, color="#CBD5E1", lw=0.6, ls="-", zorder=1)

    # GT reference lines on ax2 (left gt_mean=0.073, right gt_mean=0.083)
    ax2.hlines(0.073, -0.4, 2.4, colors="#334155", linestyles=":", lw=0.8, zorder=2)
    ax2.hlines(0.083, 2.6, 5.4, colors="#334155", linestyles=":", lw=0.8, zorder=2)
    ax2.text(5.35, 0.25, "GT ~0.08 pp", fontsize=SZ_TICK - 0.5, color="#334155", ha="right", va="bottom")

    for m_key, m_lbl, col, mk, x_jit in models_cfg:
        for h_idx, hand in enumerate(["left", "right"]):
            xs = np.array([0, 1, 2], dtype=float) + h_idx * 3.0 + x_jit * 0.55
            rhos = [by_mh[(m_key, hand)][s]["spearman_rho"] for s in (0, 1, 2)]
            pmeans = [by_mh[(m_key, hand)][s]["pred_mean"] for s in (0, 1, 2)]
            pstds = [by_mh[(m_key, hand)][s]["pred_std"] for s in (0, 1, 2)]

            ax1.plot(xs, rhos, color=col, lw=1.05, marker=mk, ms=3.2, mfc=col, mec="white", mew=0.4, zorder=4)
            ax2.errorbar(xs, pmeans, yerr=pstds, fmt=mk, color=col, ms=3.0, mfc=col, mec="white", mew=0.4,
                         elinewidth=0.9, capsize=1.6, capthick=0.7, ls="-", lw=0.9, zorder=4)

    for ax in (ax1, ax2):
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_xticklabels(["s0", "s1", "s2", "s0", "s1", "s2"], fontsize=SZ_TICK - 0.3)
        ax.set_xlim(-0.5, 5.5)

    ax1.set_ylim(-0.72, 1.12)
    ax1.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax1.set_ylabel("Spearman $\\rho$ ($\\uparrow$)", fontsize=SZ_BODY, labelpad=1.2, color=C_INK)
    ax1.text(1.0, -0.66, "Left hand", fontsize=SZ_TICK, weight="bold", color=C_INK, ha="center", va="bottom")
    ax1.text(4.0, -0.66, "Right hand", fontsize=SZ_TICK, weight="bold", color=C_INK, ha="center", va="bottom")

    ax2.set_ylim(-1.18, 2.20)
    ax2.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax2.set_ylabel("Pred area (pp)", fontsize=SZ_BODY, labelpad=1.2, color=C_INK)
    ax2.text(1.0, -1.10, "Left hand", fontsize=SZ_TICK, weight="bold", color=C_INK, ha="center", va="bottom")
    ax2.text(4.0, -1.10, "Right hand", fontsize=SZ_TICK, weight="bold", color=C_INK, ha="center", va="bottom")

    # Shared legend at very bottom
    handles = [
        Line2D([0], [0], color=C_HYX_M, lw=1.1, marker="o", ms=3.2, label="TouchDojo-0-M"),
        Line2D([0], [0], color=C_HYX_XL, lw=1.1, marker="s", ms=3.2, label="TouchDojo-0-XL"),
        Line2D([0], [0], color=C_LING, lw=1.1, marker="^", ms=3.2, label="LingBot-Touch Small-16"),
    ]
    cv.chart_legend(handles, [h.get_label() for h in handles], (x_b1 + x_b2 + w_b2) / 2.0, 2.0, ncol=3, size=SZ_TICK, loc="center")

    cv.ax.set_xlim(0, W)
    cv.ax.set_ylim(0, H)

    ov = cv.overlaps()
    tov = cv.text_overlaps()
    wc = cv.wire_crossings()
    print(f"[fig6] overlaps={len(ov)}, text_overlaps={len(tov)}, wire_crossings={len(wc)}")
    if tov:
        print("  tov:", tov)
    assert not ov and not tov and not wc

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_stem = os.path.join(root, "img", "fig6_scale_and_probe_diag")
    cv.save(out_stem, formats=("svg", "png"))
    print(f"Saved: {out_stem}.png, {out_stem}.svg")


if __name__ == "__main__":
    draw()
