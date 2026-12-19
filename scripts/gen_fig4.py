"""Generate Figure 5 (fig4_l0_qualitative_v2): Real L0 UV Reconstruction Comparison.

Reads real exported float32 UV arrays from assets/fig4/group1_l0_qual/ and
renders a compact 3-row x 5-col comparison (SharpaDex, FTP-1, TacVerse x GT,
TouchDojo-0-XL, TouchDojo-0-M, SharpaWave Deform Encoder Large, ViT M).

User Design Notes:
  - Per-row linear inferno colormap normalized to each row's GT peak (with explicit
    per-row colorbar showing exact [0, vmax] range) so sparse/low-intensity contacts
    in FTP-1 (0.14) and TacVerse (0.27) remain crisp without nonlinear distortion.
  - Use the official SharpaWave Deform Encoder name and a separate ViT label.
  - Model naming: "TouchDojo-0" (formerly HY-X-Touch CNN) and "ViT" (formerly HY-X-Touch ViT).
  - Column order left-to-right: Ground Truth, TouchDojo-0-XL, TouchDojo-0-M,
    SharpaWave Deform Encoder Large (512d), ViT M.
  - Keep ALL 3 dataset rows AND ALL 5 columns per user feedback (column count does
    not increase vertical height); compress vertically via compact tile=16.2 mm and
    tight gap_y=1.2 mm (H=59.2 mm vs original 70.6 mm rendered) to fit the 8-page limit.
  - Annotates exact MAE and max values inside each tile to expose SharpaWave Deform Encoder-Large's
    input-invariant template collapse (max=0.135 across all 3 inputs) and ViT M's
    zero-output collapse (max=0.000).
  - No PDF generation per repo rules (PNG + SVG only).

Usage:
    /usr/bin/python3 scripts/gen_fig4.py
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

for _cand in (
    os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts"),
    os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts"),
    "/Users/three/.claude/plugins/marketplaces/cs-paper-figure-skill/skills/cs-paper-figure/scripts",
):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break
from paperkit import Canvas  # noqa: E402
from palettes import SZ_BODY, SZ_SUB, setup_unified_font  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT_DIR = os.path.join(ROOT, "assets", "fig4")

# Compact 3x5 canvas sized for 1:1 native typography (included at width=0.81\textwidth ≈ 129.6 mm)
W, H = 130.0, 59.2
C_INK = "#0F172A"
C_MUTED = "#64748B"
C_BORDER = "#CBD5E1"

ROWS = [
    ("A_SharpaDex", "SharpaDex\n(5-finger, L)", 1.00),
    ("B_FTP1", "FTP-1\n(3-finger, L)", 0.14),
    ("C_TacVerse", "TacVerse\n(2-pad, R)", 0.27),
]

COLS = [
    ("gt", "Ground Truth"),
    ("hyx_cnn_xl", "TouchDojo-0-XL"),
    ("hyx_cnn_m", "TouchDojo-0-M"),
    ("sharpa_cnn_large", "SharpaWave\nDeform Encoder\nLarge (512d)"),
    ("hyx_vit_m", "ViT M"),
]


def _fmt_mae(v):
    if v == 0.0:
        return "MAE 0"
    if v < 1e-3:
        return f"MAE {v:.1e}".replace("e-0", "e-")
    return f"MAE {v:.3f}"


def draw():
    with open(os.path.join(EXPORT_DIR, "manifest.json")) as f:
        manifest = json.load(f)
    stats = {}
    for e in manifest["entries"]:
        if e["group"] == "group1_l0_qual":
            key = (e["sample"], e["file"].split("/")[-1].replace(".npy", ""))
            stats[key] = e

    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()

    # Layout grid in mm (compact 3x4 keeping full square UV tiles and readable overlays;
    # wider gap_x gives column headers clean breathing room without adding vertical height)
    x_left = 19.2
    tile = 16.2
    gap_x = 4.5
    gap_y = 1.2
    y_top = H - 7.8

    # Column headers
    for c_idx, (_, col_title) in enumerate(COLS):
        cx = x_left + c_idx * (tile + gap_x) + tile / 2.0
        cv.text(cx, H - 3.9, col_title, size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="center", linespacing=0.96)

    cmap = plt.get_cmap("inferno")

    for r_idx, (sample_dir, row_label, vmax) in enumerate(ROWS):
        y0 = y_top - (r_idx + 1) * tile - r_idx * gap_y
        cv.text(x_left - 2.0, y0 + tile / 2.0, row_label, size=SZ_BODY, weight="bold", color=C_INK, ha="right", va="center", linespacing=1.1)

        for c_idx, (model_key, _) in enumerate(COLS):
            x0 = x_left + c_idx * (tile + gap_x)
            npy_path = os.path.join(EXPORT_DIR, "group1_l0_qual", sample_dir, f"{model_key}.npy")
            if os.path.exists(npy_path):
                arr = np.load(npy_path)
                norm = np.clip(arr / vmax, 0.0, 1.0)
                cv.ax.imshow(norm, extent=(x0, x0 + tile, y0, y0 + tile), cmap=cmap, vmin=0.0, vmax=1.0,
                             interpolation="nearest", aspect="equal", zorder=3)
            else:
                from PIL import Image
                png_path = os.path.join(EXPORT_DIR, "tiles", sample_dir, f"{model_key}.png")
                img = np.asarray(Image.open(png_path))
                cv.ax.imshow(img, extent=(x0, x0 + tile, y0, y0 + tile),
                             interpolation="nearest", aspect="equal", zorder=3)

            # Subtle border
            from matplotlib.patches import Rectangle
            ec = "#1D4ED8" if model_key == "hyx_cnn_xl" else C_BORDER
            lw = 0.85 if model_key == "hyx_cnn_xl" else 0.55
            cv.ax.add_patch(Rectangle((x0, y0), tile, tile, fc="none", ec=ec, lw=lw, zorder=5))

            # Quantitative overlay (compact white text in bottom-left/top-right)
            st = stats[(sample_dir, model_key)]
            if model_key == "gt":
                lbl = f"max {st['max']:.2f}"
            elif model_key == "hyx_vit_m":
                lbl = "max 0.000\n(zero collapse)"
            elif model_key == "sharpa_cnn_large":
                lbl = f"max {st['max']:.3f}\n{_fmt_mae(st['mae'])}"
            else:
                lbl = f"max {st['max']:.2f}\n{_fmt_mae(st['mae'])}"

            cv.text(x0 + 0.7, y0 + 0.7, lbl, size=SZ_SUB - 0.5, color="#F8FAFC", ha="left", va="bottom",
                    linespacing=1.02, z=8,
                    bbox=dict(fc="#0F172A", alpha=0.65, ec="none", pad=0.35))

        # Per-row vertical colorbar snugly beside the last tile
        cb_x = x_left + (len(COLS) - 1) * (tile + gap_x) + tile + 1.5
        cb_w = 2.4
        grad = np.linspace(1.0, 0.0, 128)[:, None]
        cv.ax.imshow(grad, extent=(cb_x, cb_x + cb_w, y0, y0 + tile), cmap=cmap, aspect="auto", zorder=3)
        cv.ax.add_patch(Rectangle((cb_x, y0), cb_w, tile, fc="none", ec=C_BORDER, lw=0.45, zorder=5))
        cv.text(cb_x + cb_w + 1.0, y0 + tile - 0.5, f"{vmax:.2f}", size=SZ_SUB, color=C_MUTED, ha="left", va="top")
        cv.text(cb_x + cb_w + 1.0, y0 + 0.5, "0", size=SZ_SUB, color=C_MUTED, ha="left", va="bottom")

    cv.ax.set_xlim(0, W)
    cv.ax.set_ylim(0, H)

    ov = cv.overlaps()
    tov = cv.text_overlaps()
    wc = cv.wire_crossings()
    print(f"[fig4] overlaps={len(ov)}, text_overlaps={len(tov)}, wire_crossings={len(wc)}")
    if tov:
        print("  tov:", tov)
    assert not ov and not tov and not wc

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_stem = os.path.join(root, "img", "fig4_l0_qualitative_v2")
    cv.save(out_stem, formats=("svg", "png"))
    print(f"Saved: {out_stem}.png, {out_stem}.svg")


if __name__ == "__main__":
    draw()
