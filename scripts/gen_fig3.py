"""Generate Figure 3: Real Bimanual MANO UV Examples Across All Six Unified Corpora.

Reads real exported 128x128 canonical MANO UV frames from assets/fig3/
(sourced from paper_vis_exports/fig3_partial/ for the five Sharpa dexterous-hand
corpora and paper_vis_exports/group1_l0_qual/C_TacVerse/gt.npy for TacVerse).

User Design Notes:
  - Replaces the previous AI-generated hand-silhouette placeholder with real
    128x128 canonical MANO UV raster maps using the same `inferno` colormap and
    serif typography as Figure 4 (`gen_fig4.py`).
  - Uses per-tile square-root normalization (gamma=0.5) on [0, tile_max] with
    explicit `max` annotations inside each tile and a matching nonlinear tick
    (0.25 at midpoint) on the shared colorbar, so both dense 5-finger contacts
    (T-Rex, FTP-1) and sparse high-peak contacts (SharpaDex, RoCo, Origami,
    TacVerse) remain legible at print size without fabricating any pixels.
  - Highlights coverage/route distinctions cleanly via tile border accents
    (neutral slate for 5-finger Route A, teal for 3-finger partial FTP-1,
    royal blue for 2-pad depth-proxy TacVerse Route B) without nested card frames.
  - Per user guidance: TacVerse uses the same uniform 128x128 UV visualization
    as the other five corpora—no separate zoomed inset and no selection box.
    When `left.npy` is not yet exported, TacVerse displays its real Right Hand
    128x128 tile centered at the exact same scale; automatically switches to
    bimanual Left/Right rendering if `assets/fig3/TacVerse/left.npy` is added.
  - No PDF generation per repo rules (PNG + SVG only).

Usage:
    /Users/three/.local/share/cs-paper-figure/venv/bin/python scripts/gen_fig3.py
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch

SKILL_SCRIPTS = "/Users/three/.claude/plugins/marketplaces/cs-paper-figure-skill/skills/cs-paper-figure/scripts"
sys.path.insert(0, SKILL_SCRIPTS)
from paperkit import Canvas  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "assets", "fig3")

W, H = 156.0, 78.0

# Palette (consistent with gen_fig4.py)
C_INK = "#0F172A"
C_MUTED = "#475569"
C_BORDER = "#CBD5E1"
C_RULE = "#E2E8F0"
C_TEAL = "#0F766E"      # Partial 3-finger coverage (FTP-1)
C_BLUE = "#1D4ED8"      # Parallel gripper Route B (TacVerse)
C_ZOOM = "#38BDF8"      # Crisp cyan zoom callout box on dark inferno ground

# Type scale (3 sizes, all >= 5.2 pt)
SZ_TITLE = 7.2
SZ_BODY = 6.0
SZ_SUB = 5.2

CORPORA = [
    # row 0: 5-finger full dexterous corpora
    {
        "dir": "SharpaDex",
        "title": "SharpaDex",
        "meta": "5 Fingers · Intensity Proxy",
        "route": "Route A",
        "accent": C_BORDER,
        "title_color": C_INK,
        "row": 0,
        "col": 0,
    },
    {
        "dir": "T-Rex",
        "title": "T-Rex",
        "meta": "5 Fingers · Intensity Proxy",
        "route": "Route A",
        "accent": C_BORDER,
        "title_color": C_INK,
        "row": 0,
        "col": 1,
    },
    {
        "dir": "RoCo",
        "title": "RoCo Assembly",
        "meta": "5 Fingers · Intensity Proxy",
        "route": "Route A",
        "accent": C_BORDER,
        "title_color": C_INK,
        "row": 0,
        "col": 2,
    },
    # row 1: 5-finger Origami + 3-finger partial FTP-1 + 2-pad depth TacVerse
    {
        "dir": "Origami",
        "title": "Origami",
        "meta": "5 Fingers · Intensity Proxy",
        "route": "Route A",
        "accent": C_BORDER,
        "title_color": C_INK,
        "row": 1,
        "col": 0,
    },
    {
        "dir": "FTP-1",
        "title": "FTP-1",
        "meta": "3 Fingers (T/I/M) · Partial",
        "route": "Route A",
        "accent": C_TEAL,
        "title_color": C_TEAL,
        "row": 1,
        "col": 1,
    },
    {
        "dir": "TacVerse",
        "title": "TacVerse",
        "meta": "2 Pads (T/I) · Depth Proxy",
        "route": "Route B",
        "accent": C_BLUE,
        "title_color": C_BLUE,
        "row": 1,
        "col": 2,
    },
]


def _load_uv(path):
    arr = np.load(path)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return arr.astype(np.float32)


def _norm_display(arr, vmax, gamma=0.5):
    """Per-tile monotonic power-law normalization on [0, vmax] for sparse contact visibility."""
    lin = np.clip(arr / max(vmax, 1e-6), 0.0, 1.0)
    return np.power(lin, gamma)


def _find_zoom_box(arr, crop_size=24):
    """Find a tight square crop centered on the highest-intensity contact pad."""
    h, w = arr.shape
    py, px = np.unravel_index(int(np.argmax(arr)), arr.shape)
    half = crop_size // 2
    y0 = int(np.clip(py - half, 0, h - crop_size))
    x0 = int(np.clip(px - half, 0, w - crop_size))
    return x0, y0, crop_size


def draw():
    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    cmap = plt.get_cmap("inferno")

    # Grid geometry in mm
    x_left = 1.5
    tile = 21.4
    inner_gap = 1.5
    pair_w = 2 * tile + inner_gap  # 44.3 mm
    col_gap = 4.2
    row_h = 34.4
    row_gap = 4.2
    y_top = H - 2.2

    for spec in CORPORA:
        r = spec["row"]
        c = spec["col"]
        px0 = x_left + c * (pair_w + col_gap)
        py_top = y_top - r * (row_h + row_gap)

        # Panel head: corpus name (left) + route tag (right) + thin hairline
        y_head = py_top - 2.2
        cv.text(px0, y_head, spec["title"], size=SZ_TITLE, weight="bold",
                color=spec["title_color"], ha="left", va="center")
        route_col = spec["accent"] if spec["accent"] != C_BORDER else C_MUTED
        cv.text(px0 + pair_w, y_head, spec["route"], size=SZ_SUB, weight="bold",
                color=route_col, ha="right", va="center")
        cv.ax.plot([px0, px0 + pair_w], [py_top - 4.4, py_top - 4.4],
                   color=spec["accent"] if spec["accent"] != C_BORDER else C_RULE,
                   lw=0.75 if spec["accent"] != C_BORDER else 0.55, zorder=4)

        # Tile coordinates
        y_sub = py_top - 6.6
        tile_y0 = py_top - 8.4 - tile
        t1_x0 = px0
        t2_x0 = px0 + tile + inner_gap

        cdir = os.path.join(DATA_DIR, spec["dir"])
        left_path = os.path.join(cdir, "left.npy")
        right_path = os.path.join(cdir, "right.npy")
        has_left = os.path.exists(left_path)

        ec = spec["accent"]
        lw = 0.85 if ec != C_BORDER else 0.55

        if has_left:
            arr_l = _load_uv(left_path)
            arr_r = _load_uv(right_path)
            tiles_info = [
                (t1_x0, "Left Hand", arr_l),
                (t2_x0, "Right Hand", arr_r),
            ]
            for tx0, sub_lbl, arr in tiles_info:
                cv.text(tx0 + tile / 2.0, y_sub, sub_lbl, size=SZ_BODY,
                        color=C_MUTED, ha="center", va="center")
                vmax = float(arr.max())
                norm = _norm_display(arr, vmax, gamma=0.5)
                cv.ax.imshow(norm, extent=(tx0, tx0 + tile, tile_y0, tile_y0 + tile),
                             cmap=cmap, vmin=0.0, vmax=1.0,
                             interpolation="nearest", aspect="equal", zorder=3)
                cv.ax.add_patch(Rectangle((tx0, tile_y0), tile, tile,
                                          fc="none", ec=ec, lw=lw, zorder=5))
                cv.text(tx0 + 0.9, tile_y0 + 0.9, f"max {vmax:.2f}",
                        size=SZ_SUB, color="#F8FAFC", ha="left", va="bottom",
                        z=8, bbox=dict(fc="#0F172A", alpha=0.68, ec="none", pad=0.35))
        else:
            # Uniform 128x128 visualization without zoom/selection box (per user guidance):
            # center the real Right Hand 128x128 tile at identical scale when left.npy is absent.
            arr_r = _load_uv(right_path)
            vmax = float(arr_r.max())
            norm_r = _norm_display(arr_r, vmax, gamma=0.5)
            tx0 = px0 + (pair_w - tile) / 2.0

            cv.text(tx0 + tile / 2.0, y_sub, "Right Hand", size=SZ_BODY,
                    color=C_MUTED, ha="center", va="center")
            cv.ax.imshow(norm_r, extent=(tx0, tx0 + tile, tile_y0, tile_y0 + tile),
                         cmap=cmap, vmin=0.0, vmax=1.0,
                         interpolation="nearest", aspect="equal", zorder=3)
            cv.ax.add_patch(Rectangle((tx0, tile_y0), tile, tile,
                                      fc="none", ec=ec, lw=lw, zorder=5))
            cv.text(tx0 + 0.9, tile_y0 + 0.9, f"max {vmax:.2f}",
                    size=SZ_SUB, color="#F8FAFC", ha="left", va="bottom",
                    z=8, bbox=dict(fc="#0F172A", alpha=0.68, ec="none", pad=0.35))

        # Bottom coverage / signal metadata line
        cv.text(px0 + pair_w / 2.0, tile_y0 - 2.3, spec["meta"],
                size=SZ_SUB + 0.2, color=C_MUTED, ha="center", va="center")

    # Shared vertical colorbar on the right spanning both rows' tile area
    cb_x = x_left + 3 * pair_w + 2 * col_gap + 2.8  # 145.6 mm
    cb_w = 2.6
    cb_y0 = y_top - (row_h + row_gap) - 8.4 - tile
    cb_y1 = y_top - 8.4
    cb_ymid = (cb_y0 + cb_y1) / 2.0
    grad = np.linspace(1.0, 0.0, 256)[:, None]
    cv.ax.imshow(grad, extent=(cb_x, cb_x + cb_w, cb_y0, cb_y1),
                 cmap=cmap, aspect="auto", zorder=3)
    cv.ax.add_patch(Rectangle((cb_x, cb_y0), cb_w, cb_y1 - cb_y0,
                              fc="none", ec=C_BORDER, lw=0.55, zorder=5))
    # Explicit nonlinear tick labels for gamma=0.5 (midpoint = 0.25 * max)
    cv.ax.plot([cb_x + cb_w, cb_x + cb_w + 0.6], [cb_ymid, cb_ymid], color=C_MUTED, lw=0.5, zorder=5)
    cv.text(cb_x + cb_w + 0.9, cb_y1 - 0.3, "1.0", size=SZ_SUB,
            color=C_MUTED, ha="left", va="top")
    cv.text(cb_x + cb_w + 0.9, cb_ymid, "0.25", size=SZ_SUB,
            color=C_MUTED, ha="left", va="center")
    cv.text(cb_x + cb_w + 0.9, cb_y0 + 0.3, "0", size=SZ_SUB,
            color=C_MUTED, ha="left", va="bottom")
    cv.text(cb_x + cb_w + 5.8, cb_ymid,
            "Per-tile Proxy / max (γ=0.5)", size=SZ_BODY,
            color=C_INK, ha="center", va="center", rotation=90)

    cv.ax.set_xlim(0, W)
    cv.ax.set_ylim(0, H)

    ov = cv.overlaps()
    tov = cv.text_overlaps()
    wc = cv.wire_crossings()
    print(f"[fig3] overlaps={len(ov)}, text_overlaps={len(tov)}, wire_crossings={len(wc)}")
    if ov:
        print("  ov:", ov)
    if tov:
        print("  tov:", tov)
    if wc:
        print("  wc:", wc)
    assert not ov and not tov and not wc

    out_stem = os.path.join(ROOT, "img", "fig3_dataset_uv_examples_v2")
    cv.save(out_stem, formats=("svg", "png"))
    print(f"Saved: {out_stem}.png, {out_stem}.svg")


if __name__ == "__main__":
    draw()
