"""Generate Figure 7: Cross-Embodiment CAD-to-MANO Alignment & Surface Correspondence.

Pure showcase of the 4 articulated dexterous hands (Route A) and 4 parallel
grippers (Route B, one Palm-oblique view per gripper) overlaid with the MANO
hand and tactile sensor projections, with no UV-grid subplots.

User Design Notes:
  - Pure alignment showcase from 01_sharpa_wave.svg, 02_rysen_apex.svg,
    03_wuji_hand.svg, 04_linkerhand_l25.svg, and gripper_retarget.png.
  - One view (Palm oblique) per parallel gripper; no UV grid marker panels.
  - Strip parenthetical suffixes (URDF/CAD+MANO, fixed CAD+adaptive MANO),
    trailing italic row notes, and per-panel view labels (Palm/Opposite oblique)
    to keep the figure clean and uncluttered.
  - Output PNG + SVG to img/ (no PDF generation per repo rules).
  - Visual system aligned with Fig 1-6 (ACL 156 mm full width, unified DejaVu Serif
    with strict 3-tier font scale: SZ_HEAD=7.2, SZ_BODY=6.3, SZ_SUB=5.8).
  - Compact vertical height (H=74 mm vs original 106 mm, -30%) per user request to
    reduce page footprint while keeping all 8 embodiments and exact typography intact:
    titles are placed inside the top of each grey card and row/legend gaps are tightened.

Usage:
    /usr/bin/python3 scripts/gen_fig7_gripper_retarget.py
"""
from collections import deque
import os
import sys

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

for _cand in (
    os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts"),
    os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts"),
):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from palettes import SZ_BODY, SZ_HEAD, SZ_SUB, setup_unified_font  # noqa: E402
from paperkit import Canvas  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET_DIR = os.path.join(ROOT, "assets", "gripper2hand")
FIG7_TMP = os.path.join(ROOT, "assets", "fig7")

# Reduced canvas height from 106.0 to 74.0 mm to shrink Fig 3's vertical page footprint
# without scaling down fonts or dropping any of the 8 embodiments.
W, H = 156.0, 74.0
C_INK = "#0F172A"
C_MUTED = "#475569"
C_BORDER = "#CBD5E1"
C_CARD = "#F1F5F9"
C_CAD = "#8BA3B8"
C_MANO = "#E6D5C3"
C_TEAL = "#1B7F8E"
C_ORANGE = "#D47234"


def _white_bg_to_alpha(sub):
    """Flood-fill outer near-white background to transparent RGBA."""
    h, w = sub.shape[:2]
    is_white = np.all(sub[..., :3] >= 250, axis=-1)
    bg = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if is_white[0, x]:
            bg[0, x] = True
            q.append((0, x))
        if is_white[h - 1, x] and not bg[h - 1, x]:
            bg[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_white[y, 0] and not bg[y, 0]:
            bg[y, 0] = True
            q.append((y, 0))
        if is_white[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and is_white[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = sub[..., :3]
    if sub.shape[2] == 4:
        rgba[..., 3] = np.where(bg, 0, sub[..., 3])
    else:
        rgba[..., 3] = np.where(bg, 0, 255)
    return rgba


def _place_centered(cv, img_arr, cx, cy, max_w, max_h, zorder=3):
    h_px, w_px = img_arr.shape[:2]
    scale = min(max_w / w_px, max_h / h_px)
    w_mm = w_px * scale
    h_mm = h_px * scale
    x0 = cx - w_mm / 2.0
    y0 = cy - h_mm / 2.0
    cv.ax.imshow(
        img_arr,
        extent=(x0, x0 + w_mm, y0, y0 + h_mm),
        interpolation="bilinear",
        zorder=zorder,
    )
    return scale


def _draw_scale_bar(cv, x0, y0, bar_mm, label="25 mm"):
    cv.ax.plot([x0, x0 + bar_mm], [y0, y0], color="#475569", lw=1.1, solid_capstyle="butt", zorder=6)
    cv.text(x0, y0 + 0.9, label, size=SZ_SUB, color="#475569", ha="left", va="bottom", z=6)


def draw():
    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    # Apply Comic Sans MS after Canvas resets the font defaults.
    setup_unified_font()

    x_left = 4.0
    col_w = 35.8
    gap_x = 1.6

    # -----------------------------------------------------------------------
    # Row 1 / Panel (a): Route A — Articulated Dexterous Hands (4 hands)
    # (User guidance: omit parenthetical suffix & trailing italic note;
    #  place card titles inside the top of each card to save vertical height)
    # -----------------------------------------------------------------------
    y_head_a = H - 1.2
    a_card_top = cv.head(
        2.0,
        y_head_a,
        "a",
        "Route A: Articulated dexterous hands",
        size=SZ_HEAD,
    )

    dex_specs = [
        ("dex_01_sharpa.png", "Sharpa Wave", (220, 1280, 295, 1465)),
        ("dex_02_rysen.png", "Rysen Apex Hand", (220, 1280, 295, 1465)),
        ("dex_03_wuji.png", "Wuji Hand 2.2", (220, 1280, 295, 1465)),
        ("dex_04_linker.png", "LinkerHand L25", (215, 1275, 295, 1465)),
    ]

    a_card_h = 29.5
    a_card_bot = a_card_top - a_card_h
    title_pad_top = 0.9
    img_top_inset = 3.7

    for i, (fname, title, (x0, x1, y0, y1)) in enumerate(dex_specs):
        bx = x_left + i * (col_w + gap_x)
        cx = bx + col_w / 2.0

        cv.ax.add_patch(
            Rectangle((bx, a_card_bot), col_w, a_card_h, fc=C_CARD, ec=C_BORDER, lw=0.5, zorder=2)
        )
        cv.text(cx, a_card_top - title_pad_top, title, size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="top", z=5)

        arr = np.asarray(Image.open(os.path.join(FIG7_TMP, fname)))[y0:y1, x0:x1]
        rgba = _white_bg_to_alpha(arr)
        img_top = a_card_top - img_top_inset
        img_bot = a_card_bot + 0.7
        sc = _place_centered(cv, rgba, cx, (img_top + img_bot) / 2.0, col_w - 1.4, img_top - img_bot, zorder=3)
        # 25 model mm = 122 px in 1482-wide render
        _draw_scale_bar(cv, bx + 1.5, a_card_bot + 1.4, 122.0 * sc, "25 mm")
        # Per-panel view label (Palm/Opposite oblique) omitted per user request

    # -----------------------------------------------------------------------
    # Row 2 / Panel (b): Route B — Parallel Grippers (1 Palm-oblique view each)
    # (User guidance: omit parenthetical suffix & trailing italic note;
    #  place card titles inside the top of each card to save vertical height)
    # -----------------------------------------------------------------------
    y_head_b = a_card_bot - 2.2
    b_card_top = cv.head(
        2.0,
        y_head_b,
        "b",
        "Route B: Two-finger parallel grippers",
        size=SZ_HEAD,
    )

    grip_arr = np.asarray(Image.open(os.path.join(ASSET_DIR, "gripper_retarget.png")))
    # Top row (Palm oblique) of gripper_retarget.png: y=600..1480 excludes native 25 model mm text/bar (y>=1495)
    grip_specs = [
        ("TacCap", (180, 1180, 600, 1480)),
        ("RDT / CTAG2F120", (1330, 2450, 600, 1480)),
        ("Panda gripper", (2630, 3650, 600, 1480)),
        ("Robotiq 2F-85", (3870, 4890, 600, 1480)),
    ]

    b_card_h = 27.5
    b_card_bot = b_card_top - b_card_h

    for i, (title, (x0, x1, y0, y1)) in enumerate(grip_specs):
        bx = x_left + i * (col_w + gap_x)
        cx = bx + col_w / 2.0

        cv.ax.add_patch(
            Rectangle((bx, b_card_bot), col_w, b_card_h, fc=C_CARD, ec=C_BORDER, lw=0.5, zorder=2)
        )
        cv.text(cx, b_card_top - title_pad_top, title, size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="top", z=5)

        sub = grip_arr[y0:y1, x0:x1]
        rgba = _white_bg_to_alpha(sub)
        img_top = b_card_top - img_top_inset
        img_bot = b_card_bot + 0.7
        sc = _place_centered(cv, rgba, cx, (img_top + img_bot) / 2.0, col_w - 1.4, img_top - img_bot, zorder=3)
        # 25 model mm = 116 px in gripper_retarget.png
        _draw_scale_bar(cv, bx + 1.5, b_card_bot + 1.4, 116.0 * sc, "25 mm")

    # -----------------------------------------------------------------------
    # Shared legend at bottom
    # -----------------------------------------------------------------------
    handles = [
        Patch(facecolor=C_CAD, edgecolor="#64748B", lw=0.4, label="Robot CAD (URDF materials)"),
        Patch(facecolor=C_MANO, edgecolor="#B8A48E", lw=0.4, label="MANO hand"),
        Line2D([0], [0], color=C_TEAL, lw=1.2, marker=".", ms=4.0, label="Sensor boundary / surface"),
        Line2D([0], [0], color=C_ORANGE, lw=1.2, ls="--", marker=".", ms=4.0, label="Projected MANO patch"),
    ]
    cv.chart_legend(
        handles,
        [h.get_label() for h in handles],
        W / 2.0,
        max(2.3, b_card_bot / 2.0),
        ncol=4,
        size=SZ_SUB,
        loc="center",
    )

    cv.ax.set_xlim(0, W)
    cv.ax.set_ylim(0, H)

    ov = cv.overlaps()
    tov = cv.text_overlaps()
    wc = cv.wire_crossings()
    print(f"[fig7] overlaps={len(ov)}, text_overlaps={len(tov)}, wire_crossings={len(wc)}")
    if tov:
        print("  tov:", tov)
    assert not ov and not tov and not wc

    out_stem = os.path.join(ROOT, "img", "fig7_gripper_retarget_generalization")
    cv.save(out_stem, formats=("svg", "png"))
    print(f"Saved: {out_stem}.png, {out_stem}.svg")


if __name__ == "__main__":
    draw()
