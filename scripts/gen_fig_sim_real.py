"""Generate Figure: Simulation & Real-World Closed-Loop Rollout Strip (PNG + SVG, no PDF).

User Design Notes:
  - Follow tight, low-whitespace layout of assets/image copy.png:
    * Rotated vertical row labels on the left (Simulation / Real-World).
    * Single clean black "Time" arrow across the top; no timestamp pills on pixels.
    * Tight column gutters (~1.2 mm) and minimal vertical padding.
    * Top row (Simulation): 5 keyframes from 0-13s of rubik_five_specialists_uv_tactile.mp4
      (saved in assets/sim_real/frames_0_13s/), pairing each 3D manipulation frame with
      its synchronized MANO UV tactile contact map directly underneath.
    * Dashed horizontal separator between Simulation and Real-World rows.
    * Bottom row (Real-World): 5 keyframes from assets/sim_real/realworld.png.
    * Keep just row names and the time arrow so the synchronized UV maps stay prominent.
  - User adjustment (layout, exact UV ratio & height):
    * NEVER crop or distort the bimanual MANO UV atlas — keep the full 314x156 (2:1,
      two exact 128x128 squares) crop for both Simulation and Real-World placeholder rows.
    * Crop the Simulation 3D scene to 16:9 (matching Real-World aspect ratio) and scale
      tile_w to 24.4 mm (W≈132.8 mm, included at width=0.83\textwidth for 1:1 typography)
      so total figure height stays <= 58.8 mm even with the reserved equal-sized UV row
      under Real-World (temporarily reusing Simulation UV maps as placeholders).
  - No PDF export per repo rules (PNG + SVG only in img/).

Usage:
    /usr/bin/python3 scripts/gen_fig_sim_real.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

for _cand in (
    os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts"),
    os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts"),
):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break

from paperkit import Canvas  # noqa: E402
from palettes import PALETTES, SZ_BODY, SZ_HEAD, SZ_SUB, setup_unified_font  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_FRAMES_DIR = os.path.join(ROOT, "assets", "sim_real", "frames_0_13s")
REAL_PATH = os.path.join(ROOT, "assets", "sim_real", "realworld.png")
OUT_STEM = os.path.join(ROOT, "img", "fig_sim_real_rollout")

PAL = PALETTES["xplore_015_09"]
C_INK = "#111827"
C_HERO = PAL[1]
C_WARM = PAL[3]

# 5 keyframes from 0-13s (25 fps) with clear manipulation stages & active UV tactile contact
SIM_SPECS = [
    (0,   "Turn L'"),
    (76,  "Roll L→F"),
    (101, "Turn F'"),
    (150, "Roll F→U"),
    (252, "Turn U'"),
]

REAL_SPECS = [
    "Approach",
    "Grasp",
    "Lift",
    "Transport",
    "Place",
]


def _load_sim_pairs() -> list[tuple[np.ndarray, np.ndarray]]:
    pairs = []
    for idx, _ in SIM_SPECS:
        p = os.path.join(SIM_FRAMES_DIR, f"frame_{idx:04d}.png")
        im = Image.open(p).convert("RGB")
        # Crop 3D scene to 16:9 (648x364, aspect 1.780) matching Real-World (983.2x553, aspect 1.778)
        scene = np.asarray(im.crop((0, 116, 648, 480)))
        # Keep the FULL untouched bimanual MANO UV atlas box (314x156, exact 2:1 = two 128x128 squares)
        uv = np.asarray(im.crop((663, 149, 977, 305)))
        pairs.append((scene, uv))
    return pairs


def _load_real_crops() -> list[np.ndarray]:
    rw = Image.open(REAL_PATH).convert("RGB")
    w, h = rw.size
    step = w / 5.0
    crops = []
    for i in range(5):
        x0 = int(round(i * step))
        x1 = int(round((i + 1) * step))
        crops.append(np.asarray(rw.crop((x0, 0, x1, h))))
    return crops


def _save_no_pdf(cv: Canvas, stem: str) -> None:
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    cv.fig.savefig(stem + ".svg", format="svg", bbox_inches="tight", pad_inches=0.02)
    cv.fig.savefig(stem + ".png", format="png", dpi=600, bbox_inches="tight", pad_inches=0.02)


def draw() -> None:
    sim_pairs = _load_sim_pairs()
    real_imgs = _load_real_crops()

    # Sized to W=132.8 mm (include at width=0.83\textwidth) so BOTH exact 2:1 UV rows and
    # exact 16:9 RGB scene rows fit cleanly inside H <= 58.8 mm with zero distortion.
    x_left = 7.2
    gap_x = 0.7
    tile_w = 24.4
    W = x_left + 5 * tile_w + 4 * gap_x + 0.8      # 132.80 mm

    # Match Simulation and Real-World scene heights strictly to Real-World aspect ratio (553 / 983.2)
    real_h = tile_w * (553.0 / 983.2)              # 13.72 mm
    scene_h = real_h                               # 13.72 mm
    uv_gap = 0.45
    uv_h = tile_w * (156.0 / 314.0)                # 12.12 mm (exact 2:1 bimanual UV squares!)
    sep_gap = 1.2
    top_h = 4.2
    bot_pad = 0.4

    # Total H = 0.4 + 12.12 + 0.45 + 13.72 + 1.2 + 12.12 + 0.45 + 13.72 + 4.2 = 58.38 mm (<= old 58.80 mm)
    H = bot_pad + uv_h + uv_gap + real_h + sep_gap + uv_h + uv_gap + scene_h + top_h

    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()

    # Vertical positions (bottom-up): Real UV placeholder -> Real scene -> separator -> Sim UV -> Sim scene -> arrow
    y_real_uv = bot_pad
    y_real_img = y_real_uv + uv_h + uv_gap
    y_sep = y_real_img + real_h + sep_gap / 2.0
    y_sim_uv = y_real_img + real_h + sep_gap
    y_sim_scene = y_sim_uv + uv_h + uv_gap
    y_arrow = y_sim_scene + scene_h + 1.2

    x_end = x_left + 5 * tile_w + 4 * gap_x

    # Top "Time" arrow (matching assets/image copy.png)
    cv.arrow([(x_left, y_arrow), (x_end, y_arrow)], color=C_INK, lw=0.9, head=1.5)
    cv.text((x_left + x_end) / 2.0, y_arrow + 1.7, "Time",
            size=SZ_HEAD, weight="bold", color=C_INK, ha="center", va="center")

    # Left rotated vertical row labels
    cv.text(3.2, y_sim_uv + (uv_h + uv_gap + scene_h) / 2.0, "Simulation",
            size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="center",
            rotation=90, linespacing=1.1)
    cv.text(3.2, y_real_uv + (uv_h + uv_gap + real_h) / 2.0, "Real world",
            size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="center",
            rotation=90, linespacing=1.1)

    # Simulation row: 3D scene + trimmed UV tactile map directly beneath
    for i, ((_, desc), (scene, uv)) in enumerate(zip(SIM_SPECS, sim_pairs)):
        x0 = x_left + i * (tile_w + gap_x)
        cv.ax.imshow(scene, extent=(x0, x0 + tile_w, y_sim_scene, y_sim_scene + scene_h),
                     interpolation="lanczos", aspect="auto", zorder=3)
        cv.ax.imshow(uv, extent=(x0, x0 + tile_w, y_sim_uv, y_sim_uv + uv_h),
                     interpolation="nearest", aspect="auto", zorder=3)

    # Dashed horizontal separator between Simulation and Real-World
    cv.ax.plot([x_left, x_end], [y_sep, y_sep], color=C_INK, lw=0.85,
               linestyle=(0, (4, 3)), zorder=6)

    # Real-World row: real RGB frame + equal-sized tactile UV placeholder slot (reusing sim UV temporarily)
    for i, (arr, (_, uv_placeholder)) in enumerate(zip(real_imgs, sim_pairs)):
        x0 = x_left + i * (tile_w + gap_x)
        cv.ax.imshow(arr, extent=(x0, x0 + tile_w, y_real_img, y_real_img + real_h),
                     interpolation="lanczos", aspect="auto", zorder=3)
        cv.ax.imshow(uv_placeholder, extent=(x0, x0 + tile_w, y_real_uv, y_real_uv + uv_h),
                     interpolation="nearest", aspect="auto", zorder=3)
        cv.ax.add_patch(Rectangle((x0, y_real_uv), tile_w, uv_h, fc="none",
                                  ec="#94A3B8", lw=0.5, ls=(0, (2.5, 2.0)), zorder=5))

    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    _save_no_pdf(cv, OUT_STEM)
    print(f"Saved {OUT_STEM}.png and {OUT_STEM}.svg ({W}x{H:.1f} mm)")


if __name__ == "__main__":
    draw()
