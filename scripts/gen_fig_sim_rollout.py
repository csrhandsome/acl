"""Generate Figure 7: Closed-Loop Simulation Rollouts (Rubik & Cube Reorient; PNG + SVG, no PDF).

User Design Notes:
  - Separate new figure name `img/fig_sim_rollout` (distinct from legacy `img/fig_sim_real_rollout`).
  - Split all 20 individual frame/UV tiles into `assets/sim_real/tiles_v2/` so the figure is
    reproducible and each tile stays an independent draggable image in editable PPTX export.
  - Follow the clean style of `scripts/gen_fig_sim_real.py`:
    * Single black "Time" arrow across the top; zero clutter labels (no Flip / 90° to goal /
      timestamps / Simulation / Tactile UV text).
    * Rotated vertical task labels on the left ("Rubik five-move" / "Cube reorient").
    * Dashed horizontal separator between the two simulation tasks.
    * Fill a single column with tighter scene crops and native-size labels.
  - No PDF export per repo rules (PNG + SVG only in img/).

Usage:
    /usr/bin/python3 scripts/gen_fig_sim_rollout.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

for _cand in (
    os.path.expanduser("~/.gemini/config/skills/cs-paper-figure/scripts"),
    os.path.expanduser("~/.agents/skills/cs-paper-figure/scripts"),
):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
        break

from paperkit import Canvas  # noqa: E402
from palettes import SZ_BODY, SZ_HEAD, setup_unified_font  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILES_DIR = os.path.join(ROOT, "assets", "sim_real", "tiles_v2")
OUT_STEM = os.path.join(ROOT, "img", "fig_sim_rollout")

C_INK = "#111827"

# Uniform trims inside each 320-px-wide tile (removes empty margin only; preserves every
# fingertip, cube corner, MANO hand outline, and contact pixel with zero aspect distortion).
SIM_CROP_X = (33, 257)
SIM_CROP_Y = (30, 230)   # height = 200 px out of 231/232 px (empty blue sky/floor trimmed)
UV_CROP_Y = (67, 261)    # height = 194 px out of 314 px (pure-black dead margin trimmed)


def _load_task_pairs(prefix: str) -> list[tuple[np.ndarray, np.ndarray]]:
    pairs = []
    for i in range(5):
        sim_im = Image.open(os.path.join(TILES_DIR, f"{prefix}_sim_{i}.png")).convert("RGB")
        uv_im = Image.open(os.path.join(TILES_DIR, f"{prefix}_uv_{i}.png")).convert("RGB")
        sim = np.asarray(sim_im.crop((SIM_CROP_X[0], SIM_CROP_Y[0], SIM_CROP_X[1], SIM_CROP_Y[1])))
        uv = np.asarray(uv_im.crop((0, UV_CROP_Y[0], 320, UV_CROP_Y[1])))
        pairs.append((sim, uv))
    return pairs


def _save_no_pdf(cv: Canvas, stem: str) -> None:
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    cv.fig.savefig(stem + ".svg", format="svg", bbox_inches="tight", pad_inches=0.002)
    cv.fig.savefig(stem + ".png", format="png", dpi=600, bbox_inches="tight", pad_inches=0.002)


def draw() -> None:
    rubik_pairs = _load_task_pairs("rubik")
    cube_pairs = _load_task_pairs("cube")

    # Fill the single column without stretching the hands or the UV maps.
    W = 77.0
    x_left = 6.0
    gap_x = 0.35
    tile_w = (W - x_left - 4 * gap_x) / 5
    sim_h = tile_w * (SIM_CROP_Y[1] - SIM_CROP_Y[0]) / (SIM_CROP_X[1] - SIM_CROP_X[0])
    uv_h = tile_w * (UV_CROP_Y[1] - UV_CROP_Y[0]) / 320
    uv_gap = 0.28
    sep_gap = 1.6
    top_h = 4.7
    bot_pad = 0
    H = 2 * (uv_h + uv_gap + sim_h) + sep_gap + top_h

    cv = Canvas(W, H, family="serif", size=SZ_BODY)
    setup_unified_font()

    y_cube_uv = bot_pad
    y_cube_sim = y_cube_uv + uv_h + uv_gap
    y_sep = y_cube_sim + sim_h + sep_gap / 2.0
    y_rubik_uv = y_cube_sim + sim_h + sep_gap
    y_rubik_sim = y_rubik_uv + uv_h + uv_gap
    y_arrow = y_rubik_sim + sim_h + 1.25

    x_end = x_left + 5 * tile_w + 4 * gap_x

    # Top "Time" arrow (matching legacy fig_sim_real_rollout style)
    cv.arrow([(x_left, y_arrow), (x_end, y_arrow)], color=C_INK, lw=0.65, head=1.5)
    cv.text((x_left + x_end) / 2.0, y_arrow + 1.75, "Time",
            size=SZ_HEAD, weight="bold", color=C_INK, ha="center", va="center")

    # Left rotated vertical task labels (replacing Simulation / Real world)
    cv.text(2.6, y_rubik_uv + (uv_h + uv_gap + sim_h) / 2.0, "Rubik\nfive-move",
            size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="center",
            rotation=90, linespacing=1.15)
    cv.text(2.6, y_cube_uv + (uv_h + uv_gap + sim_h) / 2.0, "Cube\nreorient",
            size=SZ_BODY, weight="bold", color=C_INK, ha="center", va="center",
            rotation=90, linespacing=1.15)

    # Top task: Rubik five-move sequence (3D scene + synchronized tactile UV)
    for i, (sim, uv) in enumerate(rubik_pairs):
        x0 = x_left + i * (tile_w + gap_x)
        cv.ax.imshow(sim, extent=(x0, x0 + tile_w, y_rubik_sim, y_rubik_sim + sim_h),
                     interpolation="lanczos", aspect="auto", zorder=3)
        cv.ax.imshow(uv, extent=(x0, x0 + tile_w, y_rubik_uv, y_rubik_uv + uv_h),
                     interpolation="nearest", aspect="auto", zorder=3)

    # Dashed horizontal separator between the two tasks
    cv.ax.plot([x_left, x_end], [y_sep, y_sep], color=C_INK, lw=0.55,
               linestyle=(0, (4, 3)), zorder=6)

    # Bottom task: Cube reorientation (3D scene + synchronized tactile UV)
    for i, (sim, uv) in enumerate(cube_pairs):
        x0 = x_left + i * (tile_w + gap_x)
        cv.ax.imshow(sim, extent=(x0, x0 + tile_w, y_cube_sim, y_cube_sim + sim_h),
                     interpolation="lanczos", aspect="auto", zorder=3)
        cv.ax.imshow(uv, extent=(x0, x0 + tile_w, y_cube_uv, y_cube_uv + uv_h),
                     interpolation="nearest", aspect="auto", zorder=3)

    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    _save_no_pdf(cv, OUT_STEM)
    print(f"Saved {OUT_STEM}.png and {OUT_STEM}.svg ({W:.1f}x{H:.1f} mm, ratio={W/H:.2f})")


if __name__ == "__main__":
    draw()
