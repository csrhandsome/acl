"""Single-column Figure 5, using the original reconstruction tiles."""
import json
import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
import numpy as np
from PIL import Image
from palettes import SZ_HEAD, SZ_BODY, SZ_SUB, setup_unified_font

sys.path.append(str(Path.home() / ".gemini/config/skills/cs-paper-figure/scripts"))
from paperkit import Canvas

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/fig4"  # Original export predates paper renumbering.


def draw():
    # Fit four columns by three rows in one column, with XL beside the target.
    # Use two aligned lines per column to keep the full names legible at bold body size.
    cols = [
        ("gt", "Ground\nTruth"),
        ("hyx_cnn_xl", "TouchDojo-\n0-XL"),
        ("sharpa_cnn_large", "SharpaWave\n(Large)"),
        ("hyx_vit_m", "Spatial\nViT-M"),
    ]
    rows = ["A_SharpaDex", "B_FTP1", "C_TacVerse"]
    peaks = {(e["sample"], Path(e["file"]).stem): e["max"]
             for e in json.loads((SOURCE / "manifest.json").read_text())["entries"]
             if e["group"] == "group1_l0_qual"}
    cv = Canvas(77, 56, family="serif", size=SZ_BODY)
    setup_unified_font()
    # The shared helper currently selects Comic Sans. Use the paper's serif fonts here.
    for font in (ROOT / "assets/shared/fonts").glob("DejaVuSerif*.ttf"):
        font_manager.fontManager.addfont(str(font))
    mpl.rcParams["font.family"] = ["DejaVu Serif"]
    mpl.rcParams["font.serif"] = ["DejaVu Serif"]
    # Widen the square maps within the caption margins without shrinking labels.
    tile = 15.8
    for col, (key, title) in enumerate(cols):
        x = 2.85 + col * 16.55
        for line, label in enumerate(title.splitlines()):
            cv.text(x + tile / 2, 53.9 - 2.65 * line, label, size=SZ_BODY,
                    weight="bold", ha="center", va="baseline")
        for row, sample in enumerate(rows):
            y = 33.5 - row * 16.55
            pixels = np.asarray(Image.open(SOURCE / "tiles" / sample / (key + ".png")))
            cv.ax.imshow(pixels, extent=(x, x + tile, y, y + tile), interpolation="nearest")
            if col == 0:
                cv.text(1.13, y + tile / 2, sample.split("_")[1], size=SZ_BODY, rotation=90, weight="bold")
                cv.ax.imshow(np.linspace(1, 0, 256)[:, None], cmap="inferno", origin="upper",
                             extent=(69.0, 70.55, y, y + tile), aspect="auto")
                for dy, value, va in [(tile, f"{peaks[sample, key]:.2f}", "top"), (0, "0", "bottom")]:
                    cv.text(72.25, y + dy, value, va=va, ha="left", size=SZ_SUB)
    cv.ax.set_xlim(0, 77)
    cv.ax.set_ylim(0, 56)
    print(cv.text_overlaps())
    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    cv.save(str(ROOT / "img/fig5_reconstruction_v4"), formats=("png", "svg"))


if __name__ == "__main__":
    draw()
