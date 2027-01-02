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
    # Archive the three-column alternative outside img. Keep only the requested three columns and all three datasets at column width.
    cols = [("gt", "Ground Truth"), ("sharpa_cnn_large", "SharpaWave"), ("hyx_vit_m", "ViT-M")]
    rows = ["A_SharpaDex", "B_FTP1", "C_TacVerse"]
    peaks = {(e["sample"], Path(e["file"]).stem): e["max"]
             for e in json.loads((SOURCE / "manifest.json").read_text())["entries"]
             if e["group"] == "group1_l0_qual"}
    cv = Canvas(77, 55, family="serif", size=SZ_BODY)
    setup_unified_font()
    # The shared helper currently selects Comic Sans. Use the paper's serif fonts here.
    for font in (ROOT / "assets/shared/fonts").glob("DejaVuSerif*.ttf"):
        font_manager.fontManager.addfont(str(font))
    mpl.rcParams["font.family"] = ["DejaVu Serif"]
    mpl.rcParams["font.serif"] = ["DejaVu Serif"]
    tile = 15.8
    for col, (key, title) in enumerate(cols):
        x = 15.1 + col * 18.1
        cv.text(x + tile / 2 - (1.5 if col == 0 else 0), 52.9, title, size=SZ_HEAD, weight="bold")
        for row, sample in enumerate(rows):
            y = 34.4 - row * 17
            pixels = np.asarray(Image.open(SOURCE / "tiles" / sample / (key + ".png")))
            cv.ax.imshow(pixels, extent=(x, x + tile, y, y + tile), interpolation="nearest")
            if col == 0:
                cv.text(13.4, y + tile / 2, sample.split("_")[1], size=SZ_BODY, ha="right", weight="bold")
                cv.ax.imshow(np.linspace(1, 0, 256)[:, None], cmap="inferno", origin="upper",
                             extent=(68, 69.7, y, y + tile), aspect="auto")
                for dy, value, va in [(tile, f"{peaks[sample, key]:.2f}", "top"), (0, "0", "bottom")]:
                    cv.text(70.5, y + dy, value, va=va, ha="left", size=SZ_SUB)
    cv.ax.set_xlim(0, 77)
    cv.ax.set_ylim(0, 55)
    print(cv.text_overlaps())
    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    cv.save(str(ROOT / "assets/fig5/fig5_reconstruction_v3"), formats=("png", "svg"))


if __name__ == "__main__":
    draw()
