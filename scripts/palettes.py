"""Centralized SCI color palettes (Xplore-LAB) and paper theme builder.

All palettes are hardcoded as plain Python lists of hex strings in `PALETTES`
so any figure script in `scripts/` can switch color schemes in one line:

    from palettes import PALETTES, get_theme
    T_COL = get_theme("xplore_015_09")   # or pass any list[str] directly

Source: https://xplore-lab.github.io/palettes/
Slot order convention for 6-color lists:
    [0] inputs / baselines   (cool secondary, e.g., sage-teal)
    [1] hero / ours          (primary cool anchor, e.g., academic cerulean)
    [2] frozen / gate        (cool slate-violet)
    [3] trainable / L0       (warm terracotta-rose)
    [4] probes / L1          (warm ochre-apricot)
    [5] dark slate / ink     (neutral dark slate for text & scaffolding)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import matplotlib.colors as mcolors
import numpy as np

# ---------------------------------------------------------------------------
# Hardcoded Xplore-LAB SCI Palettes (each entry is a list[str] of hex colors)
# ---------------------------------------------------------------------------
PALETTES: dict[str, list[str]] = {
    # ==================== 1. 顶刊经典 / CNS & Nature 系列 ====================
    # Default paper palette: Xplore-LAB 第14期「科研绘图必备的顶刊配色！」配色 09
    "xplore_015_09": [
        "#87B6A2",  # [0] Sage-Teal       (Inputs / Baselines)
        "#4191C7",  # [1] Cerulean Blue   (HERO: MANO UV / TouchDojo-0)
        "#7976A3",  # [2] Slate-Violet    (Frozen Encoders / Freeze Gate)
        "#BA5B59",  # [3] Terracotta-Rose (Trainable Decoder / L0)
        "#E39A56",  # [4] Warm Ochre      (Standard Probes / L1 & L2)
        "#4B5F66",  # [5] Deep Slate-Teal (Body text & neutral scaffolding)
    ],
    # Xplore-LAB 第5期「CNS科研配色闭眼抄！」配色 02
    "xplore_006_02": [
        "#95BAA6",  # Sage
        "#2B6688",  # Deep CNS Ocean Blue
        "#76A2BB",  # Muted Slate-Blue
        "#CB7E83",  # Dusty Rose
        "#F1A93B",  # Warm Ochre-Gold
        "#4B5F66",  # Slate Ink
    ],
    # Xplore-LAB 第1期「跟着顶刊选就对了！」多色机制图配色
    "xplore_002_mech": [
        "#9EC4BE",  # Soft Sage-Teal
        "#43978F",  # Deep Verdigris Teal
        "#5B8DB8",  # Muted Ice-Steel Blue
        "#E56F5E",  # Warm Terracotta Coral
        "#E09A62",  # Warm Apricot
        "#4B5F66",  # Slate Ink
    ],
    # Xplore-LAB 第6期「Nature文章中的缤纷nature配色！」配色 03（蓝紫陶土高对比）
    "xplore_007_03": [
        "#B5D4E9",  # Pale Sky Blue
        "#1D75B5",  # Nature Cobalt Blue
        "#6E348C",  # Deep Royal Violet
        "#ED7C72",  # Coral Red
        "#AB521C",  # Burnt Sienna
        "#3A4A58",  # Slate Ink
    ],
    # Xplore-LAB 第6期「Nature文章中的缤纷nature配色！」配色 04（深靛紫红暖金）
    "xplore_007_04": [
        "#692F7C",  # Deep Plum
        "#282A62",  # Midnight Indigo
        "#B43970",  # Berry Magenta
        "#D96558",  # Brick Coral
        "#EFA143",  # Warm Amber
        "#363B4E",  # Deep Indigo-Slate
    ],
    # Xplore-LAB 第6期「Nature文章中的缤纷nature配色！」配色 05（冰蓝砖红莫兰迪）
    "xplore_007_05": [
        "#AECDD7",  # Pale Glacial Blue
        "#619DB8",  # Steel Cerulean
        "#7A93A6",  # Muted Slate-Blue
        "#C85D4D",  # Terracotta Red
        "#E29E79",  # Warm Peach-Ochre
        "#3F5461",  # Slate Ink
    ],

    # ==================== 2. 低饱和 / 莫兰迪 / 审稿人偏爱 ====================
    # Xplore-LAB 第12期「揭秘顶刊的高级配色！」配色 06（北欧蓝灰×陶土橙）
    "xplore_013_06": [
        "#A0AFB7",  # Cool Slate Mist
        "#3E5D70",  # Deep Nordic Slate-Blue
        "#6D7E91",  # Dusty Steel-Violet
        "#E57259",  # Muted Coral-Brick
        "#E59C62",  # Warm Sand-Apricot
        "#3E5D70",  # Deep Slate Ink
    ],
    # Xplore-LAB 第12期「揭秘顶刊的高级配色！」配色 07（墨青×砖红）
    "xplore_013_07": [
        "#8FC2C7",  # Soft Aqua-Teal
        "#488B87",  # Deep Pine-Teal
        "#7B9396",  # Cool Ash-Teal
        "#BD514A",  # Muted Brick Red
        "#D6935E",  # Warm Sand-Ochre
        "#46585A",  # Dark Teal-Slate
    ],
    # Xplore-LAB 第16期「配色秘诀：善用不饱和色！」配色 06（雾蓝紫×杏粉）
    "xplore_017_06": [
        "#7BC4C5",  # Desaturated Aqua-Sage
        "#7985B3",  # Muted Periwinkle Blue
        "#9B8AB4",  # Dusty Lavender
        "#BE7A9A",  # Muted Mauve-Rose
        "#E09F67",  # Warm Soft Ochre
        "#495373",  # Deep Indigo-Slate
    ],
    # Xplore-LAB 第16期「配色秘诀：善用不饱和色！」配色 10（莫兰迪五色）
    "xplore_017_10": [
        "#A4CB9E",  # Soft Moss Green
        "#9DB4CE",  # Dusty Powder Blue
        "#B3D8D5",  # Pale Mint-Teal
        "#EDA1A4",  # Soft Dusty Rose
        "#F9C08A",  # Soft Apricot
        "#4E5D68",  # Slate Ink
    ],
    # Xplore-LAB 第8期「审稿人爱的配色这里都有！」配色 09（雾绿蓝紫粉）
    "xplore_009_09": [
        "#80BA8A",  # Muted Meadow Green
        "#6BB7CA",  # Soft Lagoon Blue
        "#C6B3D3",  # Soft Wisteria Violet
        "#ED9F9B",  # Soft Salmon Pink
        "#E4B179",  # Warm Honey-Ochre
        "#4A5C64",  # Slate Ink
    ],
    # Xplore-LAB 第8期「审稿人爱的配色这里都有！」配色 11（奶油青绿×暖杏）
    "xplore_009_11": [
        "#74B69F",  # Soft Jade-Teal
        "#6E9EC0",  # Soft Cerulean
        "#B99AB4",  # Dusty Orchid
        "#D4897B",  # Soft Terracotta
        "#EEC79F",  # Cream Apricot
        "#4A5B63",  # Slate Ink
    ],

    # ==================== 3. 复古质感 / 紫蓝韵味 / 蓝绿清新 ====================
    # Xplore-LAB 第26期「复古之美：顶刊精选配色指南」配色 07（复古七色）
    "xplore_027_07": [
        "#98CA8B",  # Vintage Sage
        "#6E86AC",  # Vintage Denim Blue
        "#AD93B8",  # Vintage Mauve
        "#B9717D",  # Vintage Rose
        "#E08E6E",  # Vintage Apricot
        "#4A5563",  # Vintage Slate
    ],
    # Xplore-LAB 第26期「复古之美：顶刊精选配色指南」配色 08（海蓝×复古红杏）
    "xplore_027_08": [
        "#9AB8C0",  # Muted Sea-Mist
        "#3288BD",  # Classic Ocean Blue
        "#7DA7BF",  # Steel Horizon
        "#D94E55",  # Vintage Crimson
        "#E8A677",  # Warm Peach-Amber
        "#3E515E",  # Deep Slate
    ],
    # Xplore-LAB 第26期「复古之美：顶刊精选配色指南」配色 09（深松石×陶红琥珀）
    "xplore_027_09": [
        "#888B7A",  # Warm Olive-Grey
        "#044F5F",  # Deep Petrol Teal
        "#5E747A",  # Slate Petrol
        "#783B36",  # Deep Terracotta Brown
        "#DF785D",  # Burnt Coral
        "#C77D1C",  # Vintage Amber
    ],
    # Xplore-LAB 第27期「听说紫色更有韵味，那么我拿出蓝色」配色 09
    "xplore_028_09": [
        "#8CBFB4",  # Pale Mint-Sage
        "#6C97BD",  # Dusty Sky-Blue
        "#9A94BC",  # Soft Periwinkle-Violet
        "#D69386",  # Dusty Peach-Rose
        "#E6B882",  # Warm Sand-Gold
        "#485666",  # Slate Ink
    ],
    # Xplore-LAB 第27期「听说紫色更有韵味，那么我拿出蓝色」配色 10（紫蓝双系）
    "xplore_028_10": [
        "#9ACCE4",  # Light Sky
        "#52A5C7",  # Clear Cerulean
        "#8B5C9E",  # Muted Royal Purple
        "#B190B8",  # Soft Amethyst
        "#D89D6A",  # Warm Companion Ochre
        "#445363",  # Slate Ink
    ],
    # Xplore-LAB 第22期「杀疯了的蓝绿配色」配色 11（清新青蓝渐层）
    "xplore_023_11": [
        "#76B5AF",  # Seafoam Teal
        "#2C67A7",  # Deep Summer Blue
        "#3B85B6",  # Bright Ocean Blue
        "#C96F63",  # Warm Coral Accent
        "#DF9E5B",  # Warm Sand Accent
        "#274B83",  # Deep Navy Ink
    ],

    # ==================== 4. 秋冬暖调 / 柱状图与分面高辨识 ====================
    # Xplore-LAB 第29期「天冷了，连我读的文献也要是暖暖的」配色 01
    "xplore_030_01": [
        "#668C7E",  # Autumn Pine Green
        "#5C7D99",  # Muted Steel Blue
        "#8D8270",  # Warm Taupe
        "#AE5254",  # Autumn Berry Red
        "#E8A566",  # Warm Pumpkin-Ochre
        "#425257",  # Deep Slate
    ],
    # Xplore-LAB 第29期「天冷了，连我读的文献也要是暖暖的」配色 13
    "xplore_030_13": [
        "#98AA67",  # Olive Moss
        "#5D7CA0",  # Dusty Slate-Blue
        "#79678C",  # Muted Plum-Violet
        "#9D377C",  # Deep Berry-Rose
        "#CE9359",  # Warm Caramel-Ochre
        "#485966",  # Slate Ink
    ],
    # Xplore-LAB 第29期「天冷了，连我读的文献也要是暖暖的」配色 14
    "xplore_030_14": [
        "#7FA7C9",  # Soft Steel Blue
        "#394693",  # Deep Academic Indigo
        "#6680B3",  # Muted Cobalt
        "#8B3539",  # Deep Wine Red
        "#B65C4B",  # Rust Terracotta
        "#47525E",  # Slate Ink
    ],
    # Xplore-LAB 第31期「科研配色里的秋冬图景」配色 06（海洋蓝绿×秋枫红金）
    "xplore_032_06": [
        "#44AB72",  # Autumn Emerald
        "#467BA2",  # Deep Steel-Blue
        "#50AFD1",  # Clear Aqua-Blue
        "#CB5765",  # Maple Rose-Red
        "#C97F5F",  # Cinnamon Terracotta
        "#3D525E",  # Deep Slate
    ],
    # Xplore-LAB 第31期「科研配色里的秋冬图景」配色 09（冰蓝三阶×暖橙酒红）
    "xplore_032_09": [
        "#6EA4C4",  # Mid Ice-Blue
        "#4A76A9",  # Classic Academic Blue
        "#7D8BA8",  # Cool Slate-Periwinkle
        "#9C1A3D",  # Deep Burgundy
        "#E17157",  # Warm Persimmon
        "#3A4C5E",  # Deep Slate
    ],
    # Xplore-LAB 第0期「8组顶刊级 SCI 科研配色」粉橙 × 蓝绿（柔和四色）
    "xplore_001_soft4": [
        "#3F9A7B",  # Soft Emerald-Teal
        "#4E8EC4",  # Academic Sky-Steel
        "#8382B0",  # Soft Slate-Indigo
        "#D87D86",  # Dusty Coral-Pink
        "#E59246",  # Soft Apricot-Orange
        "#475569",  # Neutral Slate
    ],
    # Xplore-LAB 第1期「跟着顶刊选就对了！」六色分面组图配色（柱状/折线图经典）
    "xplore_002_facet6": [
        "#8FB4A0",  # Soft Sage
        "#427AB2",  # Classic Science Blue
        "#8B89B0",  # Muted Periwinkle
        "#D96B6A",  # Soft Crimson-Rose
        "#F09148",  # Vibrant Ochre-Orange
        "#4B5A66",  # Slate Ink
    ],
    # Xplore-LAB 第31期 配色 05（Okabe-Ito 色盲友好经典科研配色）
    "xplore_032_okabe": [
        "#009C73",  # Bluish Green (CVD-safe)
        "#0072B2",  # Deep Blue (CVD-safe)
        "#6A7BA2",  # Slate Indigo
        "#D35F00",  # Vermilion (CVD-safe)
        "#E69E00",  # Orange-Gold (CVD-safe)
        "#4D5760",  # Neutral Charcoal
    ],
}

# User guidance: use a heavier existing Xplore-LAB palette from PALETTES (no invented palette)
DEFAULT_PALETTE = "xplore_032_09"


# ---------------------------------------------------------------------------
# Color math helpers (tint / shade / contrast-safe text stroke)
# ---------------------------------------------------------------------------
def mix_hex(hex_a: str, hex_b: str, weight_b: float) -> str:
    """Linearly interpolate between two hex colors in sRGB."""
    a = np.array(mcolors.to_rgb(hex_a), dtype=np.float32)
    b = np.array(mcolors.to_rgb(hex_b), dtype=np.float32)
    return mcolors.to_hex(np.clip((1.0 - weight_b) * a + weight_b * b, 0.0, 1.0))


def tint(hex_c: str, white_ratio: float = 0.88) -> str:
    """Mix a color toward pure white for pastel card fills and soft accents."""
    return mix_hex(hex_c, "#FFFFFF", white_ratio)


def shade(hex_c: str, black_ratio: float = 0.20) -> str:
    """Mix a color toward deep slate-black for crisp strokes and dark labels."""
    return mix_hex(hex_c, "#1A2429", black_ratio)


def _rel_luminance(hex_c: str) -> float:
    rgb = np.array(mcolors.to_rgb(hex_c), dtype=np.float64)
    lin = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def ensure_legible(hex_c: str, min_contrast_on_white: float = 3.4) -> str:
    """Darken a base hue just enough so strokes, badges, and headings stay legible on white."""
    cur = hex_c
    for step in range(1, 20):
        contrast = 1.05 / (_rel_luminance(cur) + 0.05)
        if contrast >= min_contrast_on_white:
            return cur
        cur = shade(hex_c, 0.04 * step)
    return cur


@dataclass(frozen=True)
class PaperTheme:
    """Complete semantic color tokens derived from a single palette list."""

    name: str
    raw: list[str]

    # Neutral ink & scaffolding
    ink: str
    slate: str
    muted: str
    rule: str
    dark_bg: str

    # Stage 1 / Baselines (slot 0)
    in_stroke: str
    in_base: str
    in_fill: str
    in_top: str
    in_bot: str
    in_soft: str

    # Hero: MANO UV / TouchDojo-0 (slot 1)
    hero: str
    hero_base: str
    hero_fill: str
    hero_top: str
    hero_bot: str
    hero_soft: str
    hero_ramp: tuple[str, str, str, str, str]

    # Frozen Encoders / Freeze Gate (slot 2)
    frozen: str
    frozen_base: str
    frozen_fill: str
    frozen_top: str
    frozen_bot: str
    frozen_soft: str
    frozen_grid: tuple[str, str, str, str]

    # Trainable Decoder / Probes & L0 (slot 3)
    warm: str
    warm_dark: str
    warm_fill: str
    warm_top: str
    warm_bot: str
    warm_soft: str

    # L1 Readability / Standard Probes (slot 4)
    l1: str
    l1_base: str
    l1_fill: str
    l1_top: str
    l1_bot: str
    l1_soft: str

    # L2 Generalization (warm gold-ochre companion to slot 4)
    l2: str
    l2_fill: str
    l2_top: str
    l2_bot: str
    l2_soft: str

    # Icons & highlights
    snow: str
    flame: str
    accent: str


def _make_gold_companion(ochre_hex: str) -> str:
    """Shift a warm apricot/ochre slightly toward muted gold-ochre for L2."""
    return ensure_legible(mix_hex(ochre_hex, "#8C6D24", 0.42), min_contrast_on_white=3.6)


# Exact hand-tuned overrides for the default paper palette (xplore_015_09)
_EXACT_PRESETS: dict[str, PaperTheme] = {
    "xplore_015_09": PaperTheme(
        name="xplore_015_09",
        raw=list(PALETTES["xplore_015_09"]),
        ink="#1E2D33",
        slate="#4B5F66",
        muted="#6C7E85",
        rule="#DCE3E6",
        dark_bg="#24333A",
        in_stroke="#568A76",
        in_base="#87B6A2",
        in_fill="#EFF6F3",
        in_top="#E8F2EE",
        in_bot="#F4F9F7",
        in_soft="#CFE1DA",
        hero="#3379AA",
        hero_base="#4191C7",
        hero_fill="#E8F2F8",
        hero_top="#E1EFF8",
        hero_bot="#EFF6FB",
        hero_soft="#C6DEEE",
        hero_ramp=("#E1EFF8", "#C6DEEE", "#99C4E1", "#65A5D0", "#3379AA"),
        frozen="#686494",
        frozen_base="#7976A3",
        frozen_fill="#EFEFF5",
        frozen_top="#EAE9F3",
        frozen_bot="#F4F4F9",
        frozen_soft="#D7D6E3",
        frozen_grid=("#FFFFFF", "#E4E3EE", "#C1BFD7", "#7976A3"),
        warm="#BA5B59",
        warm_dark="#9E4644",
        warm_fill="#F8ECEC",
        warm_top="#F5E5E5",
        warm_bot="#FBF3F3",
        warm_soft="#EACECD",
        l1="#C47A38",
        l1_base="#E39A56",
        l1_fill="#FBF3EB",
        l1_top="#F9ECDF",
        l1_bot="#FDF7F1",
        l1_soft="#F2DAC4",
        l2="#A67C32",
        l2_fill="#F9F4EA",
        l2_top="#F6EEDC",
        l2_bot="#FBF8F0",
        l2_soft="#EBDCC0",
        snow="#3379AA",
        flame="#C47A38",
        accent="#E39A56",
    ),
}


def get_theme(palette: str | Sequence[str] = DEFAULT_PALETTE) -> PaperTheme:
    """Return a PaperTheme from a palette name in PALETTES or a custom list of hex colors."""
    if isinstance(palette, str):
        if palette in _EXACT_PRESETS:
            return _EXACT_PRESETS[palette]
        if palette not in PALETTES:
            avail = ", ".join(sorted(PALETTES))
            raise KeyError(f"Unknown palette {palette!r}. Available: {avail}")
        name = palette
        cols = list(PALETTES[palette])
    else:
        name = "custom"
        cols = list(palette)
        if len(cols) < 5:
            raise ValueError("Custom palette list must contain at least 5 hex colors.")

    c_in, c_hero, c_froz, c_warm, c_l1 = cols[:5]
    c_slate = cols[5] if len(cols) >= 6 else "#4B5F66"

    in_stroke = ensure_legible(c_in, 4.3)
    hero_stroke = ensure_legible(c_hero, 4.8)
    froz_stroke = ensure_legible(c_froz, 4.8)
    warm_stroke = ensure_legible(c_warm, 4.5)
    l1_stroke = ensure_legible(c_l1, 4.2)
    l2_stroke = _make_gold_companion(c_l1)

    return PaperTheme(
        name=name,
        raw=cols,
        ink=shade(c_slate, 0.55),
        slate=ensure_legible(c_slate, 5.5),
        muted=tint(c_slate, 0.25),
        rule=tint(c_slate, 0.78),
        dark_bg=shade(c_slate, 0.48),
        in_stroke=in_stroke,
        in_base=c_in,
        in_fill=tint(c_in, 0.80),
        in_top=tint(c_in, 0.75),
        in_bot=tint(c_in, 0.86),
        in_soft=tint(c_in, 0.58),
        hero=hero_stroke,
        hero_base=c_hero,
        hero_fill=tint(c_hero, 0.81),
        hero_top=tint(c_hero, 0.75),
        hero_bot=tint(c_hero, 0.87),
        hero_soft=tint(c_hero, 0.58),
        hero_ramp=(
            tint(c_hero, 0.80),
            tint(c_hero, 0.62),
            tint(c_hero, 0.40),
            tint(c_hero, 0.18),
            hero_stroke,
        ),
        frozen=froz_stroke,
        frozen_base=c_froz,
        frozen_fill=tint(c_froz, 0.81),
        frozen_top=tint(c_froz, 0.76),
        frozen_bot=tint(c_froz, 0.87),
        frozen_soft=tint(c_froz, 0.60),
        frozen_grid=("#FFFFFF", tint(c_froz, 0.74), tint(c_froz, 0.46), c_froz),
        warm=warm_stroke,
        warm_dark=shade(warm_stroke, 0.16),
        warm_fill=tint(warm_stroke, 0.82),
        warm_top=tint(warm_stroke, 0.77),
        warm_bot=tint(warm_stroke, 0.88),
        warm_soft=tint(warm_stroke, 0.62),
        l1=l1_stroke,
        l1_base=c_l1,
        l1_fill=tint(c_l1, 0.82),
        l1_top=tint(c_l1, 0.77),
        l1_bot=tint(c_l1, 0.88),
        l1_soft=tint(c_l1, 0.62),
        l2=l2_stroke,
        l2_fill=tint(l2_stroke, 0.83),
        l2_top=tint(l2_stroke, 0.78),
        l2_bot=tint(l2_stroke, 0.89),
        l2_soft=tint(l2_stroke, 0.64),
        snow=hero_stroke,
        flame=l1_stroke,
        accent=c_l1,
    )


# ---------------------------------------------------------------------------
# Unified Typography (Comic Sans MS in assets/shared/fonts/ + 3-tier size scale)
# ---------------------------------------------------------------------------
FONT_FAMILY = "Comic Sans MS"
# Figures 1 and 2 share light route fills and darker rounded outlines.
PANEL_BLUE = "#E7F2FD"
PANEL_GREEN = "#E7F4EC"
EDGE_BLUE = "#5286B4"
EDGE_GREEN = "#438C70"
PANEL_LW = 0.60

SZ_HEAD = 7.2
SZ_BODY = 6.3
SZ_SUB = 5.8


def setup_unified_font(font_dir: str | None = None) -> str:
    """Register unified Comic Sans MS fonts from assets/shared/fonts/ in Matplotlib."""
    import glob
    import os
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    if font_dir is None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        font_dir = os.path.join(repo_root, "assets", "shared", "fonts")
    for p in sorted(glob.glob(os.path.join(font_dir, "Comic*.TTF"))):
        fm.fontManager.addfont(p)
    # Use Comic Sans MS across figures, reserving fallback for missing symbols.
    fm.findfont(FONT_FAMILY, fallback_to_default=False)
    plt.rcParams["font.serif"] = [FONT_FAMILY]
    plt.rcParams["font.family"] = [FONT_FAMILY, "DejaVu Sans"]
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT_FAMILY,
                         "mathtext.it": FONT_FAMILY, "mathtext.bf": FONT_FAMILY + ":bold",
                         "mathtext.cal": FONT_FAMILY, "mathtext.fallback": "stix"})
    return FONT_FAMILY


if __name__ == "__main__":
    print(f"Available palettes ({len(PALETTES)}):")
    for k, v in PALETTES.items():
        mark = " *" if k == DEFAULT_PALETTE else ""
        print(f"  {k:18s}{mark}: {v}")
