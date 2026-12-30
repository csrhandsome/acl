"""TouchDojo overview v6. Run from the paper root."""
import gen_fig2 as pipeline
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib import colormaps
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

from palettes import PANEL_BLUE, PANEL_GREEN, EDGE_BLUE, EDGE_GREEN, PANEL_LW
from gen_fig1 import (
    Canvas,
    setup_unified_font,
    SZ_HEAD,
    SZ_BODY,
    SZ_SUB,
    place_rgba_image,
    C_HERO as blue,
    C_INK as ink,
    C_SLATE as slate,
)
from gen_fig7_gripper_retarget import _place_centered


# Exact 1:1 ACL \textwidth (160 mm) x 74 mm (~2.16:1, ~1.49x taller than v4 on paper)
W, H = 160.0, 74.0
cv = Canvas(W, H, family='serif', size=SZ_BODY)
setup_unified_font()

BASE = 5.5
lw = 0.50

# Palette: middle = blue, right = soft light green; encoder=navy, decoder=orange
navy = '#315B7A'
teal = '#327769'
orange = '#B65A2A'
# Match Figure 2's stronger blue and green rounded borders.
MID_BG = PANEL_BLUE
MID_EDGE = EDGE_BLUE
RIGHT_TOP_BG = RIGHT_BOT_BG = PANEL_GREEN
RIGHT_EDGE = EDGE_GREEN


def label(x, y, s, size=SZ_BODY, c=ink, b=True, ha='center'):
    cv.text(x, y + BASE, s, size=size, color=c, weight='bold' if b else 'normal', ha=ha)


def arrow(x, y, end, c=slate, lw_a=0.70, head=1.15):
    cv.arrow([(x, y + BASE), (end, y + BASE)], color=c, lw=lw_a, head=head)


def rect(x, y, w, h, fc, ec='none', lw_r=0.45, z=1):
    cv.ax.add_patch(Rectangle((x, y + BASE), w, h, fc=fc, ec=ec, lw=lw_r, zorder=z))


def rbox(x, y, w, h, fc, ec='none', lw_r=PANEL_LW, r=2.0, z=1):
    # User feedback (Dec 2026): slightly round corners of the middle and right boxes.
    cv.ax.add_patch(
        FancyBboxPatch(
            (x, y + BASE), w, h,
            boxstyle=f'round,pad=0.0,rounding_size={r}',
            fc=fc, ec=ec, lw=lw_r, zorder=z,
        )
    )


def wire(points, c=slate, dash=False):
    cv.arrow([(x, y + BASE) for x, y in points], color=c, lw=0.52, head=0.88, dashed=dash, radius=0.45)


def poly(points, fill, edge='none', z=5, lw_p=0.50):
    cv.ax.add_patch(Polygon([(x, y + BASE) for x, y in points], fc=fill, ec=edge, lw=lw_p, zorder=z))


def dot(x, y, r, c):
    cv.ax.add_patch(Circle((x, y + BASE), r, fc=c, ec='none', zorder=8))


# Column titles at bottom (same reading order & naming as v4; right renamed per Dec 2026 feedback)
for x, title in [
    (35.0, 'MorphRetarget'),
    (90.2, 'Unified 2D force dataset'),
    (135.0, 'Encoder & frozen benchmark'),
]:
    label(x, -2.8, title, SZ_HEAD)

# Transpose the four pipeline stages into a vertical strip in place of the
# turntable. Keep the hand and gripper examples upright and parallel.
rows = [
    ('Input Prep', pipeline.draw_route_a_col1_prep, pipeline.draw_route_b_col1_prep),
    ('MANO Align', pipeline.draw_route_a_col2_align, pipeline.draw_route_b_col2_align),
    ('Surface Project', pipeline.draw_route_a_col3_proj, pipeline.draw_route_b_col3_proj),
    ('UV Export', pipeline.draw_route_a_col4_export, pipeline.draw_route_b_col4_export),
]
for x, title, bg, edge, color in [
    (33, 'Hands', PANEL_BLUE, EDGE_BLUE, navy),
    (57.9, 'Grippers', PANEL_GREEN, EDGE_GREEN, teal),
]:
    rbox(x-12, 0.5, 24, 63, bg, edge)
    label(x, 60.9, title, SZ_HEAD, color)
    for y in (44.4, 29.6, 14.8):
        cv.line([(x-10.8, y+BASE), (x+10.8, y+BASE)], color=edge, lw=0.4)
for i, (title, hand, grip) in enumerate(rows):
    y = 51.8 - 14.8*i
    rbox(0.3, y-4.3, 19.5, 8.6, '#EFF4F9', EDGE_BLUE, lw_r=0.5, r=1.2)
    label(10, y+1.85, str(i+1), SZ_HEAD, navy)
    label(10, y-1.55, title, SZ_SUB, navy)
    if i < 3:
        wire([(10, y-4.6), (10, y-10.1)], navy)
    hand(cv, 33, y+BASE)
    grip(cv, 57.9, y+BASE)
arrow(70.2, 7.4, 72.9, head=1.2)
# ---------------------------------------------------------------------------
# Middle Column: Unified 2D force dataset (BLUE background per user feedback)
# ---------------------------------------------------------------------------
MID_X, MID_W = 73.2, 34.0
MID_CX = MID_X + MID_W / 2.0  # 90.2
rbox(MID_X, 0.5, MID_W, 63.0, MID_BG, ec=MID_EDGE, lw_r=PANEL_LW, r=2.0, z=1)

hand_src = [('SharpaDex', 32396172), ('T-Rex', 5473459), ('RoCo Assembly', 11482834),
            ('Origami', 10950437), ('FTP-1', 7901007)]
grip_src = [('TacVerse', 39977972)]
total = sum(n for _, n in hand_src + grip_src)
assert total == 108181881

# Rebalanced vertical layout after removing "Fixed scale · validity mask" (Dec 2026).
label(MID_CX, 58.6, f'{total / 1e6:.1f}M frames', SZ_HEAD)
label(MID_CX, 54.4, '6 manipulation sources', SZ_SUB, slate, False)

# User feedback (Dec 2026): rounded stacked bar with inline white percentages and
# matching duotone robot hardware icons (Sharpa dexterous hand + Robotiq gripper).
bar_x, bar_w, bar_y, bar_h = MID_CX - 15.4, 30.8, 46.8, 4.2
bar_edge = '#2E4F61'
pill = FancyBboxPatch(
    (bar_x, bar_y + BASE), bar_w, bar_h,
    boxstyle='round,pad=0.0,rounding_size=1.40',
    fc='none', ec='none', zorder=3,
)
cv.ax.add_patch(pill)

hand_count = sum(n for _, n in hand_src)
grip_count = sum(n for _, n in grip_src)
w_hand = bar_w * hand_count / total
w_grip = bar_w * grip_count / total
pct_hand = round(100 * hand_count / total)
pct_grip = round(100 * grip_count / total)
assert pct_hand + pct_grip == 100
assert abs((w_hand + w_grip) - bar_w) < 1e-6

seg_hand = Rectangle((bar_x, bar_y + BASE), w_hand, bar_h, fc='#5E90BA', ec='none', zorder=3)
seg_grip = Rectangle((bar_x + w_hand, bar_y + BASE), w_grip, bar_h, fc='#6CB499', ec='none', zorder=3)
seg_hand.set_clip_path(pill)
seg_grip.set_clip_path(pill)
cv.ax.add_patch(seg_hand)
cv.ax.add_patch(seg_grip)

seam = cv.ax.plot([bar_x + w_hand, bar_x + w_hand], [bar_y + BASE, bar_y + BASE + bar_h],
                  color=bar_edge, lw=0.52, zorder=4)[0]
seam.set_clip_path(pill)
cv.ax.add_patch(FancyBboxPatch(
    (bar_x, bar_y + BASE), bar_w, bar_h,
    boxstyle='round,pad=0.0,rounding_size=1.40',
    fc='none', ec=bar_edge, lw=0.52, zorder=5,
))

label(bar_x + w_hand / 2.0, bar_y + bar_h / 2.0, f'{pct_hand}%', SZ_SUB, 'white', True)
label(bar_x + w_hand + w_grip / 2.0, bar_y + bar_h / 2.0, f'{pct_grip}%', SZ_SUB, 'white', True)

# Two side-by-side summary items: duotone Sharpa dexterous hand + Robotiq gripper icons
# Retain the v5 icon spacing (Hands/68.2M=8.29 mm, Grippers=10.86 mm)
# for balanced icon-to-text (0.70 mm), mid (1.55 mm), and outer box (1.20 mm) margins.
row_cy = 40.4
for icon_path, icon_cx, icon_w, icon_h, text_cx, name, count in [
    ('assets/fig1/v5_icons/icon_dex_hand.png', 76.73, 4.65, 6.73, 83.90, 'Hands', hand_count),
    ('assets/fig1/v5_icons/icon_gripper.png', 92.02, 4.85, 5.50, 100.57, 'Grippers', grip_count),
]:
    icon_im = np.asarray(Image.open(icon_path).convert('RGBA'))
    _place_centered(cv, icon_im, icon_cx, row_cy + BASE, icon_w, icon_h, 6)
    label(text_cx, row_cy + 1.5, name, SZ_BODY, ink, True)
    label(text_cx, row_cy - 1.9, f'({count / 1e6:.1f}M)', SZ_SUB, slate, False)

cv.arrow([(MID_CX, 34.8 + BASE), (MID_CX, 29.8 + BASE)], color=slate, lw=0.60, head=1.0)
label(MID_CX, 26.8, 'MANO UV · 128 × 256', SZ_BODY)

label(MID_CX - 7.7, 21.6, 'Heatmap', SZ_SUB, ink)
label(MID_CX + 7.7, 21.6, 'Actual UV', SZ_SUB, blue, False)

# Same actual input twice: frame-relative inferno heatmap (left) vs unmodified RGB (right).
with Image.open('assets/fig1/_mano_uv_atlas.png') as atlas:
    raw = np.asarray(atlas.convert('RGB'))[:, atlas.width // 2:]
level = raw @ np.array([0.2126, 0.7152, 0.0722])
heat = colormaps['inferno'](level / level.max(), bytes=True)[:, :, :3]
pair = np.concatenate((heat, raw), axis=1)
assert np.array_equal(pair[:, raw.shape[1]:], raw)

# Aligned width with the pill bar above (30.8 mm) and rebalanced bottom margin (3.2 mm).
uv_w, uv_h = 30.8, 15.4  # exact 2:1 for concatenated 128x128 pair
uv_y0 = 3.7
cv.ax.imshow(pair, extent=(MID_CX - uv_w / 2, MID_CX + uv_w / 2, BASE + uv_y0, BASE + uv_y0 + uv_h),
             origin='upper', interpolation='lanczos', zorder=8)
cv.ax.add_patch(Rectangle((MID_CX - uv_w / 2, BASE + uv_y0), uv_w, uv_h,
                          fc='none', ec='#427599', lw=0.45, zorder=9))
cv.ax.plot([MID_CX, MID_CX], [BASE + uv_y0, BASE + uv_y0 + uv_h],
           color='white', lw=lw, ls='--', zorder=10)

arrow(107.4, 46.2, 110.2, head=1.15)

# ---------------------------------------------------------------------------
# Right Column: Encoder & frozen benchmark (LIGHT GREEN per user feedback)
# ---------------------------------------------------------------------------
R_X, R_W = 110.5, 49.0  # 110.5 .. 159.5
R_CX = R_X + R_W / 2.0  # 135.0
rbox(R_X, 29.0, R_W, 34.5, RIGHT_TOP_BG, ec=RIGHT_EDGE, lw_r=PANEL_LW, r=2.0, z=1)
rbox(R_X, 0.5, R_W, 24.5, RIGHT_BOT_BG, ec=RIGHT_EDGE, lw_r=PANEL_LW, r=2.0, z=1)

# User feedback (Dec 2026): left-align "TouchDojo-0" at top-left inside box.
label(R_X + 1.6, 60.8, 'TouchDojo-0', SZ_BODY, navy, ha='left')


def stack(x, y, h, dec=False):
    face, side, top, edge = (
        ('#F6BB90', '#DE8957', '#FFE5C8', '#AA5C34')
        if dec
        else ('#9AC8ED', '#6598C2', '#DEEFFB', navy)
    )
    for i in range(3):
        size = h * (0.56 + 0.22 * i if dec else 1.0 - 0.22 * i)
        a = x + i * h * 0.29
        b = y - size * 0.58
        w = h * 0.14
        d = size * 0.22
        poly([(a, b), (a + w, b), (a + w, b + size), (a, b + size)], side, edge)
        poly([(a + w, b), (a + w + d, b + d), (a + w + d, b + d + size), (a + w, b + size)], face, edge)
        poly([(a, b + size), (a + d, b + size + d), (a + w + d, b + size + d), (a + w, b + size)], top, edge)


# Matched FTP-1 validation frame & native reconstruction (episode 1147)
def uv_tile(name, x, y, w):
    a = np.asarray(Image.open('assets/fig4/tiles/B_FTP1/' + name + '.png').convert('RGB'))
    cv.ax.imshow(
        a,
        extent=(x, x + w, y + BASE - w / 2, y + BASE + w / 2),
        origin='upper',
        zorder=9,
        transform=Affine2D().translate(-x, 0).skew_deg(0, 12).translate(x, 0) + cv.ax.transData,
    )


YM = 45.2
# Input skewed stack (128^2): match backing plate slope to skew_deg(0, 12)
tan12 = np.tan(np.deg2rad(12.0))
in_w = 5.1
in_h = in_w
in_y0 = (YM - 0.55) - in_h / 2
for x_t in [111.7, 112.4, 113.1]:
    dy_s = in_w * tan12
    poly([(x_t, in_y0), (x_t + in_w, in_y0 + dy_s),
          (x_t + in_w, in_y0 + in_h + dy_s), (x_t, in_y0 + in_h)],
         '#233345', 'white', lw_p=0.40)
uv_tile('gt', 113.8, YM - 0.55, in_w)
label(115.6, YM + 6.4, '128²', SZ_SUB)
label(116.2, YM - 6.2, '1 or 16', SZ_SUB, slate, False)
label(116.2, YM - 9.2, 'frames', SZ_SUB, slate, False)

arrow(119.3, YM, 121.3, head=0.95)
stack(121.7, YM, 7.6, dec=False)
label(125.4, YM + 6.9, 'Encoder', SZ_SUB, navy)

# Training-only InfoNCE projection branch above Encoder
wire([(124.8, YM + 9.0), (124.8, 56.6), (128.0, 56.6)], navy)
for j, n in enumerate([3, 2, 1]):
    for k in range(n):
        dot(128.8 + 1.3 * j, 56.6 + (k - (n - 1) / 2) * 0.98, 0.40, navy)
arrow(132.5, 56.6, 134.8, head=0.90)
label(140.8, 56.6, 'InfoNCE', SZ_SUB, navy)

arrow(128.7, YM, 131.1, head=0.95)
# Projected feature cube (16^2 x C, 256 tokens) with visible right + top isometric faces
CX0, CY0, CSIZE = 131.6, YM - 3.3, 6.0
DX, DY = 1.9, 1.6
poly([(CX0 + CSIZE, CY0), (CX0 + CSIZE + DX, CY0 + DY),
      (CX0 + CSIZE + DX, CY0 + DY + CSIZE), (CX0 + CSIZE, CY0 + CSIZE)], '#658FA7', navy)
poly([(CX0, CY0 + CSIZE), (CX0 + DX, CY0 + DY + CSIZE),
      (CX0 + DX + CSIZE, CY0 + DY + CSIZE), (CX0 + CSIZE, CY0 + CSIZE)], '#BCDDE9', navy)
cell = CSIZE / 4.0
for k in range(4):
    for l_idx in range(4):
        cv.ax.add_patch(
            Rectangle(
                (CX0 + cell * k, BASE + CY0 + cell * l_idx),
                cell, cell,
                fc=['#71ABCB', '#AFDBD2', '#D6EAF5', '#85C1B7'][(k + 2 * l_idx) % 4],
                ec=navy, lw=0.35, zorder=6,
            )
        )
label(CX0 + CSIZE / 2 + 0.6, YM + 6.9, '16² × C', SZ_SUB)
label(CX0 + CSIZE / 2, YM - 5.9, '256 tokens', SZ_SUB, navy)

arrow(CX0 + CSIZE + 2.3, YM, 141.9, head=0.95)
stack(142.3, YM, 7.4, dec=True)
label(146.1, YM + 6.9, 'Decoder', SZ_SUB, orange)
arrow(149.7, YM, 152.0, head=0.95)
uv_tile('hyx_cnn_xl', 152.6, YM - 0.55, 6.1)
label(155.3, YM + 6.4, '128²', SZ_SUB)

# Temporal-only signed frame-difference head (dashed)
wire([(CX0 + CSIZE + 1.2, YM - 2.3), (141.4, YM - 4.3), (141.4, 34.4), (143.0, 34.4)], orange, True)
stack(143.4, 34.4, 4.0, dec=True)
label(153.2, 35.8, 'Δ frame', SZ_SUB, orange)
label(153.2, 32.5, '16 frames', SZ_SUB, slate, False)

# Frozen probing drop arrow directly from 256 tokens into lower green card
wire([(CX0 + CSIZE / 2, YM - 7.6), (CX0 + CSIZE / 2, 25.3)], navy)
label(CX0 + CSIZE / 2 + 1.4, 27.0, 'Frozen probing', SZ_BODY, navy, ha='left')

# Lower light-green card: three probe families (Spatial, Physical, Predictive).
# User feedback (Dec 2026): removed bottom sub-labels ("Contact area", "Normal force",
# "Future contact") and shifted/enlarged icons to center cleanly in the card.
probe_xs = [118.7, 135.0, 151.3]
for x_p, title_p in zip(probe_xs, ['Spatial', 'Physical', 'Predictive']):
    label(x_p, 21.3, title_p, SZ_BODY)

for x_div in [126.85, 143.15]:
    cv.line([(x_div, BASE + 2.8), (x_div, BASE + 22.6)], color='#BEDCC8', lw=0.55)

# Spatial icon: MANO hand with fingertip-only softly edged orange contact pads
hand_w = 14.0
hand_scale = hand_w / 12.0
hand_cy = 10.6
place_rgba_image(cv, 'assets/fig2/_mano_3d_clean.png', 118.7, BASE + hand_cy, hand_w)
for u_p, v_p, w_p, h_p, ang, strength in [
    (0.19, 0.225, 0.88, 1.62, 10, 0.76),
    (0.346, 0.132, 1.05, 1.90, 4, 0.95),
    (0.552, 0.17, 0.78, 1.32, -6, 0.55),
    (0.865, 0.67, 1.10, 1.84, -44, 0.87),
]:
    for scale in np.linspace(1.0, 0.54, 8):
        cv.ax.add_patch(
            Ellipse(
                (118.7 - hand_w / 2 + hand_w * u_p, BASE + hand_cy + hand_w * 0.505 - hand_w * 1.01 * v_p),
                w_p * hand_scale * scale, h_p * hand_scale * scale, angle=ang,
                fc='#FF974B', ec='none', alpha=0.28 * strength, zorder=10,
            )
        )

# Physical: the finger pad indents the gel, with the nail facing up.
def _pt(x, y):
    return (135.0 + (x - 135.0) * 1.10, 10.6 + (y - 12.5) * 1.10)

# Preserve the Blender contact geometry and transparent sensor edges.
with Image.open("assets/fig1/physical_sensor.png") as sensor:
    cv.ax.imshow(np.asarray(sensor), extent=(127.2, 142.8, BASE+2.3, BASE+17.9),
                 interpolation="bilinear", zorder=6)
poly([_pt(x, y) for x, y in [
    (130.5, 17.6), (131.6, 17.6), (131.6, 13.6), (132.6, 13.6),
    (131.05, 11.55), (129.5, 13.6), (130.5, 13.6),
]], '#CC5427', z=9)
fx, fy = _pt(129.1, 16.5)
label(fx, fy, 'F', SZ_BODY, orange)

# Predictive icon: solid past curve up to t, dashed orange forecast over [t, t+k]
pred_y0, pred_h = 4.2, 13.0
def _py(y):
    return pred_y0 + (y - 6.8) / 11.4 * pred_h

rect(151.0, pred_y0, 7.0, pred_h, '#FCE6D8', z=2)
cv.line([(144.8, BASE + pred_y0 + pred_h), (144.8, BASE + pred_y0), (158.1, BASE + pred_y0)], color=slate, lw=0.55, radius=0)
cv.line([(151.0, BASE + pred_y0), (151.0, BASE + pred_y0 + pred_h)], color=slate, lw=0.50, dashed=True)
cv.ax.plot([145.1, 146.7, 148.5, 149.6, 151.0],
           BASE + np.array([_py(y) for y in [7.9, 8.6, 7.85, 7.9, 8.9]]), color=navy, lw=0.95, zorder=6)
cv.ax.plot([151.0, 152.5, 154.2, 155.6, 157.8],
           BASE + np.array([_py(y) for y in [8.9, 10.1, 13.8, 12.6, 12.0]]), color=orange, lw=0.95, ls=(0, (2, 1)), zorder=6)
dot(151.0, _py(8.9), 0.48, navy)
label(147.9, _py(16.4), 'Past', SZ_SUB, navy, False)
label(154.5, _py(16.5), 't + k', SZ_SUB, orange)

overlaps = cv.overlaps()
text_ov = cv.text_overlaps()
crossings = cv.wire_crossings()
print(f"Audits -> overlaps: {len(overlaps)}, text_overlaps: {len(text_ov)}, wire_crossings: {len(crossings)}")
if overlaps:
    print("  overlaps:", overlaps)
if text_ov:
    print("  text_overlaps:", text_ov)
if crossings:
    print("  wire_crossings:", crossings)
assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()

out_stem = Path('img/fig1_overview_v6')
cv.save(str(out_stem), formats=('svg', 'png'))
print(f"Saved: {out_stem}.png, {out_stem}.svg")
