"""TouchDojo overview v7. Run from the paper root."""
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
# Keep the shared Comic Sans MS typeface and existing panel spacing.
setup_unified_font()

BASE = 5.5
lw = 0.50


# Repeat the two route colors in the frame shares on a neutral black-framed card.
navy, teal = '#315B7A', '#276E59'
MID_BG, MID_EDGE = '#F4F4F4', '#111111'
# Use two violet tints to distinguish architecture from the three frozen probes.
RIGHT_TOP_BG, RIGHT_BOT_BG = '#E8DFF6', '#F6F2FC'
RIGHT_EDGE, violet, orange = '#8969B0', '#593788', '#A04C22'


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


# Keep the three v6 columns. Give the horizontal routes 81.6 mm by
# stacking the two source counts inside a narrower dataset column.
for x,title in [(41,'MorphRetarget'), (96,'Unified dataset'), (135,'Encoder & frozen benchmark')]:
    label(x,-2.8,title,SZ_HEAD)

# Scale only the 3D examples and their local geometry, keeping text at print size.
def example(draw, x, y):
    from matplotlib.patches import Patch
    before = set(cv.ax.get_children())
    # Reserve a separate line for z, s, R, t so neither hand covers the label.
    if draw is pipeline.draw_route_a_col2_align:
        y -= .55
        draw(cv, x, y, show_parameters=False)
    else:
        draw(cv, x, y)
    transform = Affine2D().translate(-x,-y).scale(.77).translate(x,y)
    for artist in set(cv.ax.get_children()) - before:
        old = artist.get_data_transform() if isinstance(artist,Patch) else artist.get_transform()
        artist.set_transform(transform + old)
    if draw is pipeline.draw_route_a_col2_align:
        cv.text(x, y + 5.95, "z, s, R, t", size=SZ_SUB, color=pipeline.C_HERO)

centers = [11,31,51,71]
stages = ['Input Prep', 'MANO Align', 'Projection', 'UV Export']
for i,(x,title) in enumerate(zip(centers,stages)):
    rbox(x-9.3,58.6,18.6,5,'#E7EFF6',EDGE_BLUE,lw_r=.5,r=1.1)
    label(x,61.1,title,SZ_BODY,navy)
    if i < 3:
        arrow(x+9.4,61.1,x+10.6,navy,head=.65)

# Keep labels clear of the route borders at the shared print size.
hands = [
    ('Kinematics','Wrist frame',pipeline.draw_route_a_col1_prep),
    ('Pose Fitting','Bone directions',pipeline.draw_route_a_col2_align),
    ('Fingertip Map','Sensor frame',pipeline.draw_route_a_col3_proj),
    ('Quantization','128² · 8-bit',pipeline.draw_route_a_col4_export),
]
grippers = [
    ('Depth Maps','Depth values',pipeline.draw_route_b_col1_prep),
    ('Static MANO','Thumb & index',pipeline.draw_route_b_col2_align),
    ('Barycentric','Valid texels',pipeline.draw_route_b_col3_proj),
    ('Quantization','128² · 8-bit',pipeline.draw_route_b_col4_export),
]
for y, route, color, bg, edge, steps in [
    (29.2,'A · Articulated hands',navy,PANEL_BLUE,EDGE_BLUE,hands),
    (.5,'B · Parallel grippers',teal,PANEL_GREEN,EDGE_GREEN,grippers),
]:
    rbox(.3,y,81.4,27,bg,edge)
    label(2.3,y+24.5,route,SZ_HEAD,color,ha='left')
    # User request (Dec 2026): omit "Per-frame fitting" and "Static fitting" labels from Figure 2.
    for i,(x,(title,note,draw)) in enumerate(zip(centers,steps)):
        rbox(x-9.15,y+1.45,18.3,20.6,'white',edge,lw_r=.4,r=1.2)
        label(x,y+19.55,title,SZ_SUB,color)
        example(draw,x,BASE+y+11.55)
        label(x,y+3.75,note,SZ_SUB,ink,False)
        if i < 3:
            arrow(x+9.2,y+11.55,x+10.8,color,head=.78)

    # Each route gets a matching straight arrow aligned with its UV export.
    arrow(81.9, y + 11.55, 84.3, color, head=1.15)

MID_X, MID_W, MID_CX = 84.5, 23, 96
rbox(MID_X,.5,MID_W,63,MID_BG,MID_EDGE)
hand_src = [('SharpaDex', 32396172), ('T-Rex', 5473459), ('RoCo Assembly', 11482834),
            ('Origami', 10950437), ('FTP-1', 7901007)]
grip_src = [('TacVerse', 39977972)]
total = sum(n for _, n in hand_src + grip_src)
assert total == 108181881

# Rebalanced vertical layout after removing "Fixed scale · validity mask" (Dec 2026).
label(MID_CX, 58.6, f'{total / 1e6:.1f}M frames', SZ_HEAD)
label(MID_CX, 54.4, '6 sources', SZ_SUB, slate, False)

# User feedback (Dec 2026): rounded stacked bar with inline white percentages and
# matching duotone robot hardware icons (Sharpa dexterous hand + Robotiq gripper).
bar_x, bar_w, bar_y, bar_h = MID_CX - 10, 20, 46.8, 4.2
bar_edge = MID_EDGE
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

seg_hand = Rectangle((bar_x, bar_y + BASE), w_hand, bar_h, fc=navy, ec='none', zorder=3)
seg_grip = Rectangle((bar_x + w_hand, bar_y + BASE), w_grip, bar_h, fc=teal, ec='none', zorder=3)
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


for y,icon,name,count in [(40.4,'dex_hand','Hands',hand_count),(31.6,'gripper','Grippers',grip_count)]:
    im = np.asarray(Image.open(f'assets/fig1/v5_icons/icon_{icon}.png').convert('RGBA'))
    _place_centered(cv,im,89.8,y+BASE,5.5,7,6)
    label(99.1,y+1.6,name,SZ_BODY,navy if icon == "dex_hand" else teal)
    label(99.1,y-1.6,f'{count/1e6:.1f}M',SZ_SUB,slate,False)
wire([(96,27.2),(96,24.3)])
label(96,21.8,'MANO UV',SZ_BODY)
label(96,18.6,'128 × 256',SZ_SUB,slate,False)
label(90.9,15.4,'Heatmap',SZ_SUB,ink,False)
label(101.1,15.4,'Raw UV',SZ_SUB,ink,False)
# Same actual input twice: frame-relative inferno heatmap (left) vs unmodified RGB (right).
with Image.open('assets/fig1/_mano_uv_atlas.png') as atlas:
    raw = np.asarray(atlas.convert('RGB'))[:, atlas.width // 2:]
level = raw @ np.array([0.2126, 0.7152, 0.0722])
heat = colormaps['inferno'](level / level.max(), bytes=True)[:, :, :3]
pair = np.concatenate((heat, raw), axis=1)
assert np.array_equal(pair[:, raw.shape[1]:], raw)

uv_w, uv_h, uv_y0 = 20.4, 10.2, 3.1
cv.ax.imshow(pair, extent=(MID_CX - uv_w / 2, MID_CX + uv_w / 2, BASE + uv_y0, BASE + uv_y0 + uv_h),
             origin='upper', interpolation='lanczos', zorder=8)
cv.ax.add_patch(Rectangle((MID_CX - uv_w / 2, BASE + uv_y0), uv_w, uv_h,
                          fc='none', ec=MID_EDGE, lw=0.45, zorder=9))
cv.ax.plot([MID_CX, MID_CX], [BASE + uv_y0, BASE + uv_y0 + uv_h],
           color='white', lw=lw, ls='--', zorder=10)

arrow(107.8, 45.2, 110.2, head=1.15)

# ---------------------------------------------------------------------------
# Right Column: Encoder & frozen benchmark (violet family)
# ---------------------------------------------------------------------------
R_X, R_W = 110.5, 49.0  # 110.5 .. 159.5
R_CX = R_X + R_W / 2.0  # 135.0
rbox(R_X, 29.0, R_W, 34.5, RIGHT_TOP_BG, ec=RIGHT_EDGE, lw_r=PANEL_LW, r=2.0, z=1)
rbox(R_X, 0.5, R_W, 24.5, RIGHT_BOT_BG, ec=RIGHT_EDGE, lw_r=PANEL_LW, r=2.0, z=1)

# Add about 1 mm of side padding inside each violet frame only.
# Scale illustrations uniformly around each panel center, preserving text point sizes.
def inset_content(before, center_y):
    transform = (Affine2D().translate(-R_CX, -center_y).scale(.955)
                 .translate(R_CX, center_y))
    for artist in cv.ax.get_children():
        if artist not in before:
            base = getattr(artist, "get_data_transform", artist.get_transform)()
            artist.set_transform(base - cv.ax.transData + transform + cv.ax.transData)

architecture_start = set(cv.ax.get_children())
# User feedback (Dec 2026): left-align "TouchDojo-0" at top-left inside box.
label(R_X + 1.6, 60.8, 'TouchDojo-0', SZ_BODY, violet, ha='left')


def stack(x, y, h, dec=False):
    face, side, top, edge = (
        ('#F6BB90', '#DE8957', '#FFE5C8', '#AA5C34')
        if dec
        else ('#BFA4E3', '#926DC0', '#EDE4FA', violet)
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
label(124.9, YM + 6.9, 'Encoder', SZ_SUB, violet)

# Training-only InfoNCE projection branch above Encoder
wire([(124.8, YM + 9.0), (124.8, 56.6), (128.0, 56.6)], violet)
for j, n in enumerate([3, 2, 1]):
    for k in range(n):
        dot(128.8 + 1.3 * j, 56.6 + (k - (n - 1) / 2) * 0.98, 0.40, violet)
arrow(132.5, 56.6, 134.8, head=0.90)
label(140.8, 56.6, 'InfoNCE', SZ_SUB, violet)

arrow(128.7, YM, 131.1, head=0.95)
# Projected feature cube (16^2 x C, 256 tokens) with visible right + top isometric faces
CX0, CY0, CSIZE = 131.6, YM - 3.3, 6.0
DX, DY = 1.9, 1.6
poly([(CX0 + CSIZE, CY0), (CX0 + CSIZE + DX, CY0 + DY),
      (CX0 + CSIZE + DX, CY0 + DY + CSIZE), (CX0 + CSIZE, CY0 + CSIZE)], '#9067B8', violet)
poly([(CX0, CY0 + CSIZE), (CX0 + DX, CY0 + DY + CSIZE),
      (CX0 + DX + CSIZE, CY0 + DY + CSIZE), (CX0 + CSIZE, CY0 + CSIZE)], '#E2D1F4', violet)
cell = CSIZE / 4.0
for k in range(4):
    for l_idx in range(4):
        cv.ax.add_patch(
            Rectangle(
                (CX0 + cell * k, BASE + CY0 + cell * l_idx),
                cell, cell,
                fc=['#A17AC9', '#C5ABE5', '#F4EDFD', '#B792DB'][(k + 2 * l_idx) % 4],
                ec=violet, lw=0.35, zorder=6,
            )
        )
label(CX0 + CSIZE / 2 + 0.9, YM + 6.9, '16² × C', SZ_SUB)
label(CX0 + CSIZE / 2, YM - 5.9, '256 tokens', SZ_SUB, violet)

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

inset_content(architecture_start, BASE + 46.25)

# Frozen probing drop arrow directly from 256 tokens into lower probe card
wire([(CX0 + CSIZE / 2, YM - 7.6), (CX0 + CSIZE / 2, 25.3)], violet)
label(CX0 + CSIZE / 2 + 1.4, 27.0, 'Frozen probing', SZ_BODY, violet, ha='left')

# Lower pale violet card: three probe families (Spatial, Physical, Predictive).
# User feedback (Dec 2026): removed bottom sub-labels ("Contact area", "Normal force",
# "Future contact") and shifted/enlarged icons to center cleanly in the card.
probe_start = set(cv.ax.get_children())
probe_xs = [118.7, 135.0, 151.3]
for x_p, title_p in zip(probe_xs, ['Spatial', 'Physical', 'Predictive']):
    label(x_p, 21.3, title_p, SZ_BODY, violet)

for x_div in [126.85, 143.15]:
    cv.line([(x_div, BASE + 2.8), (x_div, BASE + 22.6)], color='#CBB9E2', lw=0.55)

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
           BASE + np.array([_py(y) for y in [7.9, 8.6, 7.85, 7.9, 8.9]]), color=violet, lw=0.95, zorder=6)
cv.ax.plot([151.0, 152.5, 154.2, 155.6, 157.8],
           BASE + np.array([_py(y) for y in [8.9, 10.1, 13.8, 12.6, 12.0]]), color=orange, lw=0.95, ls=(0, (2, 1)), zorder=6)
dot(151.0, _py(8.9), 0.48, violet)
label(147.9, _py(16.4), 'Past', SZ_SUB, violet, False)
label(154.5, _py(16.5), 't + k', SZ_SUB, orange)

inset_content(probe_start, BASE + 12.75)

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

out_stem = Path('img/fig1_overview_v7')
cv.save(str(out_stem), formats=('svg', 'png'))
print(f"Saved: {out_stem}.png, {out_stem}.svg")
