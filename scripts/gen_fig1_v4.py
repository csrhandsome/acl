"""Figure 1 v4 (shared 3D turntable). Run from the paper root."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from matplotlib import colormaps
from matplotlib.patches import Polygon, Rectangle
from gen_fig1 import (Canvas, setup_unified_font, SZ_HEAD, SZ_BODY, SZ_SUB,
                      place_rgba_image,
                      C_HERO as blue, C_INK as ink, C_SLATE as slate)

from gen_fig7_gripper_retarget import _white_bg_to_alpha, _place_centered

out = Path('assets/fig1/v3')
out.mkdir(exist_ok=True, parents=True)
cv = Canvas(180, 56, family='serif', size=SZ_BODY)
setup_unified_font()
BASE = 6
lw = .5

def label(x,y,s,size=SZ_BODY,c=ink,b=True,ha='center'):
    cv.text(x,y+BASE,s,size=size,color=c,weight='bold' if b else 'normal',ha=ha)

def arrow(x,y,end):
    cv.arrow([(x,y+BASE),(end,y+BASE)],color=slate,lw=.7,head=1.15)

def rect(x,y,w,h,c):
    cv.ax.add_patch(Rectangle((x,y+BASE),w,h,fc=c,ec='none',zorder=1))

# Match all three inputs to fitted views in order. The left stage gets
# 79 mm. Widen the architecture for its two training branches.
# User feedback (Dec 2026): move "TouchDojo-0" inside the upper right
# architecture box and rename the bottom right column title to
# "Encoder & frozen benchmark".
for x,title in [(40,'MorphRetarget'),(103.5,'Unified 2D force dataset'),(153.5,'Encoder & frozen benchmark')]:
    label(x,-2.7,title,SZ_HEAD)
sheet='gripper2hand/gripper_retarget.png'
def overlay(source,box):
    with Image.open(Path('assets')/source) as im:
        return Image.fromarray(_white_bg_to_alpha(np.asarray(im.crop(box))))

# Clip the visible TacCap housing from its palm-view overlay. Coordinates
# follow the silhouette at half resolution; this is not an independent CAD render.
def taccap(view):
    clip=Image.new('L',view.size)
    contour=[(105,241),(108,226),(154,225),(169,216),(175,187),(181,182),(268,180),(270,184),(303,178),(320,181),(381,200),(394,215),(390,229),(339,287),(316,295),(303,307),(257,335),(241,334),(201,362),(205,347),(166,317),(165,304),(157,299),(158,286),(142,284),(126,241)]
    ImageDraw.Draw(clip).polygon([(2*x,2*y) for x,y in contour],fill=255)
    im=view.copy()
    im.putalpha(clip)
    return im.crop(clip.getbbox())

# Reference-inspired 3D turntable: project a short cylinder orthographically.
# The six existing RGBA render pairs share a single central MANO template.
from matplotlib.patches import Ellipse, PathPatch
from matplotlib.path import Path as Curve
def stage():
    u,v=np.meshgrid(np.linspace(-40,40,1800),np.linspace(23,-24,1058))
    r=39.2
    tilt=np.arcsin(19.8/r)
    z=np.sqrt(np.maximum(0,r*r-u*u))
    on_top=(u/r)**2+(v/(r*np.sin(tilt)))**2<=1
    side=(abs(u)<r)&(v>=-z*np.sin(tilt)-1.55)&(v< -z*np.sin(tilt))
    light=.96-.11*u/r+.08*z/r
    rgba=np.zeros((*v.shape,4),dtype=np.float32)
    rgba[side,:3]=np.minimum(1,light[side,None]*[.73,.77,.81])
    rgba[on_top,:3]=np.minimum(1,(.99-.02*u[on_top,None]/r+.02*v[on_top,None]/22)*[.945,.96,.973])
    rgba[:,:,3]=on_top|side
    cv.ax.imshow(rgba,extent=(0,80,BASE,BASE+47),origin='upper',zorder=1)

def shadow(x,y,w):
    for i in range(12):
        cv.ax.add_patch(Ellipse((x+.65,y+BASE-.2),w*(.5+i*.065),.35+i*.14,
                         fc='#354558',alpha=.026,ec='none',zorder=3))

stage()
# Fine curves indicate shared template use, not measured vertex matches.
for y,action,color in [(33,'Kinematic fitting','#427599'),(15,'Static fitting','#377B71')]:
    label(12,y+14 if y>24 else y-12,action,SZ_BODY,color)
    for x in (13,67):
        sign=1 if x>40 else -1
        for j in (-1,0,1):
            pts=[(39+sign*1.4,(26 if y>24 else 22)+BASE+j),(40+sign*14,(26 if y>24 else 22)+BASE+j*1.5),
                 (x-sign*8,y+BASE-2+j),(x+4,y+BASE-2+j*.6)]
            cv.ax.add_patch(PathPatch(Curve(pts,[1,4,4,4]),fill=False,ec=color,
                                       alpha=.5,lw=.38,zorder=2))
# Connect the two axial examples with the same template convention.
for j in (-1,0,1):
    for color,pts in [('#427599',[(39+j,25),(39+j,33),(44+j,35),(45+j,40)]),
                      ('#377B71',[(43+j*.45,21),(49+j,18),(49+j,15),(46+j*.5,8)])]:
        cv.ax.add_patch(PathPatch(Curve([(x,y+BASE) for x,y in pts],[1,4,4,4]),
                                   fill=False,ec=color,alpha=.48,lw=.38,zorder=2))
shadow(40,18.5,12)
place_rgba_image(cv,'assets/fig2/_mano_3d_clean.png',40,25.5+BASE,13.7)
label(40,16.3,'MANO',SZ_BODY)
for hands in (True,False):
    if hands:
        names=['Sharpa','Rysen','Wuji']
        views=[overlay('fig7/dex_'+n+'.png',(220,295,1280,1465)) for n in ('01_sharpa','02_rysen','03_wuji')]
        robots=[Image.open(p) for p in ('assets/fig1/_urdf_sharpa.png',out/'rysen.png','assets/fig1/_urdf_wuji.png')]
    else:
        names=['Panda','TacCap','Robotiq']
        views=[overlay(sheet,(x,600,r,1480)) for x,r in [(2630,3650),(180,1180),(3870,4890)]]
        robots=[Image.open(out/'panda.png'),taccap(views[1]),Image.open(out/'robotiq.png')]
    # Each station runs from the bare robot to its fitted MANO overlay.
    centers=[(13.8,34),(40,41.4),(66.2,34)] if hands else [(13.8,15.6),(40,8.3),(66.2,15.6)]
    for (x,y),name,robot,view in zip(centers,names,robots,views):
        for cx,im,w,h in [(x-6,robot,8.8,11),(x+5.5,view,9.8,11.2)]:
            tile=im.convert('RGBA')
            tile=tile.crop(tile.getchannel('A').getbbox())
            shadow(cx,y-min(h,w*tile.height/tile.width)/2,8)
            _place_centered(cv,np.asarray(tile),cx,y+BASE,w,h,9)
        arrow(x-1.25,y,x+.4)
        label(x,y+(6.9 if hands else (-7.2 if x==40 else -9.3)),name,SZ_SUB)
arrow(79.6,24,84)

# Group initial-export sources by hardware instead of repeating six masks.
hands=[('SharpaDex',32396172),('T-Rex',5473459),('RoCo Assembly',11482834),
       ('Origami',10950437),('FTP-1',7901007)]
grippers=[('TacVerse',39977972)]
total=sum(n for _,n in hands+grippers)
assert total==108181881
# Use a thin proportional rule; put counts on the page rather than in the bar.
rect(84.5,.5,38,49,'#EFF5FA')
label(103.5,46.2,f'{total/1e6:.1f}M frames · 6 sources',SZ_BODY)
left=88.5
for group,name,x,color in [(hands,'Hands',95,'#396B91'),(grippers,'Grippers',112,'#327769')]:
    count=sum(n for _,n in group)
    w=30*count/total
    rect(left,41.2,w,1.65,color)
    label(x,37.9,name,SZ_SUB,color)
    label(x,34.5,f'{count/1e6:.1f}M',SZ_BODY,ink)
    left+=w
assert abs(left-118.5)<1e-6
label(103.5,28.5,'MANO UV · 128 × 256',SZ_BODY)
cv.arrow([(103.5,32.5),(103.5,30.5)],color=slate,lw=.5,head=.9)
label(96,19.4,'Heatmap',SZ_SUB,ink)
label(111.5,19.4,'Actual UV Input',SZ_SUB,blue,False)
# Show the same actual input twice. Only the heatmap uses a frame-relative
# intensity scale. Keep every RGB value in the original right tile.
with Image.open('assets/fig1/_mano_uv_atlas.png') as atlas:
    raw=np.asarray(atlas.convert('RGB'))[:,atlas.width//2:]
level=raw @ np.array([.2126,.7152,.0722])
heat=colormaps['inferno'](level/level.max(),bytes=True)[:,:,:3]
pair=np.concatenate((heat,raw),axis=1)
assert np.array_equal(pair[:,raw.shape[1]:],raw)
cv.ax.imshow(pair,extent=(88.5,118.5,BASE+2,BASE+17),origin='upper',interpolation='lanczos',zorder=8)
cv.ax.plot([103.5,103.5],[BASE+2,BASE+17],color='white',lw=lw,ls='--',zorder=10)
arrow(123,36,127)

# Use images for the HY-X branches. Only spatial tokens go to frozen probes.
from matplotlib.patches import Circle
from matplotlib.transforms import Affine2D
navy='#315B7A'
teal='#327769'
orange='#B65A2A'
# Keep the upper box top edge flush with the middle panel (y=49.5) while
# reserving a clean header strip inside the box for "TouchDojo-0".
rect(127.5,23.2,52,26.3,'#E9F3FC')
rect(127.5,.5,52,18.5,'#EFF5FA')
# User feedback (Dec 2026): left-align "TouchDojo-0" at the top-left corner inside the box.
label(129.0,47.6,'TouchDojo-0',SZ_BODY,navy,ha='left')
def wire(points,c=slate,dash=False):
    cv.arrow([(x,y+BASE) for x,y in points],color=c,lw=.5,head=.85,dashed=dash,radius=.4)
def poly(points,fill,edge='none',z=5):
    cv.ax.add_patch(Polygon([(x,y+BASE) for x,y in points],fc=fill,ec=edge,lw=.5,zorder=z))
def dot(x,y,r,c):
    cv.ax.add_patch(Circle((x,y+BASE),r,fc=c,ec='none',zorder=8))
def stack(x,y,h,dec=False):
    face,side,top,edge=('#F6BB90','#DE8957','#FFE5C8','#AA5C34') if dec else ('#9AC8ED','#6598C2','#DEEFFB',navy)
    for i in range(3):
        size=h*(.56+.22*i if dec else 1-.22*i)
        a=x+i*h*.29
        b=y-size*.58
        w=h*.14
        d=size*.22
        poly([(a,b),(a+w,b),(a+w,b+size),(a,b+size)],side,edge)
        poly([(a+w,b),(a+w+d,b+d),(a+w+d,b+d+size),(a+w,b+size)],face,edge)
        poly([(a,b+size),(a+d,b+size+d),(a+w+d,b+size+d),(a+w,b+size)],top,edge)
# Matched FTP-1 validation frame and native reconstruction, episode 1147.
def tile(name,x,y,w):
    a=np.asarray(Image.open('assets/fig4/tiles/B_FTP1/'+name+'.png').convert('RGB'))
    cv.ax.imshow(a,extent=(x,x+w,y+BASE-w/2,y+BASE+w/2),origin='upper',zorder=9,
        transform=Affine2D().translate(-x,0).skew_deg(0,12).translate(x,0)+cv.ax.transData)
# CNN-only hourglass (shifted down by 1.6 mm to accommodate the in-box title).
# The spatial code is the sole origin of the probe branch.
DY = -1.6
for x in [128.5,129.3,130.1]:
    poly([(x,33+DY),(x+5,34+DY),(x+5,39+DY),(x,38+DY)],'#233345','white')
tile('gt',130.9,35.4+DY,5.3)
label(132.6,41.7+DY,'128²',SZ_SUB)
label(133.7,29.8+DY,'1 or 16',SZ_SUB,slate,False)
label(133.7,27+DY,'frames',SZ_SUB,slate,False)
arrow(136.6,36+DY,138.5)
stack(139,36+DY,7.7)
label(142.8,42.8+DY,'Encoder',SZ_SUB,navy)
arrow(146.1,36+DY,149.3)
# Projected feature cube with a gridded front face.
poly([(150,32.7+DY),(152,34.3+DY),(152,40.3+DY),(150,38.7+DY)],'#658FA7',navy)
poly([(150,38.7+DY),(152,40.3+DY),(158,40.3+DY),(156,38.7+DY)],'#BCDDE9',navy)
for k in range(4):
    for l in range(4):
        cv.ax.add_patch(Rectangle((150+1.5*k,BASE+32.7+DY+1.5*l),1.5,1.5,
            fc=['#71ABCB','#AFDBD2','#D6EAF5','#85C1B7'][(k+2*l)%4],ec=navy,lw=.35,zorder=6))
label(154,42.8+DY,'16² × C',SZ_SUB)
label(152.3,30.1+DY,'256 tokens',SZ_SUB,navy)
arrow(158.4,36+DY,160.3)
stack(160.6,36+DY,7.5,True)
label(164.5,42.8+DY,'Decoder',SZ_SUB,orange)
arrow(168.1,36+DY,171)
tile('hyx_cnn_xl',171.6,35.4+DY,6.4)
label(174.4,41.7+DY,'128²',SZ_SUB)
# Keep training-only projection off the reconstruction path.
wire([(142.4,42.6),(142.4,44.5),(146,44.5)])
for j,n in enumerate([3,2,1]):
    for k in range(n):
        dot(146.8+1.3*j,44.5+(k-(n-1)/2)*.95,.38,navy)
arrow(150.5,44.5,153)
label(159,44.5,'InfoNCE',SZ_SUB,navy)
# Temporal-only signed frame-difference head.
wire([(157,33.5+DY),(160,31.8+DY),(160,28+DY),(161.6,28+DY)],orange,True)
stack(162,28+DY,3.8,True)
label(172.3,29.2+DY,'Δ frame',SZ_SUB,orange)
label(172.3,26.3+DY,'16 frames',SZ_SUB,slate,False)
wire([(152.3,28.5+DY),(152.3,19.3)],navy)
label(165,21.1,'Frozen probing',SZ_BODY,navy)
# Three probe families only. Icons illustrate targets, not measured results.
for x,title,sub in [(136,'Spatial','Contact area'),(153.5,'Physical','Normal force'),(171,'Predictive','Future contact')]:
    label(x,16.8,title,SZ_BODY)
    label(x,2.7,sub,SZ_SUB,slate,False)
for x in [144.7,162.3]:
    cv.line([(x,BASE+2),(x,BASE+17.5)],color='#C4D5E1',lw=.5)
# Keep the Contact area label and restrict highlights to the fingertips.
# Use softly edged light orange pads, with no red target or palm contact.
place_rgba_image(cv,'assets/fig2/_mano_3d_clean.png',136,BASE+9.8,10)
for u,v,w,h,angle,strength in [
    (.19,.225,.75,1.38,10,.76),(.346,.132,.9,1.62,4,.95),
    (.552,.17,.66,1.12,-6,.55),(.865,.67,.94,1.56,-44,.87)]:
    for scale in np.linspace(1,.54,8):
        cv.ax.add_patch(Ellipse((131+10*u,BASE+14.85-10.1*v),
            w*scale,h*scale,angle=angle,fc='#FF974B',ec='none',
            alpha=.28*strength,zorder=10))
# A fingertip pressing a load cell, with a bold applied-force vector.
poly([(147.6,6.9),(159.4,6.9),(159.4,5.4),(147.6,5.4)],'#7798AD',navy)
poly([(147.6,6.9),(149,8.1),(160.8,8.1),(159.4,6.9)],'#C0D8E3',navy)
poly([(159.4,5.4),(160.8,6.6),(160.8,8.1),(159.4,6.9)],'#507694',navy)
cv.ax.add_patch(Ellipse((154,BASE+7.5),4.6,1.15,fc='#ED8754',ec='none',zorder=6))
finger=[(156.3,14.5),(154.9,12.7),(151.1,10),(151.9,8.6),(152.4,7.55),(154.4,7.45),(155.5,8.35),(157,9.7),(158.4,11.2),(159.9,12.2)]
cv.ax.add_patch(PathPatch(Curve([(x,y+BASE) for x,y in finger],[1]+[4]*9),fc='#F2C8A6',ec='#9C6D51',lw=.5,zorder=7))
poly([(149.3,14.2),(150.3,14.2),(150.3,10.3),(151.3,10.3),(149.8,8.45),(148.3,10.3),(149.3,10.3)],'#CC5427',z=9)
label(148,13.3,'F',SZ_BODY,orange)
# Solid history ends at t. The dashed forecast is a schematic of future contact.
rect(170.5,5.5,7.3,8.8,'#FCE6D8')
cv.line([(164,BASE+14.4),(164,BASE+5.5),(178,BASE+5.5)],color=slate,lw=.5,radius=0)
cv.line([(170.5,BASE+5.5),(170.5,BASE+14.4)],color=slate,lw=.5,dashed=True)
cv.ax.plot([164.3,166,168,169,170.5],BASE+np.array([6.4,6.9,6.35,6.4,7.1]),color=navy,lw=.85)
cv.ax.plot([170.5,172,173.8,175.2,177.6],BASE+np.array([7.1,8,10.9,10,9.5]),color=orange,lw=.85,ls=(0,(2,1)))
dot(170.5,7.1,.43,navy)
label(167.3,12.9,'Past',SZ_SUB,navy,False)
label(174,13.2,'t + k',SZ_SUB,orange)

assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
cv.save(str(Path('img/fig1_overview_v4')),formats=('svg','png'))
