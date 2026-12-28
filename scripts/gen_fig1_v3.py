"""Figure 1 trial. Run from the paper root."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from matplotlib.patches import Polygon, Rectangle
from gen_fig1 import (Canvas, setup_unified_font, SZ_HEAD, SZ_BODY, SZ_SUB,
                      place_rgba_image,
                      C_HERO as blue, C_INK as ink, C_SLATE as slate)

from gen_fig7_gripper_retarget import _white_bg_to_alpha, _place_centered

out = Path('assets/fig1/v3')
out.mkdir(exist_ok=True, parents=True)
cv = Canvas(166, 56, family='serif', size=SZ_BODY)
setup_unified_font()
BASE = 6
lw = .5

def label(x,y,s,size=SZ_BODY,c=ink,b=True):
    cv.text(x,y+BASE,s,size=size,color=c,weight='bold' if b else 'normal')

def arrow(x,y,end):
    cv.arrow([(x,y+BASE),(end,y+BASE)],color=slate,lw=.7,head=1.15)

def rect(x,y,w,h,c):
    cv.ax.add_patch(Rectangle((x,y+BASE),w,h,fc=c,ec='none',zorder=1))

# Match all three inputs to fitted views in order. The left stage gets
# 79 mm, leaving two equal 38 mm stages and two 5 mm arrow gutters.
for x,title in [(40,'MorphRetarget'),(103.5,'Unified 2D force dataset'),(146.5,'TouchDojo-0 CNN')]:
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

for y,hands,action in [(37.5,True,'Kinematic fitting'),(12.5,False,'Static fitting')]:
    rect(.5,y-12,79,24,'#E6F2FE' if hands else '#EAF7ED')
    if hands:
        names=['Sharpa','Rysen','Wuji']
        views=[overlay('fig7/dex_'+n+'.png',(220,295,1280,1465)) for n in ('01_sharpa','02_rysen','03_wuji')]
        robots=[Image.open(p) for p in ('assets/fig1/_urdf_sharpa.png',out/'rysen.png','assets/fig1/_urdf_wuji.png')]
    else:
        names=['Panda','TacCap','Robotiq']
        views=[overlay(sheet,(x,600,r,1480)) for x,r in [(2630,3650),(180,1180),(3870,4890)]]
        robots=[Image.open(out/'panda.png'),taccap(views[1]),Image.open(out/'robotiq.png')]
    # Separate the MANO template from the hardware. Only fitting leads to the result.
    label(7,y+9,'MANO')
    label(7,y-9.8,'Template',SZ_SUB,slate)
    label(28,y+9,'Robot hands' if hands else 'Grippers')
    place_rgba_image(cv,'assets/fig2/_mano_3d_clean.png',7,y+BASE,11.5)
    cv.line([(14,y+BASE-10.5),(14,y+BASE+10.3)],color='#9CAFBF',lw=lw,dashed=True)
    for x,im in zip((18.8,27.4,36),robots):
        _place_centered(cv,np.asarray(im.convert('RGBA')),x,y+BASE,8.1,12.8,9)
    arrow(40.7,y,43.7)
    label(27.5,y-9.8,action,SZ_SUB,slate)
    label(61.5,y+9,'Fitted MANO')
    for x,s,im in zip((50,61.7,73.5),names,views):
        tile=im.crop(im.getchannel('A').getbbox())
        _place_centered(cv,np.asarray(tile),x,y+BASE-.25,11,14)
        label(x,y-9.8,s,SZ_SUB,slate)
    arrow(80,y,84)

# The two original 2:1 rasters share dimensions and aligned edges.
rect(84.5,.5,38,49,'#E6F2FE')
label(103.5,47.4,'Canonical MANO UV Atlas',SZ_BODY,blue)
label(103.5,44.4,'Bimanual 128 × 256',SZ_SUB,ink,False)
w=30
for asset,y in [('mask_sample',35.1),('uv_atlas',9.5)]:
    h=place_rgba_image(cv,'assets/fig1/_mano_'+asset+'.png',103.5,y+BASE,w)
    assert h==w/2
    cv.ax.add_patch(Rectangle((103.5-w/2,y+BASE-h/2),w,h,fc='none',ec=blue,lw=lw,zorder=9))
label(103.5,25.7,'MANO UV Mask',SZ_SUB)
cv.arrow([(103.5,24.2+BASE),(103.5,21.1+BASE)],color=blue,lw=.7,head=1)
label(94,19.2,'Hand Layout',SZ_SUB,slate,False)
label(112,19.2,'Actual UV Input',SZ_SUB,blue)
cv.ax.plot([103.5,103.5],[BASE+2,BASE+17],color='white',lw=lw,ls='--',zorder=10)
arrow(123,34,127)
rect(127.5,.5,38,17,'#EAF7ED')
rect(127.5,18.5,38,31,'#E6F2FE')
label(134,46.6,'Encoder')
label(159,46.6,'Decoder')
label(146.5,46.6,'Latent',SZ_SUB)
cy=34
def volume(x,h,d,palette):
    front,side,top,edge=palette
    dx,dy=h*.22,h*.19
    a=np.array([x-(d+dx)/2,cy+BASE-(h+dy)/2])
    b=a+[d,0]
    c=b+[dx,dy]
    up=np.array([0,h])
    def face(points,fc):
        cv.ax.add_patch(Polygon(points,fc=fc,ec=edge,lw=lw,joinstyle='round',zorder=5))
    face([a,b,b+up,a+up],side)
    face([b,c,c+up,b+up],front)
    face([a+up,b+up,c+up,a+up+[dx,dy]],top)
    for t in np.arange(.95,d-.25,.95):
        p=a+[t,0]
        cv.ax.plot(*np.array([p,p+up,p+up+[dx,dy]]).T,color=edge,lw=lw,alpha=.55,zorder=6)

cool=('#91BFE5','#588DBD','#D8EAFE','#386891')
hot=('#F4B489','#DA865B','#FFE3CB','#AD6039')
core=('#5B788E','#304E68','#9CB9CC','#243E58')
xs=[130.3,135.9,141.2,146.5,151.8,157.1,162.7]
hs=[15,11,7.5,4.5,7.5,11,15]
for i,(x,h) in enumerate(zip(xs,hs)):
    volume(x,h,[.65,1.25,2,3.2,2,1.25,.65][i],cool if i<3 else core if i==3 else hot)
    label(x,21.5,str([128,64,32,16,32,64,128][i])+'²',SZ_SUB,slate,False)
    if i<6:
        x2,h2=xs[i+1],hs[i+1]
        mid=cy+BASE
        cv.ax.add_patch(Polygon([(x,mid-h*.42),(x2,mid-h2*.42),
                                 (x2,mid+h2*.42),(x,mid+h*.42)],
                                fc='#C3DBF0' if i<3 else '#F3D9C8',ec='none',zorder=2))
# Branch from the frozen feature tensor, clear of the resolution labels.
cv.arrow([(146.5,36.5),(146.5,31.6),(149.2,31.6),(149.2,23.7)],color=slate,lw=.7,head=1.15)
label(146.5,14.5,'Frozen encoder evaluation')
for y,t,s in [(10.7,'Spatial','Contact area'),(7,'Physical','Force'),(3.3,'Predictive','Contact onset')]:
    cv.text(130,y+BASE,t,size=SZ_SUB,weight='bold',color=ink,ha='left')
    cv.text(163,y+BASE,s,size=SZ_SUB,color=slate,ha='right')
assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
cv.save(str(Path('img/fig1_overview_v3')),formats=('svg','png'))
