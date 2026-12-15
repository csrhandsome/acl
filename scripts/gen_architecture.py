"""Rebuild the four frozen encoder paths (PNG/SVG only)."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
from palettes import SZ_HEAD,SZ_BODY,SZ_SUB,setup_unified_font
sys.path.insert(0,str(Path.home()/'.gemini/config/skills/cs-paper-figure/scripts'))
from paperkit import Canvas
root=Path(__file__).resolve().parents[1]
cv=Canvas(160,44,family='serif',size=SZ_BODY)
setup_unified_font()
# Remove the Sharpa strip and keep a common one-hand crop for all four paths.
cv.ax.set_ylim(35,79)
ink='#192f43'
blue='#235e90'
teal='#126d67'
warm='#a64624'
def text(x,y,s,sz=SZ_SUB,c=ink,b=False,ha='center'):
    cv.text(x,y,s,size=sz,color=c,weight='bold' if b else 'normal',ha=ha)
def arrow(a,b,y):
    cv.arrow([(a,y),(b,y)],lw=.65,color=ink,head=1.3)
def rect(x,y,w,h,fc,ec='none',z=5):
    cv.ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=.45,zorder=z))
def picture(a,x,y,w,h,z=6):
    cv.ax.imshow(a,extent=(x-w/2,x+w/2,y-h/2,y+h/2),aspect='auto',zorder=z,interpolation='lanczos')
def load(f):
    return np.asarray(Image.open(root/'assets'/f))
def uv(i):
    return load(f'sim_real/frames_0_13s/frame_{i:04}.png')[149:305,663:977]
def block(x,y,w,title,sub,color=blue):
    fc={blue:'#e4eff9',teal:'#d9f1ed',warm:'#fce8da'}[color]
    rect(x-w/2,y-4,w,8,fc,color)
    text(x,y+1.45,title,SZ_BODY,color,True)
    text(x,y-1.55,sub)
def clip(x,y,single=False):
    for k,i in enumerate([101] if single else [86,93,101]):
        d=0 if single else k-1
        a=uv(i)
        picture(a[:,157:],x+d,y-d,8,8,6+k)
# Match the two CNN silhouettes; only the temporal stem consumes ordered channels.
for x,w,title,c in [(0,71,'TouchDojo-0   /   Spatial feature maps',blue),(73,87,'JEPA   /   Spatiotemporal tokens',teal)]:
    rect(x,73.5,w,5.5,c)
    text(x+w/2,76.25,title,SZ_HEAD,'white',True)
for y,single in [(63,True),(45,False)]:
    text(1,y+7.7,'Single frame' if single else 'Temporal',SZ_BODY,blue,True,'left')
    clip(7,y,single)
    arrow(13,17,y)
    block(25,y,15,'3×3 stem','1 channel' if single else '16 channels')
    arrow(33,37,y)
    block(45,y,15,'Residual','DW + 1×1')
    arrow(53,58,y)
    cv.matrix(59,y-5,9,9,rows=8,cols=8,depth=3,r='blue')
    for x,t in [(7,'Last UV' if single else '16 frames'),(25,'Stride 2' if single else 'Time → channels'),(45,'3 stages'),(64,'16×16×C')]:
        text(x,y-7.2,t)
# Keep only architecture labels, omitting the training notes and frozen probe strip.
cv.rule(0,160,54)
# Both JEPAs see the same clip. Show a UV tubelet versus schematic surface regions.
for y,name in [(63,'TouchDojo-JEPA'),(45,'TouchDojo-SurfaceJEPA')]:
    text(74,y+7.7,name,SZ_BODY,teal,True,'left')
    clip(81,y)
    text(81,y-7.2,'16 frames')
    arrow(87,92,y)
for d in [0,1.5]:
    cv.matrix(93+d,58+d,12,8,rows=4,cols=8,r='blue',z=6+int(d)*3,empty=True)
    rect(97.5+d,60+d,3,4,'#f9bb8d',warm,8+int(d)*3)
text(100,55.8,'2×16×16')
arrow(107,111,63)
block(121,63,19,'Joint ViT','12 layers',teal)
arrow(131,137,63)
cv.matrix(139,58,15,8,rows=4,cols=8,depth=3,r='teal')
text(121,55.8,'Space + time')
text(147,55.8,'8×128 tokens')
block(100,45,15,'CNN','Per frame',warm)
arrow(108,111,45)
hand=load('fig2/_mano_3d_clean.png').copy()
yy,xx=np.indices(hand.shape[:2])
colors=np.array([[76,172,161],[121,176,210],[245,165,104],[139,208,191]])
hand[:,:,:3]=hand[:,:,:3]*colors[(xx//99+yy//110)%4]/215
picture(hand,117,45,11,11)
arrow(123,126,45)
block(133,45,13,'Spatial','×4',teal)
arrow(140,143,45)
block(151,45,16,'Causal','Time ×2',teal)
for x,t in [(100,'Multiscale'),(117,'64 groups'),(133,'Within step'),(151,'Within group')]:
    text(x,37.8,t)
assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
for ext in ['png','svg']:
    cv.fig.savefig(root/'img'/('fig_architecture.'+ext),dpi=600)
