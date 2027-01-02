"""Single-column MorphRetarget teaser. Run from the paper root."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from matplotlib.patches import Ellipse
from gen_fig1 import Canvas
from gen_fig2 import _draw_mano_3d_with_tactile
from gen_fig7_gripper_retarget import _place_centered, _white_bg_to_alpha
from palettes import SZ_HEAD, SZ_BODY, SZ_SUB, setup_unified_font

sheet = 'gripper2hand/gripper_retarget.png'


def overlay(source, box):
    with Image.open(Path('assets') / source) as im:
        return Image.fromarray(_white_bg_to_alpha(np.asarray(im.crop(box))))


# Clip the visible TacCap housing from its palm-view overlay (half-res contour).
def taccap(view):
    clip = Image.new('L', view.size)
    contour = [
        (105, 241), (108, 226), (154, 225), (169, 216), (175, 187), (181, 182),
        (268, 180), (270, 184), (303, 178), (320, 181), (381, 200), (394, 215),
        (390, 229), (339, 287), (316, 295), (303, 307), (257, 335), (241, 334),
        (201, 362), (205, 347), (166, 317), (165, 304), (157, 299), (158, 286),
        (142, 284), (126, 241),
    ]
    ImageDraw.Draw(clip).polygon([(2 * x, 2 * y) for x, y in contour], fill=255)
    im = view.copy()
    im.putalpha(clip)
    return im.crop(clip.getbbox())


def draw():
    # Two complete circular tops with separate rims and a clear gap, no flat cuts.
    # Each short arrow points from the device to its aligned view.
    cv = Canvas(77, 50, family='serif', size=SZ_BODY)
    setup_unified_font()
    navy, green = '#315B7A', '#276555'
    def stage(cx, radius):
        x, y = np.meshgrid(np.linspace(cx-radius,cx+radius,1200),
                           np.linspace(26+radius,24.4-radius,1272))
        u = (x-cx)/radius
        half = radius*np.sqrt(np.maximum(0,1-u*u))
        top = abs(y-26)<=half
        side = (y<26-half)&(y>=24.4-half)
        rgba = np.zeros((*x.shape,4),dtype=np.float32)
        rgba[top,:3] = (1-.016*u[top,None]+.017*(y[top,None]-26)/radius)*[.928,.949,.967]
        rgba[side,:3] = (1-.13*u[side,None])*[.72,.77,.82]
        rgba[:,:,3] = top|side
        cv.ax.imshow(rgba,extent=(cx-radius,cx+radius,24.4-radius,26+radius),zorder=1)
    stage(12.2,11.9)
    stage(53,23.6)

    def shadow(x,y,w):
        for i in range(12):
            cv.ax.add_patch(Ellipse((x+.5,y-.15),w*(.5+i*.06),.36+i*.14,
                                    fc='#354558',alpha=.026,ec='none',zorder=3))

    def tile(im,x,y):
        im = im.convert('RGBA')
        im = im.crop(im.getchannel('A').getbbox())
        shadow(x,y-min(9.0,7.2*im.height/im.width)/2,7.8)
        _place_centered(cv,np.asarray(im),x,y,7.2,9.0,8)

    shadow(12.2,19.6,14)
    _draw_mano_3d_with_tactile(cv,12.2,28,h=16.8)
    cv.text(12.2,17.1,'MANO',size=SZ_HEAD,weight='bold',color=navy)
    folder = Path('assets/fig1/v3')
    views = [overlay('fig7/dex_'+n+'.png',(220,295,1280,1465))
             for n in ('01_sharpa','02_rysen','03_wuji')]
    views += [overlay(sheet,(x,600,r,1480)) for x,r in [(2630,3650),(180,1180),(3870,4890)]]
    robots = [Image.open('assets/fig1/_urdf_sharpa.png'),Image.open(folder/'rysen.png'),
              Image.open('assets/fig1/_urdf_wuji.png'), Image.open(folder/'panda.png'),
              taccap(views[4]),Image.open(folder/'robotiq.png')]
    names = ['Sharpa','Rysen','Wuji','Panda','TacCap','Robotiq']
    for i,(name,robot,view) in enumerate(zip(names,robots,views)):
        x = (44,42.5,44.5,62,63.5,61.5)[i]
        y = (40.4,27.1,13.8,40.4,27.1,13.8)[i]
        color = navy if i<3 else green
        tile(view,x-4.8,y)
        tile(robot,x+4.8,y)
        cv.arrow([(x+1.15,y),(x-1.15,y)],color=color,lw=.65,head=.95)
        cv.text(x,y-6.0,name,size=SZ_BODY,weight='bold',color=color)
    # Curve the outer MANO arrows symmetrically, keeping the middle arrow horizontal.
    style = dict(color='#496780', lw=.78, head=1.45)
    cv.arrow([(20.8, 27.1), (33, 27.1)], **style)
    for sign in (1, -1):
        points = [(20.8 + 14.2*t, 27.1 + sign*(5 + 7*(2*t-t*t)))
                  for t in np.linspace(0, 1, 49)]
        cv.arrow(points, radius=0, **style)
    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    cv.save('img/teaser_morphretarget',formats=('png','svg'))

if __name__ == '__main__':
    draw()
