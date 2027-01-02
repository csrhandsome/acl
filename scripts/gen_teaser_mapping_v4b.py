"""Single-column MorphRetarget teaser. Run from the paper root."""
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib.patches import Ellipse
from gen_fig1 import Canvas
from gen_fig2 import _draw_mano_3d_with_tactile
from gen_fig7_gripper_retarget import _place_centered
from palettes import SZ_HEAD, SZ_BODY, SZ_SUB, setup_unified_font

sheet = 'gripper2hand/gripper_retarget.png'


from gen_teaser import overlay, taccap
from matplotlib import font_manager, rcParams
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgb


def draw():
    # Preview v4: group MANO and all six embodiments on two distinct circular stages.
    cv = Canvas(94, 50, family='serif', size=SZ_BODY)
    setup_unified_font()
    for font in Path('assets/shared/fonts').glob('DejaVuSerif*.ttf'):
        font_manager.fontManager.addfont(str(font))
    rcParams['font.family'] = rcParams['font.serif'] = ['DejaVu Serif']
    navy, green = '#245274', '#15635F'
    left, right = np.array(to_rgb('#FFE6C9')), np.array(to_rgb('#D8EFEE'))
    # Both edges follow exact external common tangents. Blend behind the opaque circles.
    a, b, r, R = 12.2, 70., 11.9, 23.6
    nx = (r-R)/(b-a)
    ny = np.sqrt(1-nx*nx)
    x0, x1 = a+r*nx, b+R*nx
    vertices = [(x0,26-r*ny),(x1,26-R*ny),(x1,26+R*ny),(x0,26+r*ny)]
    t = np.clip((np.linspace(x0,x1,900)-19)/32,0,1)[:,None]
    ramp = (1-t)*left+t*right
    for dy, shade in [(-1.6,.80),(0,1)]:
        clip = Polygon([(x,y+dy) for x,y in vertices], transform=cv.ax.transData)
        band = cv.ax.imshow(ramp[None,:,:]*shade,extent=(x0,x1,1+dy,50+dy),
                            aspect='auto',zorder=.5 if dy else .7)
        band.set_clip_path(clip)
    def stage(cx, radius, color):
        for dy, shade in [(-1.6,.81),(0,1)]:
            cv.ax.add_patch(Ellipse((cx,26+dy),2*radius,2*radius,
                            fc=color*shade,ec='none',zorder=1 if dy else 2))
    stage(a,r,left)
    stage(b,R,right)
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
    _draw_mano_3d_with_tactile(cv,12.2,28,h=16.8,active_fingers=())
    cv.text(12.2,17.1,'MANO',size=SZ_HEAD,weight='bold',color='#88461E')
    folder = Path('assets/fig1/v3')
    views = [overlay('fig7/dex_'+n+'.png',(220,295,1280,1465))
             for n in ('01_sharpa','02_rysen','03_wuji')]
    views += [overlay(sheet,(x,600,r,1480)) for x,r in [(2630,3650),(180,1180),(3870,4890)]]
    robots = [Image.open('assets/fig1/_urdf_sharpa.png'),Image.open(folder/'rysen.png'),
              Image.open('assets/fig1/_urdf_wuji.png'), Image.open(folder/'panda.png'),
              taccap(views[4]),Image.open(folder/'robotiq.png')]
    names = ['Sharpa','Rysen','Wuji','Panda','TacCap','Robotiq']
    for i,(name,robot,view) in enumerate(zip(names,robots,views)):
        x = (44,42.5,44.5,62,63.5,61.5)[i] + 17
        y = (40.4,27.1,13.8,40.4,27.1,13.8)[i]
        color = green
        tile(view,x-4.8,y)
        tile(robot,x+4.8,y)
        cv.arrow([(x+1.15,y),(x-1.15,y)],color=color,lw=.65,head=.95)
        cv.text(x,y-6.0,name,size=SZ_BODY,weight='bold',color=color)
    # V4-B: three illustrative digit correspondences, no central arrow.
    # Coordinates use the 1560-wide reference render; dots encode digits, not pressure.
    def xy(p):
        return np.array([p[0]*94/1560, 50-p[1]*94/1560])
    colors = ['#8050A4','#167CC2','#D86628']
    tips = [(157,240),(218,253),(315,398)]
    registered = [[(919,93),(930,94),(977,135)],
                  [(888,316),(900,319),(943,415)],
                  [(930,536),(953,537),(981,586)]]
    controls = [((380,197),(640,190)),((420,380),(671,210)),
                ((420,555),(700,603))]
    for i,(c,start,(p,q)) in enumerate(zip(colors,tips,controls)):
        t = np.linspace(0,1,151)[:,None]
        curve = ((1-t)**3*xy(start)+3*t*(1-t)**2*xy(p)
                 +3*t*t*(1-t)*xy(q)+t**3*xy(registered[i][i]))
        cv.wires.append(([tuple(v) for v in curve],None))
        cv.ax.plot(*curve.T,color=c,lw=.95,alpha=.72,zorder=6)
    def dot(p,i,radius):
        cv.ax.add_patch(Ellipse(xy(p),radius*2,radius*2,fc=colors[i],
                                ec='white',lw=.42,zorder=10))
    for i,p in enumerate(tips):
        dot(p,i,.94)
    for row in registered:
        for i,p in enumerate(row):
            dot(p,i,.46)
    # Only mark the two gripper digits where pads are separately visible.
    for upper,lower in [((1258,158),(1275,181)),((1260,609),(1270,634))]:
        dot(upper,1,.55)
        dot(lower,2,.55)
    dot((1290,383),2,.55)
    cv.text(35.25,26,'MorphRetarget',size=SZ_BODY,weight='bold',color=navy)
    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    cv.save('assets/fig1/mapping_v4b',formats=('png','svg'))

if __name__ == '__main__':
    draw()
