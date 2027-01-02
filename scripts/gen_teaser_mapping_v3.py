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
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgb


def draw():
    # Use V3 for Figure 1: group MANO and all six embodiments on two distinct circular stages.
    cv = Canvas(94, 50, family='serif', size=SZ_BODY)
    # Keep the shared Comic Sans MS typeface requested for both overview figures.
    setup_unified_font()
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
    _draw_mano_3d_with_tactile(cv,12.2,28,h=16.8)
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
        # Show each original hand or gripper on the left and its fitted view on the right.
        tile(robot,x-4.8,y)
        tile(view,x+4.8,y)
        cv.arrow([(x-1.15,y),(x+1.15,y)],color=color,lw=.65,head=.95)
        cv.text(x,y-6.0,name,size=SZ_BODY,weight='bold',color=color)
    # The six device arrows point to registered views. Use a faint warped grid
    # instead of a central arrow, with a clear band for the method name.
    def grid(u, v):
        x = 13 + 44*u + 4.5*(1-v*v)*np.cos(np.pi*u)
        h = (r - nx*(x-a))/ny
        y = 26 + h*v*(1-.23*np.sin(np.pi*u)**2)
        line, = cv.ax.plot(x,y,color='#608D89',alpha=.31,lw=.42,zorder=.85)
        line.set_clip_path(clip)
    for sign in (-1,1):
        for v in np.linspace(.24,.96,6):
            grid(np.linspace(0,1,121),sign*v)
        for u in np.linspace(.08,.92,10):
            grid(u,sign*np.linspace(.24,.96,81))
    cv.text(35.25,26,'MorphRetarget',size=SZ_BODY,weight='bold',color=navy)
    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    cv.save('img/teaser_mapping_v3',formats=('png','svg'))

if __name__ == '__main__':
    draw()
