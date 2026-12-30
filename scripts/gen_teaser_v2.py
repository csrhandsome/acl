"""Canonical hand to six device morphologies. Run from repo root."""
from gen_fig2 import _draw_mano_3d_with_tactile
from gen_teaser import (Canvas, overlay, sheet, taccap, Image, Path, np,
                        _place_centered, SZ_BODY, SZ_HEAD, SZ_SUB, setup_unified_font)
from matplotlib import font_manager, rcParams
from matplotlib.patches import Polygon, Ellipse


def draw():
    # Reference layout: three paired views per side, grey oval behind MANO, neutral arrows and no subtitles.
    cv = Canvas(88, 62, family='serif', size=SZ_BODY)
    setup_unified_font()
    for font in Path('assets/shared/fonts').glob('DejaVuSerif*.ttf'):
        font_manager.fontManager.addfont(str(font))
    rcParams['font.family'] = rcParams['font.serif'] = ['DejaVu Serif']
    ax = cv.ax
    ink, grey, rim = '#163146', '#55575a', '#88a8ba'

    def poly(points, fill, edge='none', z=2):
        ax.add_patch(Polygon(points, fc=fill, ec=edge, lw=.45, zorder=z))

    def oval(y, w, h, fill, edge='none', z=3):
        ax.add_patch(Ellipse((44,y), w,h, fc=fill, ec=edge, lw=.45,zorder=z))

    def label(x,y,s,size=SZ_BODY,color=ink):
        cv.text(x,y,s,size=size,color=color,weight='normal' if size==SZ_SUB else 'bold')

    # Keep the paper background and reuse the original orange fingertip heatmaps.
    label(13,59.5,'Dexterous hands')
    label(75,59.5,'Grippers & TacCap')
    label(44,19.8,'MANO',SZ_HEAD)
    label(44,5.1,'MorphRetarget',SZ_HEAD)
    oval(30.7,25,33,'#b7bbc0')
    oval(32,25,33,'#e7e9eb','#d8dade')
    oval(24.1,13,1.3,'#cbcdd0')
    for side in [-1,1]:
        for row in [-1,0,1]:
            # Use straight grey arrows from MANO to each device.
            start = 44 + side * (10.5 if row else 13)
            end = 44 + side * 18.2
            y, dest = 32 + row * 10, 31 + row * 16.5
            if not row:
                y = dest
            cv.arrow([(start,y),(end,dest)],color=grey,lw=.85,head=1.25)

    _draw_mano_3d_with_tactile(cv,44,33.5,h=18.2)

    folder = Path('assets/fig1/v3')
    views = [overlay('fig7/dex_'+n+'.png',(220,295,1280,1465))
             for n in ('01_sharpa','02_rysen','03_wuji')]
    views += [overlay(sheet,(x,600,r,1480)) for x,r in [(2630,3650),(180,1180),(3870,4890)]]
    robots = [Image.open('assets/fig1/_urdf_sharpa.png'),Image.open(folder/'rysen.png'),
              Image.open('assets/fig1/_urdf_wuji.png'), Image.open(folder/'panda.png'),
              taccap(views[4]),Image.open(folder/'robotiq.png')]
    names = ['Sharpa','Rysen','Wuji','Panda','TacCap','Robotiq']
    for j,i in enumerate([0,1,2,5,4,3]):
        side = -1 if j<3 else 1
        x,y = 44+31*side,49-16.5*(j%3)
        corners = [(-12.4,-6.6),(-11.4,-7.6),(11.4,-7.6),(12.4,-6.6),
                   (12.4,6.6),(11.4,7.6),(-11.4,7.6),(-12.4,6.6)]
        for offset,fill in [(-.45,'#cedde6'),(0,'white')]:
            poly([(x+a,y+b+offset) for a,b in corners],fill,rim)
        poly([(x-7,y+7.4),(x+7,y+7.4),(x+6,y+4.3),(x-6,y+4.3)],'#e2eff6',z=4)
        label(x,y+5.9,names[i])
        for sign,im in [(side,robots[i]),(-side,views[i])]:
            im = im.convert('RGBA')
            im = im.crop(im.getchannel('A').getbbox())
            _place_centered(cv,np.asarray(im),x+sign*6.7,y-1.55,10,10.8,8)
        cv.arrow([(x-side*1.45,y-1.55),(x+side*1.45,y-1.55)],color=grey,lw=.75,head=1.1)
    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    # Export v2 alongside the original teaser, keeping previews in assets.
    cv.save('img/teaser_morphretarget_v2',formats=('png','svg'))


if __name__ == '__main__':
    draw()
