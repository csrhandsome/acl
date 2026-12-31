"""Single-column alternatives to the SharpaDex rank heatmap."""
import argparse
import subprocess
import sys
from pathlib import Path
from statistics import mean
from matplotlib import font_manager, rcParams
from gen_probe_rank import ROOT, Canvas, column_ranks
import paperkit
from palettes import setup_unified_font, SZ_HEAD, SZ_BODY, SZ_SUB

OUT = ROOT / 'img'
# Keep the shortened temporal label preview with the seventh figure in reading order.
PREVIEWS = ROOT / 'assets/fig7'

ink, muted, light, accent = '#192F42', '#607789', '#A6B6C3', '#0066CC'


def canvas(height):
    cv = Canvas(79, height, family='serif', size=SZ_BODY)
    setup_unified_font()
    for font in (ROOT / 'assets/shared/fonts').glob('DejaVuSerif*.ttf'):
        font_manager.fontManager.addfont(str(font))
    rcParams.update({'font.family':'DejaVu Serif', 'svg.fonttype':'none'})
    return cv


def export(cv, version):
    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    # Regenerate editable SVG and PNG together, keeping previews outside img/.
    stem = OUT / f'probe_rank_v{version}'
    cv.save(str(stem), formats=('png', 'svg'))
    cli = [sys.executable, str(Path(paperkit.__file__).resolve())]
    png = str(stem.with_suffix('.png'))
    subprocess.run(cli + ['fill', png, '79', 'chart'], check=True)
    subprocess.run(cli + ['thumb', png, str(PREVIEWS / f'rank_thumb_v{version}.png')], check=True)
    print(f'Generated {stem}.png and {stem}.svg')


def lollipop(rows):
    # V2: sort top to bottom, saturate only our two models and label each dot directly.
    # Tighten vertical spacing by 20% at unchanged single-column type sizes.
    cv = canvas(52)
    x = lambda r: 35.5 + (r-1)*3.17
    cv.text(.4,49.9,'Encoder',SZ_HEAD,ink,'bold','left')
    cv.text(56.4,49.9,'Avg. rank (lower is better)',SZ_HEAD,ink,'bold')
    for t in (1,4,7,10,13):
        cv.text(x(t),46.7,str(t),SZ_SUB,muted)
        cv.ax.plot([x(t)]*2,[.7,45.2],color='#DFE6EB',lw=.45)
    for i,(r,name) in enumerate(rows):
        y = 43.65-3.22*i
        ours = name.startswith('TouchDojo')
        weight = 'bold' if ours else 'normal'
        color = accent if ours else ink
        cv.text(.4,y,name,SZ_SUB,color,weight,'left')
        cv.line([(x(1),y),(x(r),y)],accent if ours else light,lw=1)
        cv.ax.plot(x(r),y,'o',ms=4.6 if ours else 3.9,mew=0,
                   color=accent if ours else muted,zorder=10)
        cv.text(x(r)+1.65,y,f'{r:.2f}',SZ_BODY,color,weight,'left',
                bbox=dict(fc='white',ec='none',pad=.15))
    export(cv,2)


def diagram(rows):
    # V3: one common rank scale. Leaders only identify models, no significance bars.
    cv = canvas(70)
    x = lambda r: 3.1 + (r-1)*5.6
    cv.text(39.5,67.7,'Average rank (lower is better)',SZ_HEAD,ink,'bold')
    cv.ax.plot([x(1),x(14)],[33,33],color=ink,lw=1)
    for t in range(1,15):
        cv.ax.plot([x(t)]*2,[32.3,33.7],color=ink,lw=.45)
        cv.text(x(t),30.8 if t < 7 else 35.2,str(t),SZ_SUB,ink)
    for i,(r,name) in enumerate(rows):
        top = i < 7
        y = 63.1 - i*4.12 if top else 26.9-(i-7)*4.12
        ours = name.startswith('TouchDojo')
        color = accent if ours else ink
        weight = 'bold' if ours else 'normal'
        # Separate the two near-coincident positions while preserving their exact anchors.
        bend = x(r) + {3:-1.1,4:.65}.get(i,0)
        end = 36.1 if top else 34.5
        pts = [(x(r),33.05 if top else 32.95)]
        # Put tick labels on the free side of each half to keep leaders continuous.
        pts += [(bend,36.1 if top else 28.2),(bend,y),(end,y)]
        cv.line(pts,accent if ours else light,lw=1 if ours else .45,radius=.45)
        cv.text(37 if top else 33.5,y,name,SZ_SUB,color,weight,'left' if top else 'right')
        cv.text(78.6 if top else .4,y,f'{r:.2f}',SZ_BODY,color,weight,'right' if top else 'left')
    export(cv,3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=['v2', 'v3', 'both'], default='both')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    PREVIEWS.mkdir(exist_ok=True, parents=True)
    ranks = column_ranks()
    # Each column preserves the sum of the original positions even with tied ranks.
    for column in zip(*ranks.values()):
        assert sum(column) == len(column) * (len(column) + 1) / 2
    rows = sorted((mean(v), name) for name, v in ranks.items())
    for version, plot in [('v2', lollipop), ('v3', diagram)]:
        if args.version in ('both', version):
            plot(rows)


if __name__ == '__main__':
    main()
