"""Build the single-column ranking from the displayed SharpaDex results."""
from matplotlib import font_manager, rcParams
from matplotlib.patches import Rectangle
import re
import sys
from pathlib import Path
from statistics import mean

from palettes import SZ_HEAD, SZ_BODY, SZ_SUB, setup_unified_font

ROOT = Path(__file__).resolve().parents[1]
for base in ('.gemini/config', '.agents'):
    sys.path.append(str(Path.home() / base / 'skills/cs-paper-figure/scripts'))
from paperkit import Canvas


def column_ranks():
    # Table 3 replaces the plot but still averages all 22 appendix columns.
    source = (ROOT / 'sections/appendix.tex').read_text()
    table = source.split(r'\label{tab:probe_all}')[0].rsplit(r'\begin{table*}', 1)[1]
    data = {}
    for line in table.splitlines():
        # Read plain model labels, including TouchDojo-0-T-L, directly from numeric rows.
        if line.count('&') not in (11, 13) or not re.match(r'\s*(?:\\textbf\{)?-?\d', line.split('&')[2]):
            continue
        _, name, *values = line.rstrip(' \\').split('&')
        name = re.sub(r'\\texttt\{([^}]+)\}', r'\1', name.strip())
        name = name.replace(' (Ours)', '').replace(r'$^\dagger$', '')
        data.setdefault(name, []).extend(float(re.sub('[^0-9.-]', '', x)) for x in values)
    assert len(data) == 14 and all(len(v) == 22 for v in data.values())
    ranks = {name: [] for name in data}
    for j, column in enumerate(zip(*data.values())):
        ordered = sorted(column, reverse=j in range(8, 12) or j >= 16)
        for name, value in zip(data, column):
            ranks[name].append(ordered.index(value) + (ordered.count(value) + 1) / 2)
    return ranks


def draw():
    # Use the approved single-column heatmap with separate task and overall ranks.
    from matplotlib.colors import LinearSegmentedColormap
    cv = Canvas(79, 68, family='serif', size=SZ_BODY)
    setup_unified_font()
    for font in (ROOT / 'assets/shared/fonts').glob('DejaVuSerif*.ttf'):
        font_manager.fontManager.addfont(str(font))
    rcParams.update({'font.family':'DejaVu Serif', 'svg.fonttype':'none'})
    ink, blue = '#17293A', '#175689'
    scale = LinearSegmentedColormap.from_list('rank', ['#104879','#3778A5','#C9E2EF','#F6F8FA'])
    xs = [40, 50.6, 61.2, 73.5]
    cv.text(.3,65.8,'Encoder',SZ_HEAD,ink,'bold','left')
    for x, label, count in zip(xs,['Spatial','Force','Predict.','Overall'],[8,4,10,22]):
        cv.text(x,65.8,label,SZ_BODY,ink,'bold')
        cv.text(x,62.9,f'{count} cols.',SZ_SUB,'#52677B')
    cv.text(.3,62.9,'Mean rank · lower is better',SZ_SUB,'#52677B',ha='left')
    rows = sorted((mean(v), name, v) for name,v in column_ranks().items())
    for i,(avg,name,v) in enumerate(rows):
        y = 59.1 - i*4.36
        ours = name.startswith('TouchDojo')
        cv.text(.3,y,name,SZ_SUB,blue if ours else ink,'bold' if ours else 'normal','left')
        for x,val in zip(xs,[mean(v[:8]),mean(v[8:12]),mean(v[12:]),avg]):
            c = scale((val-1)/13)
            cv.ax.add_patch(Rectangle((x-5.15,y-2.04),10.30,4.08,fc=c,ec='none'))
            cv.text(x,y,f'{val:.2f}',SZ_BODY,'white' if val<5.7 else ink,
                    'bold' if x==xs[-1] else 'normal')
    assert not cv.overlaps() and not cv.text_overlaps() and not cv.wire_crossings()
    # Keep the heatmap as an alternative now that compact V2 is in the paper.
    (ROOT/'assets/fig8').mkdir(parents=True, exist_ok=True)
    cv.save(str(ROOT/'assets/fig8/rank_matrix'),formats=('png','svg'))


if __name__ == "__main__":
    draw()
