"""Figures changed in the revision (referee report of 7 Dec 2026), redrawn by make_data_figs.py: Fig. 8 gains the
TotalSegmentator boxes (rv6_sa_localiser) and Fig. 9a the compute-matched P2 controls (rv9_p2_compute), each once its
table exists. Written to paper_springer/revision/revised/ (PDF; PNG in png/), so the submitted manuscript's figures stay.
    python paper_springer/analysis_scripts/rv_figs.py [--out DIR]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'paper_springer/figures_src'))
import figstyle as fs  # noqa: E402
import make_data_figs as mdf  # noqa: E402

OUT = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else ROOT / 'paper_springer/revision/revised'


def save(fig, name):
    (OUT / 'png').mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(OUT / 'png' / f'{name}.png', bbox_inches='tight', pad_inches=0.02, dpi=200)
    fs.plt.close(fig)


if __name__ == '__main__':
    fs.save = save  # make_data_figs calls fs.save at draw time
    mdf.fig8()
    mdf.fig9()
    print('written:', OUT / 'Fig8.pdf', OUT / 'Fig9.pdf')
