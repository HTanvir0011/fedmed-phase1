"""Assemble the submission folder from already compiled outputs: manuscript and supplement PDFs, the flat LaTeX zip,
the cover letter, and each figure as vector PDF plus a 600-dpi PNG. Compiling and the empty-folder zip test are run
from bash (MiKTeX does not start from a Python subprocess on this machine): see package.sh. Usage: python package.py"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(r'C:\RR AA\paper_springer')
MS, SUP, SUB = ROOT / 'manuscript', ROOT / 'supplementary', ROOT / 'submission'
FIGS = [f'Fig{k}.pdf' for k in range(1, 10)]
SUB.mkdir(exist_ok=True)
(SUB / 'Figures').mkdir(exist_ok=True)

shutil.copy(MS / 'main.pdf', SUB / 'FedCLASP_Manuscript.pdf')
shutil.copy(SUP / 'supplementary.pdf', SUB / 'FedCLASP_Supplementary_Information.pdf')
# the anonymised code for the reviewers (revision/build_release.py), under the name the code availability statement gives
shutil.copy(ROOT / 'revision' / 'release' / 'FedCLASP-review.zip', SUB / 'FedCLASP_Supplementary_Code.zip')
files =['main.tex', 'main.bbl', 'references.bib', 'sn-jnl.cls', 'sn-mathphys-num.bst'] + FIGS
with zipfile.ZipFile(SUB / 'FedCLASP_LaTeX_source.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(MS / f, f)  # flat: no folders inside the zip
for f in FIGS:
    shutil.copy(MS / f, SUB / 'Figures' / f)
    page = pdfium.PdfDocument(str(MS / f))[0]
    page.render(scale=600 / 72).to_pil().convert('RGB').save(SUB / 'Figures' / f.replace('.pdf', '.png'), dpi=(600, 600))
subprocess.run([sys.executable, str(ROOT / 'figures_src' / 'make_cover_letter.py'), str(SUB / 'FedCLASP_Cover_Letter.docx')],
               check=True)
print('\n'.join(sorted(f'{p.stat().st_size // 1024:6d} KB  {p.relative_to(SUB)}' for p in SUB.rglob('*') if p.is_file())))
