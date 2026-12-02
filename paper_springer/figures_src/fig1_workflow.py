"""Fig. 1, study workflow, drawn in PowerPoint (python-pptx) and exported to vector PDF.
White panels with coloured borders; colour fills only on the smallest elements (chips, icons, dots); real CT images.
Usage: <python with python-pptx> fig1_workflow.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402

from pptx_kit import INK, LINE, MUTED, NPG, Slide, export  # noqa: E402

HERE = Path(__file__).parent
A = HERE / 'assets'
OUT = HERE.parent / 'manuscript'
W, H = 174, 74
GROUPS = ['musculoskeletal', 'neuro', 'thorax', 'thoracic_vessels', 'abdomen', 'abdominal_vessels']
GCOL = [NPG['brown'], NPG['greyblue'], NPG['cyan'], NPG['navy'], NPG['teal'], NPG['red']]
STAGE = [NPG['navy'], NPG['red'], NPG['teal'], NPG['brown']]
labels = json.loads((HERE.parent / 'notes' / 'data_tables.json').read_text())['labels']

s = Slide(W, H)
pw, gap, top, ph = 38.5, 6.0, 1.0, 72.0
X = [1 + k * (pw + gap) for k in range(4)]
titles = ['Federations', 'Federated training', 'Evaluation', 'Failure analysis']
for k, (x, t) in enumerate(zip(X, titles)):
    s.box(x, top, pw, ph, line=STAGE[k], lw=1.0, rounding=0.04)
    s.oval(x + 2.2, top + 2.2, 4.2, 4.2, fill=STAGE[k])
    s.text(x + 2.2, top + 2.2, 4.2, 4.2, str(k + 1), size=7, color='FFFFFF', bold=True)
    s.text(x + 7.6, top + 2.0, pw - 9, 4.6, t, size=8, color=STAGE[k], bold=True, align='l')
    if k < 3:
        s.arrow(x + pw + 0.9, top + ph / 2, x + pw + gap - 0.9, top + ph / 2, color=MUTED, lw=1.25)


def chips(x, y, annotated, size=1.45, gapc=0.22):
    for g, (name, col) in enumerate(zip(GROUPS, GCOL)):
        on = annotated.get(name, 0) > 0
        s.rect(x + g * (size + gapc), y, size, size, fill=col if on else 'FFFFFF', line=col if on else LINE, lw=0.4)
    return 6 * size + 5 * gapc


# ---- 1 Federations
x0 = X[0]
s.text(x0 + 2.5, 9.0, pw - 5, 3.5, 'S-A  one dataset, three sites', size=6.8, color=MUTED, align='l')
for j, (site, tag) in enumerate([('J', 'J  adults'), ('other', 'O  adults'), ('unknown', 'U  children')]):
    xx = x0 + 3.0 + j * 11.6
    s.picture(A / f'ct_{site}.png', xx, 13.2, 10.2, 10.2)
    s.text(xx - 1, 23.8, 12.2, 3.0, tag, size=6.5, color=INK)
    chips(xx + 0.25, 27.3, labels['P1'][site])
s.line(x0 + 3, 32.6, x0 + pw - 3, 32.6, color='D9D9D9', lw=0.5)
s.text(x0 + 2.5, 34.0, pw - 5, 3.5, 'S-B  four datasets', size=6.8, color=MUTED, align='l')
for j, (ds, tag) in enumerate([('totalseg', 'TotalSeg.'), ('amos', 'AMOS'), ('kits23', 'KiTS23'), ('pediatric', 'Ped-CT')]):
    xx = x0 + 3.0 + j * 8.8
    s.shape(MSO_SHAPE.CAN, xx + 1.6, 38.6, 5.4, 6.4, fill='FFFFFF', line=NPG['navy'], lw=0.7)
    s.text(xx - 0.6, 45.8, 9.8, 3.0, tag, size=6.3, color=INK)
    chips(xx + 0.75, 49.4, labels['SB'][ds], size=1.05, gapc=0.16)
s.line(x0 + 3, 54.4, x0 + pw - 3, 54.4, color='D9D9D9', lw=0.5)
s.text(x0 + 2.5, 56.2, pw - 5, 7.0, '117 structures\neach site annotates only some', size=6.8, color=INK)
for g, col in enumerate(GCOL):
    s.rect(x0 + 10.2 + g * 3.2, 65.2, 2.0, 2.0, fill=col, line=col, lw=0.4)
s.text(x0 + 2.5, 68.2, pw - 5, 3.2, 'six anatomical groups', size=6.2, color=MUTED)

# ---- 2 Federated training
x0 = X[1]
cx = x0 + pw / 2
for i in range(3):
    s.shape(MSO_SHAPE.ROUNDED_RECTANGLE, cx - 4.0, 9.0 + i * 1.9, 8.0, 1.45, fill=NPG['greyblue'], rounding=0.3)
s.text(cx + 5.0, 9.6, 14.0, 5.0, 'server\naverages', size=6.2, color=MUTED, align='l')
for j in range(3):
    ccx = x0 + 7.0 + j * 12.25
    s.line(cx, 15.6, ccx, 24.4, color=MUTED, lw=0.7, head='triangle', tail='triangle')
    s.oval(ccx - 3.0, 24.8, 6.0, 6.0, fill='FFFFFF', line=NPG['red'], lw=0.8)
    s.shape(MSO_SHAPE.CROSS, ccx - 1.45, 26.35, 2.9, 2.9, fill=NPG['red'], rounding=0.3)
s.text(x0 + 2, 31.8, pw - 4, 3.0, 'sites train on their own labels', size=6.5, color=MUTED)
s.line(x0 + 3, 36.6, x0 + pw - 3, 36.6, color='D9D9D9', lw=0.5)
# 2D track: a stack of slices
for i in range(3):
    s.rect(x0 + 3.2 + i * 0.9, 40.0 + i * 0.9, 7.0, 7.0, fill='FFFFFF', line=NPG['red'], lw=0.6)
s.picture(A / 'ct_main.png', x0 + 5.05, 41.85, 6.95, 6.95)
s.text(x0 + 13.6, 39.4, pw - 15.0, 3.2, '2D  SAM + LoRA', size=6.8, color=INK, bold=True, align='l')
s.text(x0 + 13.6, 42.8, pw - 15.0, 6.5, 'FedCLASP and\n11 baselines', size=6.5, color=MUTED, align='l')
# 3D track: a cube
s.shape(MSO_SHAPE.CUBE, x0 + 3.6, 53.0, 8.2, 8.2, fill='FFFFFF', line=NPG['navy'], lw=0.7)
s.text(x0 + 13.6, 52.8, pw - 15.0, 3.2, '3D  nnU-Net', size=6.8, color=INK, bold=True, align='l')
s.text(x0 + 13.6, 56.2, pw - 15.0, 6.5, 'FedAvg-3D and\nConDistFL-3D', size=6.5, color=MUTED, align='l')
s.text(x0 + 2, 66.4, pw - 4, 3.2, 'three seeds per method', size=6.5, color=MUTED)

# ---- 3 Evaluation
x0 = X[2]
labs = ['oracle\nboxes', 'one\n3D box', 'auto-\nmatic']
for j in range(3):
    xx = x0 + 3.0 + j * 11.6
    s.picture(A / 'ct_main.png', xx, 11.6, 10.2, 10.2)
    if j == 0:  # tight per-structure boxes (liver, spleen, vertebra) drawn on the slice
        for (bx, by, bw, bh, c) in [(0.6, 2.4, 4.6, 4.8, NPG['teal']), (6.6, 3.6, 2.8, 3.4, NPG['teal']),
                                    (4.1, 6.6, 2.0, 2.3, NPG['teal'])]:
            s.rect(xx + bx, 11.6 + by, bw, bh, line=c, lw=0.7)
    if j == 1:
        s.rect(xx + 0.4, 11.6 + 1.8, 9.4, 7.6, line=NPG['navy'], lw=0.8, dash=True)
    s.text(xx - 1, 22.5, 12.2, 6.0, labs[j], size=6.5, color=INK, anchor='t')
s.line(x0 + 4.0, 29.4, x0 + 23.8, 29.4, color=MUTED, lw=0.5)
s.line(x0 + 27.2, 29.4, x0 + 35.4, 29.4, color=MUTED, lw=0.5)
s.text(x0 + 3.0, 29.9, 21.8, 3.0, 'prompted', size=6.2, color=MUTED)
s.text(x0 + 26.2, 29.9, 10.2, 3.0, 'no prompt', size=6.2, color=MUTED)
s.line(x0 + 3, 33.6, x0 + pw - 3, 33.6, color='D9D9D9', lw=0.5)
s.picture(A / 'ct_main_overlay.png', x0 + 3.0, 37.0, 14.0, 14.0)
s.text(x0 + 19.0, 37.0, pw - 20.0, 7.0, 'Dice and NSD\nper patient', size=6.5, color=INK, bold=True, align='l',
       anchor='t')
s.text(x0 + 19.0, 44.6, pw - 20.0, 7.0, 'S-A: 109 CTs\nS-B: 339 CTs', size=6.5, color=MUTED, align='l', anchor='t')
s.line(x0 + 3, 55.0, x0 + pw - 3, 55.0, color='D9D9D9', lw=0.5)
s.text(x0 + 2, 57.0, pw - 4, 10.0, 'paired Wilcoxon tests\nbootstrap 95% CIs\nHolm correction', size=6.5, color=MUTED)

# ---- 4 Failure analysis
x0 = X[3]
s.text(x0 + 2.5, 9.0, pw - 5, 3.2, 'where is the gap?', size=6.8, color=INK, bold=True, align='l')
bx, by, bw = x0 + 3.0, 13.2, pw - 6.0
s.rect(bx, by, bw * 0.31, 3.2, fill=NPG['salmon'])
s.rect(bx + bw * 0.31, by, bw * 0.69, 3.2, fill=NPG['red'])
s.text(bx, by + 3.6, bw * 0.31, 3.0, 'presence', size=6.2, color=MUTED)
s.text(bx + bw * 0.31, by + 3.6, bw * 0.69, 3.0, 'localisation', size=6.2, color=MUTED)
s.line(x0 + 3, 22.6, x0 + pw - 3, 22.6, color='D9D9D9', lw=0.5)
s.text(x0 + 2.5, 24.2, pw - 5, 3.2, 'can a better localiser fix it?', size=6.8, color=INK, bold=True, align='l')
s.shape(MSO_SHAPE.CUBE, x0 + 3.2, 29.4, 6.6, 6.6, fill='FFFFFF', line=NPG['navy'], lw=0.7)
s.arrow(x0 + 10.6, 32.8, x0 + 13.6, 32.8, color=MUTED, lw=0.8)
s.rect(x0 + 14.2, 30.0, 6.4, 5.4, line=NPG['navy'], lw=0.8, dash=True)
s.arrow(x0 + 21.4, 32.8, x0 + 24.4, 32.8, color=MUTED, lw=0.8)
s.picture(A / 'ct_main_overlay.png', x0 + 25.0, 29.0, 7.6, 7.6)
s.text(x0 + 1.5, 37.2, 11, 3.0, '3D model', size=6.2, color=MUTED)
s.text(x0 + 11.8, 37.2, 11.2, 3.0, 'boxes', size=6.2, color=MUTED)
s.text(x0 + 22.8, 37.2, 12, 3.0, 'SAM masks', size=6.2, color=MUTED)
s.line(x0 + 3, 41.6, x0 + pw - 3, 41.6, color='D9D9D9', lw=0.5)
s.text(x0 + 2.5, 43.2, pw - 5, 3.2, 'controls', size=6.8, color=INK, bold=True, align='l')
s.text(x0 + 2.5, 46.6, pw - 5, 6.8, 'equal compute, disjoint labels,\nS-B label sets on S-A scans', size=6.3,
       color=MUTED, align='l', anchor='t')
s.line(x0 + 3, 54.4, x0 + pw - 3, 54.4, color='D9D9D9', lw=0.5)
s.text(x0 + 2.5, 56.0, pw - 5, 3.2, 'pre-specified decision rule', size=6.8, color=INK, bold=True, align='l')
for j in range(4):
    cxx = x0 + 6.0 + j * 8.2
    ok = j == 0
    s.oval(cxx - 2.6, 60.6, 5.2, 5.2, fill=NPG['teal'] if ok else NPG['red'])
    s.text(cxx - 2.6, 60.6, 5.2, 5.2, '✓' if ok else '✗', size=7.5, color='FFFFFF', bold=True,
           font='Segoe UI Symbol')
    s.text(cxx - 3.5, 66.3, 7.0, 3.0, f'C{j + 1}', size=6.2, color=MUTED)

p = s.save(HERE / 'Fig1_workflow.pptx')
export(p, OUT / 'Fig1.pdf', HERE / 'png' / 'Fig1.png', 2600)
print('ok')
