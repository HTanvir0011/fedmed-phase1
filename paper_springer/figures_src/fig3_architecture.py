"""Fig. 3, FedCLASP architecture (the model only), drawn in PowerPoint and exported to vector PDF.
Network elements instead of a box chain: stacked encoder blocks, a LoRA bottleneck, token vectors, attention fans,
presence bars and the model's own coarse maps (assets from xai_assets.py). Colour fills only on the smallest elements:
trained parameters (red), class tokens (group colours), maps and bars. Frozen SAM parts are outlined in grey.
Usage: <python with python-pptx> fig3_architecture.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402

from pptx_kit import INK, MUTED, NPG, Slide, export  # noqa: E402

HERE = Path(__file__).parent
A = HERE / 'assets'
OUT = HERE.parent / 'manuscript'
W, H = 174, 96
FROZEN, TRAIN = '8C8C8C', NPG['red']
GCOL = [NPG['brown'], NPG['greyblue'], NPG['cyan'], NPG['navy'], NPG['teal'], NPG['red']]
s = Slide(W, H)


def label(x, y, w, txt, size=6.6, color=INK, bold=False, align='c', h=3.2, italic=False):
    s.text(x, y, w, h, txt, size=size, color=color, bold=bold, align=align, italic=italic)


# ------------------------------------------------------------------ top lane: SAM segmentation path
# input: three CT windows
for i, name in enumerate(['ct_main_bone', 'ct_main_lung', 'ct_main']):
    s.picture(A / f'{name}.png', 2.0 + i * 1.6, 10.0 + i * 1.6, 15.0, 15.0, line='FFFFFF', lw=0.5)
label(0.5, 28.6, 22, 'CT slice, 3 windows', size=6.3, color=MUTED)
s.arrow(21.6, 19.0, 25.0, 19.0, lw=0.9)
# patch tokens
for r in range(5):
    for c in range(5):
        s.rect(25.8 + c * 2.0, 14.0 + r * 2.0, 1.6, 1.6, fill='D6DCE8' if (r + c) % 2 else 'B9C3D9', line=None)
label(23.6, 25.4, 14.6, 'patches', size=6.3, color=MUTED)
s.arrow(36.4, 19.0, 39.4, 19.0, lw=0.9)
# encoder: 12 blocks, frozen weights with LoRA adapters (red)
ex0 = 40.0
for b in range(12):
    x = ex0 + b * 2.15
    s.shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, 9.5, 1.55, 19.0, fill='FFFFFF', line=FROZEN, lw=0.5, rounding=0.3)
    s.rect(x + 0.32, 11.0, 0.9, 1.6, fill=TRAIN)
    s.rect(x + 0.32, 24.6, 0.9, 1.6, fill=TRAIN)
label(ex0 - 1, 4.6, 27.5, 'image encoder, ViT-B', size=6.8, bold=True)
label(ex0 - 1, 29.0, 27.5, '12 blocks', size=6.3, color=MUTED)
s.arrow(66.4, 19.0, 69.6, 19.0, lw=0.9)
# image embedding: stacked planes
for i in range(4):
    s.shape(MSO_SHAPE.PARALLELOGRAM, 70.4 + i * 1.1, 11.0 + i * 1.6, 12.0, 9.0, fill='FFFFFF', line=NPG['navy'], lw=0.6)
label(68.6, 27.6, 18.5, 'embedding\n256×64×64', size=6.3, color=MUTED, h=6)
s.arrow(86.4, 17.6, 101.0, 17.6, lw=0.9)
# mask decoder: prompt tokens <-> image tokens, two-way attention
dx0, dy0 = 101.8, 6.5
s.box(dx0, dy0, 34.0, 25.0, line=NPG['navy'], lw=0.8, rounding=0.06)
label(dx0, dy0 + 0.6, 34.0, 'mask decoder', size=6.8, bold=True)
tok = [('FFFFFF', '8C8C8C'), ('FFFFFF', '8C8C8C'), (GCOL[4], GCOL[4]), ('FFFFFF', NPG['navy'])]
for i, (f, l) in enumerate(tok):
    s.oval(dx0 + 4.0, dy0 + 6.0 + i * 4.3, 3.0, 3.0, fill=f, line=l, lw=0.6)
for r in range(4):
    for c in range(3):
        s.oval(dx0 + 22.0 + c * 3.4, dy0 + 6.0 + r * 4.3, 2.2, 2.2, fill='FFFFFF', line=NPG['navy'], lw=0.5)
for i in range(4):
    for r in range(4):
        s.line(dx0 + 7.2, dy0 + 7.5 + i * 4.3, dx0 + 21.8, dy0 + 7.1 + r * 4.3, color='C8C8C8', lw=0.35)
s.rect(dx0 + 12.9, dy0 + 5.2, 1.0, 1.8, fill=TRAIN)
s.rect(dx0 + 14.6, dy0 + 5.2, 1.0, 1.8, fill=TRAIN)
label(dx0 + 0.2, dy0 + 22.4, 10.0, 'prompt\ntokens', size=6.0, color=MUTED, h=5)
label(dx0 + 20.0, dy0 + 22.4, 12.6, 'image\ntokens', size=6.0, color=MUTED, h=5)
s.arrow(dx0 + 34.6, 19.0, dx0 + 38.4, 19.0, lw=0.9)
# output
s.picture(A / 'xai_auto_abdomen.png', 141.0, 8.0, 21.0, 21.0, line='FFFFFF')
label(138.6, 29.6, 26.0, 'automatic masks', size=6.3, color=MUTED)

# ------------------------------------------------------------------ bottom left: LoRA inside every block
lx, ly = 2.0, 42.0
s.box(lx, ly, 45.0, 44.0, line='BFBFBF', lw=0.7, rounding=0.05, dash=True)
label(lx, ly + 1.0, 45.0, 'LoRA in each adapted layer', size=6.8, bold=True)
s.line(ex0 + 1, 28.5, lx + 22, ly, color='BFBFBF', lw=0.5, dash=True)
s.arrow(lx + 3.0, ly + 22.0, lx + 8.0, ly + 22.0, lw=0.8)
s.rect(lx + 8.5, ly + 9.0, 13.0, 13.0, fill='FFFFFF', line=FROZEN, lw=0.7)
label(lx + 8.5, ly + 13.2, 13.0, 'W₀', size=8, color=MUTED, italic=True, h=4)
label(lx + 8.5, ly + 17.0, 13.0, 'frozen', size=6.0, color=MUTED)
s.shape(MSO_SHAPE.TRAPEZOID, lx + 9.0, ly + 25.0, 6.0, 6.0, fill=TRAIN, rot=90)
s.shape(MSO_SHAPE.TRAPEZOID, lx + 15.0, ly + 25.0, 6.0, 6.0, fill=TRAIN, rot=270)
label(lx + 8.4, ly + 31.6, 7.0, 'B', size=6.6, italic=True)
label(lx + 14.4, ly + 31.6, 7.0, 'A', size=6.6, italic=True)
label(lx + 8.4, ly + 35.0, 13.0, 'rank 8', size=6.0, color=MUTED)
s.oval(lx + 26.0, ly + 19.8, 4.4, 4.4, fill='FFFFFF', line=INK, lw=0.6)
label(lx + 26.0, ly + 19.8, 4.4, '+', size=8, h=4.4)
s.line(lx + 21.5, ly + 15.5, lx + 28.2, ly + 19.8, color=MUTED, lw=0.7)
s.line(lx + 21.0, ly + 28.0, lx + 28.2, ly + 24.2, color=MUTED, lw=0.7)
s.line(lx + 6.5, ly + 22.0, lx + 6.5, ly + 28.0, color=MUTED, lw=0.7)
s.line(lx + 6.5, ly + 28.0, lx + 9.3, ly + 28.0, color=MUTED, lw=0.7)
s.arrow(lx + 30.6, ly + 22.0, lx + 35.0, ly + 22.0, lw=0.8)
label(lx + 1.0, ly + 38.6, 43.0, 'attention Q, V and both MLP layers;\ndecoder Q, V (rank 4)', size=6.0, color=MUTED, h=5)

# ------------------------------------------------------------------ bottom right: presence and coarse localisation
hx = 52.0
label(hx, 37.6, 30.0, 'self-prompting head', size=6.8, bold=True, align='l')
# class tokens
for i in range(8):
    y = 44.0 + i * 3.3
    for j in range(5):
        s.rect(hx + j * 1.45, y, 1.25, 2.4, fill=GCOL[(i + j) % 6] if j == 0 else 'FFFFFF', line=GCOL[i % 6], lw=0.4)
label(hx - 1.0, 70.8, 10.0, '⋮', size=7, color=MUTED)
label(hx - 3.5, 75.2, 15.0, 'class tokens\n117 × 256', size=6.0, color=MUTED, h=5)
# queries -> keys attention fan (neurons)
qx, kx = hx + 13.5, hx + 31.0
for i in range(6):
    s.oval(qx, 45.2 + i * 4.4, 2.4, 2.4, fill=GCOL[i % 6], line=GCOL[i % 6], lw=0.4)
for r in range(6):
    for c in range(2):
        s.oval(kx + c * 3.0, 45.2 + r * 4.4, 2.0, 2.0, fill='FFFFFF', line=NPG['navy'], lw=0.5)
for i in range(6):
    for r in range(6):
        s.line(qx + 2.4, 46.4 + i * 4.4, kx, 46.2 + r * 4.4, color='CFCFCF', lw=0.3)
s.arrow(hx + 7.6, 58.0, qx - 0.6, 58.0, lw=0.7)
label(qx - 4.0, 72.6, 12.0, 'class\nqueries', size=6.0, color=MUTED, h=5)
label(kx - 3.0, 72.6, 12.0, 'image\ntokens', size=6.0, color=MUTED, h=5)
s.line(84.0, 31.2, kx + 2.5, 44.6, color='BFBFBF', lw=0.6, dash=True)
# presence bars
px = hx + 41.5
vals = [0.92, 0.12, 0.81, 0.05, 0.66, 0.08, 0.95, 0.22, 0.03, 0.71]
for i, v in enumerate(vals):
    s.rect(px + i * 1.55, 62.0 - 14.0 * v, 1.15, 14.0 * v, fill=GCOL[i % 6] if v > 0.3 else 'D9D9D9')
s.line(px - 0.6, 62.0 - 14.0 * 0.3, px + 15.6, 62.0 - 14.0 * 0.3, color=INK, lw=0.6, dash=True)
s.line(px - 0.6, 62.0, px + 15.6, 62.0, color=INK, lw=0.5)
label(px - 1.0, 62.6, 18.0, 'presence', size=6.3, color=MUTED)
label(px + 15.8, 57.0, 6.0, '0.3', size=5.8, color=MUTED, align='l')
s.arrow(kx + 5.6, 52.0, px - 1.2, 52.0, lw=0.7)
# coarse maps (the model's own, from the trained checkpoint)
cx = hx + 41.5
for i, name in enumerate(['liver', 'kidney', 'vertebra']):
    s.picture(A / f'xai_map_{name}.png', cx + i * 10.2, 69.0, 9.4, 9.4, line='FFFFFF')
label(cx - 1.0, 79.2, 32.0, 'coarse maps 64 × 64', size=6.3, color=MUTED)
s.arrow(kx + 5.6, 64.0, cx - 1.2, 72.0, lw=0.7)
# box from the coarse map, sent to the decoder
bx = hx + 76.0
s.picture(A / 'xai_box_liver.png', bx, 64.0, 14.0, 14.0, line='FFFFFF')
label(bx - 2.0, 79.2, 18.0, 'box from map', size=6.3, color=MUTED)
s.arrow(cx + 30.4, 73.5, bx - 0.6, 71.0, lw=0.7)
s.elbow([(bx + 7.0, 63.4), (bx + 7.0, 40.0), (dx0 - 3.0, 40.0), (dx0 - 3.0, dy0 + 16.1), (dx0 + 3.7, dy0 + 16.1)],
        color=NPG['red'], lw=0.9)
label(bx - 24.0, 40.6, 30.0, 'box + class token → prompt', size=6.0, color=NPG['red'], align='l')
# legend
s.rect(52.0, 88.4, 2.4, 2.4, fill=TRAIN)
label(55.2, 88.2, 14.0, 'trained', size=6.2, color=MUTED, align='l')
s.rect(68.0, 88.4, 2.4, 2.4, fill='FFFFFF', line=FROZEN, lw=0.6)
label(71.2, 88.2, 22.0, 'frozen SAM', size=6.2, color=MUTED, align='l')
for g, col in enumerate(GCOL):
    s.rect(92.0 + g * 2.8, 88.4, 2.0, 2.4, fill=col)
label(110.0, 88.2, 40.0, 'class tokens by anatomical group', size=6.2, color=MUTED, align='l')

p = s.save(HERE / 'Fig3_architecture.pptx')
export(p, OUT / 'Fig3.pdf', HERE / 'png' / 'Fig3.png', 2600)
print('ok')
