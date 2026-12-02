# Builds the FedCLASP research proposal PDF: python fedclasp_proposal.py <figure dir> <output pdf>
import os
import sys
from pathlib import Path

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DATE = '14 November 2026'
TTF = Path(matplotlib.__file__).parent / 'mpl-data' / 'fonts' / 'ttf'
for name, f in [('DV', 'DejaVuSans.ttf'), ('DV-B', 'DejaVuSans-Bold.ttf'), ('DV-I', 'DejaVuSans-Oblique.ttf'),
                ('DV-BI', 'DejaVuSans-BoldOblique.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(TTF / f)))
pdfmetrics.registerFontFamily('DV', normal='DV', bold='DV-B', italic='DV-I', boldItalic='DV-BI')

INK, MUTED, ACCENT, LIGHT, RULE = (colors.HexColor(c) for c in ('#1f2933', '#52606d', '#1d4f91', '#eef2f7', '#cbd2d9'))
WIDTH = A4[0] - 4 * cm
S = {
    'title': ParagraphStyle('title', fontName='DV-B', fontSize=17.5, leading=22, textColor=INK, spaceAfter=4),
    'sub': ParagraphStyle('sub', fontName='DV', fontSize=10.5, leading=14, textColor=ACCENT, spaceAfter=5),
    'meta': ParagraphStyle('meta', fontName='DV', fontSize=8, leading=11, textColor=MUTED, spaceAfter=9),
    'h1': ParagraphStyle('h1', fontName='DV-B', fontSize=12.5, leading=16, textColor=ACCENT, spaceBefore=11, spaceAfter=5,
                         keepWithNext=1),
    'h2': ParagraphStyle('h2', fontName='DV-B', fontSize=9.8, leading=13, textColor=INK, spaceBefore=7, spaceAfter=3,
                         keepWithNext=1),
    'body': ParagraphStyle('body', fontName='DV', fontSize=8.7, leading=12.4, textColor=INK, spaceAfter=5, alignment=TA_LEFT),
    'cell': ParagraphStyle('cell', fontName='DV', fontSize=7.4, leading=9.8, textColor=INK),
    'head': ParagraphStyle('head', fontName='DV-B', fontSize=7.4, leading=9.8, textColor=colors.white),
    'cap': ParagraphStyle('cap', fontName='DV-I', fontSize=7.7, leading=10.4, textColor=MUTED, spaceBefore=3, spaceAfter=9),
    'note': ParagraphStyle('note', fontName='DV', fontSize=7.6, leading=10.2, textColor=MUTED, spaceAfter=3),
    'box': ParagraphStyle('box', fontName='DV', fontSize=8.4, leading=11.8, textColor=INK, leftIndent=8, rightIndent=8,
                          spaceBefore=4, spaceAfter=6, backColor=LIGHT, borderPadding=(6, 6, 6, 6)),
}
story = []


def h1(t):
    story.append(Paragraph(t, S['h1']))


def h2(t):
    story.append(Paragraph(t, S['h2']))


def p(t, style='body'):
    story.append(Paragraph(t, S[style]))


def bullets(items, numbered=False):
    story.append(ListFlowable([ListItem(Paragraph(t, S['body']), leftIndent=12) for t in items],
                              bulletType='1' if numbered else 'bullet', start='1' if numbered else '•',
                              bulletFontName='DV', bulletFontSize=8.4, leftIndent=12, bulletColor=ACCENT))


def heading():
    """Pop the headings that end the story (KeepTogether ignores keepWithNext), to keep them with what follows."""
    out = []
    while story and isinstance(story[-1], Paragraph) and getattr(story[-1].style, 'keepWithNext', 0):
        out.insert(0, story.pop())
    return out


def table(rows, widths, head=True, zebra=True):
    data = [[Paragraph(str(c), S['head'] if head and i == 0 else S['cell']) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=1 if head else 0, hAlign='LEFT')
    style = [('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEBELOW', (0, 0), (-1, -1), 0.4, RULE),
             ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4),
             ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]
    if head:
        style.append(('BACKGROUND', (0, 0), (-1, 0), ACCENT))
    if zebra:
        style += [('BACKGROUND', (0, i), (-1, i), LIGHT) for i in range(2 if head else 1, len(rows), 2)]
    t.setStyle(TableStyle(style))
    if len(rows) <= 11:
        story.append(KeepTogether(heading() + [t, Spacer(1, 6)]))
    else:
        story.extend([t, Spacer(1, 6)])


def figure(path, caption, width=1.0):
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width * WIDTH, height=width * WIDTH * h / w)
    story.append(KeepTogether(heading() + [img, Paragraph(caption, S['cap'])]))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('DV', 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, f'FedCLASP research proposal v1.0 · {DATE} · draft for supervisor review')
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f'page {doc.page}')
    canvas.setStrokeColor(RULE)
    canvas.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
    canvas.restoreState()


# ------------------------------------------------------------------ title
p('FedCLASP: federated, label-aware adaptation of a segmentation foundation model for automatic whole-body CT '
  'segmentation', 'title')
p('Research proposal v1.0 · redesign of Phase 2 after the supervisor’s review of BranchFed-LoRA', 'sub')
p(f'{DATE} · Prepared by: [your name] · Supervisor: [supervisor name] · FedCLASP = Federated Class-token, Label-Aware '
  'Self-Prompting (working title; no published method uses the name as of this date) · Phase 1 (the FedMed-LoRA '
  'reproduction) continues unchanged and becomes the baseline study', 'meta')
table([['', 'At a glance'],
       ['Problem', 'Hospitals want one <b>automatic</b> model for the whole body but cannot pool scans. Each annotates '
                   'different structures (label sets of 1 to 117 structures), serves a different population and uses '
                   'different scanners or modalities. The standard tool, TotalSegmentator, falls from 0.93 Dice on '
                   'adults to <b>0.72 on children</b>. Federated foundation-model methods assume one shared label set '
                   'and boxes taken from the ground truth; with realistic boxes our reproduction drops from 0.89 to 0.59.'],
       ['Idea', 'Make the <b>class prompt the unit of federation</b>. A learnable token per structure tells SAM what to '
                'segment; each site trains only the structures it annotates; tokens are averaged only over the sites '
                'that annotate them and losses are reweighted by annotation frequency, which makes the aggregate an '
                'unbiased estimate of training with every label; the round’s global model distils the structures a '
                'site does not annotate; at deployment the model prompts itself, so no human box is needed.'],
       ['Claims to test', 'Fully automatic segmentation of 117 structures from partially labelled sites; at least '
                          '<b>2 Dice points over FedMed-LoRA (FedAvg)</b> under partial labels (primary endpoint, '
                          'pre-registered); a smaller paediatric gap than TotalSegmentator; generalisation to unseen sites.'],
       ['Data', 'TotalSegmentator CT v3 (1,939 scans, 117 structures, real institutions, 291 children), TotalSegmentator '
                'MRI v3 (1,296 scans, 50 structures), AMOS CT + MRI (China, 15), Pediatric-CT-SEG (USA, 359 children, '
                '29), KiTS23 (USA); CHAOS (Turkey) as an unseen site. The core is CC BY 4.0, so the splits can be '
                'released.'],
       ['Venue', 'Medical Image Analysis (first choice) or IEEE Transactions on Medical Imaging.'],
       ['Time, compute', '16 weeks, submission by 7 March 2027; about 1,800–2,200 T4 GPU-hours, which fits the GPU '
                         'time available to the project.']],
      [0.15, 0.85])

# ------------------------------------------------------------------ 1 why redesign
h1('1  Why Phase 2 was redesigned')
p('The review judged BranchFed-LoRA too simple to carry a Q1 contribution. Two independent checks, our own Phase 1 '
  'results and a literature search across four areas (14 November 2026), agree with that judgement and point to a '
  'stronger problem.')
h2('1.1  What Phase 1 shows')
figure(FIG / 'fig_evidence.png', 'Figure 1. Phase 1 test results (109 scans of the official TotalSegmentator v3 test '
       'split, none of them seen by the released TotalSegmentator model). a: centralised Dual-LoRA SAM (seed 0) with '
       'box prompts of decreasing quality; the dashed line is TotalSegmentator, which needs no prompt. b: children '
       '(new in v3) against the 65 adults held out in dataset v2.', width=0.95)
bullets([
    '<b>Ground-truth prompts hide the real difficulty.</b> Dice per patient is 0.892 with boxes taken from the reference '
    'mask, 0.815 when each box corner moves by up to 10 px, and 0.586 with one 3D box per structure and scan, the '
    'cheapest realistic prompt. TotalSegmentator reaches 0.885 with no prompt at all.',
    '<b>Adult institutions in TotalSegmentator differ little.</b> FedAvg is about 0.8 points below centralised training '
    'at every site (J 0.894 vs 0.902; other institutes 0.906 vs 0.913). Personalisation, the core of BranchFed-LoRA, '
    'has little room to gain here.',
    '<b>Population is the shift that matters.</b> On the 20 test children TotalSegmentator scores 0.719 ± 0.135 against '
    '0.927 on unseen adults; Chatterjee et al. [10] report the same on 359 external children (0.73; adrenal glands '
    '0.35–0.41, duodenum 0.47). Adapted SAM loses 6–7 points, though with oracle boxes.',
    '<b>Slice-wise boxes fail on small and thin structures.</b> Even with oracle boxes, TotalSegmentator beats '
    'Dual-LoRA by 6–8 points on the adrenal glands, pulmonary and portal veins, C6 and the subclavian arteries.'])
h2('1.2  What the literature shows')
bullets([
    '<b>Choosing which LoRA parts to share is taken.</b> IAT [14] (ICML 2026) derives, for SAM ViT-B on medical '
    'segmentation, which LoRA factor to share under which shift, with theory, and benchmarks eight federated-LoRA '
    'methods; FedSA-LoRA, PFAdapter, FedTreeLoRA and HiLoRA [31–33] fix other splits.',
    '<b>Exact aggregation is saturated:</b> at least 14 papers, and DEeR [34] already applies it to SAM-Med2D.',
    '<b>Class tokens alone are not new:</b> SAMCT [26] prompts SAM with a class indicator for 118 objects, and MaskSAM '
    '[27] combines generated boxes with class tokens. Both are centralised.',
    'So BranchFed-LoRA’s three components (branch split, exact aggregation, class tokens) are each covered. The '
    'redesign keeps them only as baselines or ablations.'])

# ------------------------------------------------------------------ 2 state of the art
h1('2  State of the art and gaps')
h2('2.1  Federated learning (FL) with segmentation foundation models (all federations simulated)')
table([['Work', 'What is federated', 'Prompts', 'Label sets', 'Data, sites'],
       ['FedMed-LoRA [1], C&amp;IS 2026', 'attention + MLP LoRA of SAM ViT-B', 'ground-truth boxes', 'one set',
        'FLARE22, Synapse'],
       ['FedFMS [11], MICCAI 2024', 'all SAM weights, or adapters', 'none', 'one set', '2D prostate, brain, nuclei, fundus'],
       ['FLAP-SAM [12], MICCAI-W 2024', 'Q/V LoRA, encoder + decoder', 'fixed point grid', 'one set',
        'Fed-KiTS CT (6), 2.5D'],
       ['pFedSAM [13], ICASSP 2026', 'global LoRA; local experts', 'none', 'one set', '2D prostate, fundus'],
       ['IAT [14], ICML 2026', 'LoRA factors split by module, with theory', 'not stated', 'one set', '2D nuclei, fundus'],
       ['Fed-GPL [15], npj Digit Med 2026', 'prompt generator + decoder', 'boxes + generated', 'one set', '2D polyp, prostate'],
       ['DSFedMed [16], AAAI 2026', 'TinySAM clients, server distillation', 'not stated', 'one set',
        '2D; CHAOS CT vs MRI (2 clients)'],
       ['Fed3D-KDNet [17], IEEE Access 2025', 'SAM 3D adapters, two-way distillation', 'automatic generator',
        '<b>partial</b>', 'BTCV-scale abdominal CT; abstract only'],
       ['<b>FedCLASP (this work)</b>', 'encoder + decoder LoRA, class tokens', '<b>self-generated</b>',
        '<b>partial, 1–117</b>', '<b>3D CT + MRI, real institutions, adults + children</b>']],
      [0.21, 0.24, 0.14, 0.11, 0.30])
h2('2.2  Federated segmentation with partial labels (all with U-Net-type networks trained from scratch)')
table([['Work', 'Mechanism for unlabelled structures', 'Classes', 'Cost grows with'],
       ['Fed-MENU [18], TMI 2023', 'one encoder per organ, trained only by sites that label it', '5', 'organs'],
       ['ConDistFL [19], MICCAI-W 2023', 'marginal loss + distillation from the global model', '≤ 4', '–'],
       ['FedIOD [20], JBHI 2024', 'pseudo-full labels from inter-organ dependencies', 'abdominal', 'organs'],
       ['Kim et al. [21], MedIA 2024; TMI 2025', 'distillation from global and per-organ teachers', '7',
        'organs × sites'],
       ['FUNAvg [22], MICCAI 2024', 'site heads weighted by uncertainty', 'abdominal', 'sites'],
       ['FedMust [23], MICAD 2026', 'one teacher federation per organ, then a student', '4', 'organs']],
      [0.27, 0.43, 0.12, 0.18])
h2('2.3  Many-class and automatic models')
p('Many-class and automatic models are all trained centrally: MultiTalent (47 classes) [24], CLIP-driven Universal '
  'Model (31) [25], SAT (497, text prompts) [28], SegVol (200+) [29], VISTA3D (127; automatic mode matches nnU-Net, '
  '0.711 vs 0.718) [30], SAMCT (118, 2D) [26]; every automatic SAM variant verified reports 15 classes or fewer, '
  'except SAMCT. No published work uses TotalSegmentator v3 yet, and none builds federated sites from '
  'TotalSegmentator’s institution, scanner or age metadata.')
h2('2.4  Gaps this proposal targets')
table([['Gap', 'Evidence'],
       ['<b>G1</b> No federated adaptation of a promptable foundation model across sites with different label sets at '
        'scale', 'All federated foundation-model work uses one shared label set (≤ 30 structures); partial-label '
        'methods use U-Nets with ≤ 7 organs and per-organ teachers or encoders; the one exception, Fed3D-KDNet, is '
        'BTCV-scale.'],
       ['<b>G2</b> Ground-truth prompts inflate results; no automatic prompting learned across sites',
        'FL work uses ground-truth boxes, a point grid or no prompt; no study of the oracle-to-automatic gap over 100+ '
        'structures; ours drops 0.892 → 0.586.'],
       ['<b>G3</b> No real heterogeneity', 'Federations are public datasets used as clients, mostly small 2D '
                                          'benchmarks; none uses a large cohort’s real institutions or a paediatric '
                                          'population; TotalSegmentator fails on children (0.72).'],
       ['<b>G4</b> Two known failure modes unsolved at scale', 'Class collision between label sets (UFPS) and forgetting '
                                                              'of unlabelled organs (Kim et al.) are documented; fixes '
                                                              'cost one teacher per organ.'],
       ['<b>G5</b> Weak evaluation', 'Unseen-site tests, external cohorts, several seeds, statistics and calibration '
                                     'are rare in this literature.']],
      [0.40, 0.60])

# ------------------------------------------------------------------ 3 research questions
h1('3  Research questions and hypotheses')
table([['ID', 'Question', 'Hypothesis and test'],
       ['RQ1', 'How large is the gap between oracle and automatic prompts for an adapted SAM over 117 structures, and '
               'does class-token prompting close it?', 'Training with a prompt mix lifts 3D-box Dice from 0.586 to '
               '≥ 0.80, and self-prompting reaches ≥ 0.85 (centralised, validation; milestone M1). Reported per '
               'structure size and per age group.'],
       ['RQ2 (primary)', 'Under partial labels, does FedCLASP beat FedMed-LoRA (FedAvg) when both segment '
                         'automatically?', 'S-A, protocol P1: per-patient macro Dice over all 117 structures, mean of 3 '
                         'seeds, two-sided paired Wilcoxon over the 109 test patients; success if p &lt; 0.05 and the '
                         'mean gain ≥ 2.0 points.'],
       ['RQ3', 'Do C2 and C3 act as the theory predicts?', 'FedAvg shrinks a class token’s update by the share π_c '
               'of its annotators (measured); reweighting helps rarely annotated structures most; distillation reduces '
               'forgetting of unannotated structures (S-A has the full reference for every class at every site).'],
       ['RQ4', 'Does it hold in a real federation and on unseen sites?', 'S-B: each site’s Dice on its own labels '
               'beats local-only and FedAvg (Holm-corrected Wilcoxon); leave-one-site-out and CHAOS (never seen).'],
       ['RQ5', 'Does federated adaptation close the paediatric gap?', 'Children vs adults, FedCLASP against '
               'TotalSegmentator and FedAvg, on TotalSegmentator children and Pediatric-CT-SEG; adrenal glands, '
               'duodenum and pancreas reported separately.']],
      [0.1, 0.34, 0.56])

# ------------------------------------------------------------------ 4 method
h1('4  Proposed method: FedCLASP')
figure(FIG / 'fig_fedclasp.png', 'Figure 2. FedCLASP. Sites train only on the structures they annotate (C1, C3); the '
       'server averages shared LoRA over all sites and each class token over its annotators only (C2); the final model '
       'prompts itself at deployment.', width=0.95)
h2('4.1  Setting')
p('Sites k = 1…K hold n<sub>k</sub> labelled slices from their own population and scanners, and annotate a label '
  'set L<sub>k</sub> ⊆ C, |C| = 117 (other datasets map their labels onto C). Structures outside L<sub>k</sub> may be '
  'present but are unlabelled. p<sub>k</sub> = n<sub>k</sub>/n, and π<sub>c</sub> = Σ<sub>k: c ∈ L<sub>k</sub></sub> '
  'p<sub>k</sub> is the share of the data annotated for c. The goal is one model that segments every c ∈ C at every '
  'site, unseen sites included, without a human prompt, without sharing images.')
h2('4.2  C1: class-token prompting with a prompt mix')
p('Each structure c has a learnable 256-d token t<sub>c</sub>, appended to SAM’s sparse prompt tokens; a rank-4 LoRA '
  'on Q and V of all seven attentions of the mask decoder lets the frozen decoder read it. Each training prompt comes '
  'with a tight box (the paper’s), a shifted box, the slice’s crop of the structure’s 3D box, or no box at all. So '
  'the decoder learns the prompts it will meet at deployment, including its own. Because SAM decodes one binary mask '
  'per prompt, a structure a site did not annotate is never taught as background: partial labels cause no label '
  'conflict for the annotated classes.')
h2('4.3  C2: label-aware aggregation and annotation-frequency reweighting')
p('<b>Proposition 1 (token dilution).</b> A token t<sub>c</sub> receives gradient only from prompts of class c. Under '
  'FedAvg the server returns t<sub>c</sub> + π<sub>c</sub> Δ̄<sub>c</sub>, where Δ̄<sub>c</sub> is the mean update of '
  'the annotating sites, so the effective learning rate of class c shrinks by π<sub>c</sub> (one third for a structure '
  'annotated at one of three equal sites). Averaging t<sub>c</sub> over the annotating sites only returns '
  't<sub>c</sub> + Δ̄<sub>c</sub>.')
p('<b>Proposition 2 (unbiased shared update).</b> Let site k minimise Σ<sub>c ∈ L<sub>k</sub></sub> w<sub>c</sub> '
  'E<sub>k</sub>[ℓ<sub>c</sub>]. If a class’s expected gradient is the same at every site that annotates it, the '
  'sample-weighted aggregate equals Σ<sub>c</sub> π<sub>c</sub> w<sub>c</sub> g<sub>c</sub>. With w<sub>c</sub> = '
  '1/π<sub>c</sub> this is the gradient of training with every label, Σ<sub>c</sub> g<sub>c</sub> (up to one constant). '
  'With w<sub>c</sub> = 1, as in FedAvg, rarely annotated classes are down-weighted by π<sub>c</sub>. The assumption '
  'fails under covariate shift; C3 supplies the missing terms there, and its residual bias is measured (RQ3). Both '
  'proofs are a few lines; they go into the paper’s appendix.')
h2('4.4  C3: prompt-space distillation')
p('Each round, the global model at the start of the round acts as a frozen teacher. For a random pool of the '
  'structures a site does not annotate, the teacher decodes each one from its token alone. The local model matches the '
  'teacher’s soft masks for a few structures the teacher finds on the slice and a few it finds absent. This targets '
  'both documented failure modes, forgetting and class collision. The cost is one extra encoder pass per step '
  '(about 30%), independent of the number of classes and sites; prior fixes keep one teacher per organ [21, 23]. '
  'Distillation starts in round 2, once every token has been trained by its annotators.')
h2('4.5  Self-prompting inference')
p('Stage 1 decodes every class token alone on every slice and keeps the classes whose coarse mask survives a '
  'size threshold and a 3D consistency check across neighbouring slices. Stage 2 decodes token plus the box of that '
  'mask (with a margin), and the highest logit wins per pixel. One encoder pass serves both stages. If stage 1 proves '
  'unreliable for presence or z-extent (milestone M1), a small federated 3D localiser at 6 mm provides the boxes '
  'instead (fallback).')
h2('4.6  What travels per round')
table([['Part', 'Trainable', 'Sent per site per round (fp32, one way)'],
       ['Encoder Dual-LoRA, rank 8 (as FedMed-LoRA)', '1,032,192', '4.13 MB'],
       ['Decoder LoRA, rank 4, Q/V of 7 attentions', '23,552', '0.09 MB'],
       ['Class tokens, only those the site annotates', '≤ 29,952', '≤ 0.12 MB'],
       ['FedCLASP total', '≈ 1.09 M (1.15% of SAM)', '≤ 4.34 MB, about 5% above FedMed-LoRA']],
      [0.45, 0.2, 0.35])
h2('4.7  What is new compared with the closest work')
table([['Property', 'FedMed-<br/>LoRA', 'IAT', 'Fed-<br/>MENU', 'Con-<br/>DistFL', 'Fed3D-<br/>KDNet', 'SAMCT /<br/>MaskSAM', 'FedCLASP'],
       ['Foundation model', 'yes', 'yes', 'no', 'no', 'yes', 'yes', 'yes'],
       ['Federated', 'yes', 'yes', 'yes', 'yes', 'yes', 'no', 'yes'],
       ['Partial label sets', 'no', 'no', 'yes', 'yes', 'yes', '–', 'yes'],
       ['Classes', '13', '1–2', '5', '≤ 4', '~13', '15–118', '117'],
       ['No ground-truth prompt', 'no', '–', 'yes', 'yes', 'yes', 'yes', 'yes'],
       ['Unbiasedness argument', 'no', 'error split', 'no', 'no', 'no', '–', 'yes'],
       ['Real institutions, children', 'no', 'no', 'no', 'no', 'no', 'no', 'yes']],
      [0.2, 0.11, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14])

# ------------------------------------------------------------------ 5 experiments
h1('5  Experimental design')
h2('5.1  Scenario S-A: TotalSegmentator v3 with clinical partial-label protocols')
p('Sites are TotalSegmentator’s real groups: <b>J</b> (adults, Siemens; 1,050 training scans), <b>P</b> (the '
  'paediatric group, mostly GE; 247) and <b>O</b> (the other institutions; 309). Every scan has the full reference, so '
  'each site can be scored on structures it never annotated, which no real multi-dataset federation allows.')
table([['Protocol', 'J (adults)', 'P (children)', 'O (other institutions)', 'Purpose'],
       ['P1 clinical (primary)', 'musculoskeletal, spine, brain, thorax and great vessels', 'abdominal organs and '
        'vessels', 'abdominal + thorax', 'realistic departments; musculoskeletal labels at one site only'],
       ['P2 disjoint', 'musculoskeletal, spine, brain', 'abdomen', 'thorax and vessels', 'hardest case: no overlap'],
       ['P3 overlap sweep', 'P2 + a share ρ of the other classes', 'same', 'same', 'ρ = 0, 0.25, 0.5, 1 '
        '(ρ = 1 is the Phase 1 S1 setting)']],
      [0.15, 0.22, 0.17, 0.17, 0.29])
h2('5.2  Scenario S-B: a real federation')
table([['Site', 'Data', 'Country', 'Modality', 'Population', 'Labels', 'Licence'],
       ['TS-adult', 'TotalSegmentator CT v3 [4]', 'Switzerland', 'CT', 'adults', '117', 'CC BY 4.0'],
       ['TS-child', 'TotalSegmentator CT v3', 'Switzerland', 'CT', 'children', '117', 'CC BY 4.0'],
       ['PedCT', 'Pediatric-CT-SEG [7]', 'USA', 'CT', 'children, 0–16 y', '29', 'CC BY 4.0'],
       ['AMOS-CT', 'AMOS [6]', 'China', 'CT', 'adults', '15', 'CC BY 4.0'],
       ['KiTS', 'KiTS23 [8]', 'USA', 'CT', 'adults', 'kidney (+ tumour, cyst)', 'CC BY-NC-SA 4.0'],
       ['TS-MRI', 'TotalSegmentator MRI v3 [5]', 'Switzerland', 'MRI', 'adults + 249 children', '50', 'CC BY 4.0'],
       ['AMOS-MRI', 'AMOS', 'China', 'MRI', 'adults', '13', 'CC BY 4.0'],
       ['unseen', 'CHAOS [9]', 'Turkey', 'CT + MRI', 'adults', 'liver; 4 organs (MRI)', 'CC BY-NC-SA 4.0']],
      [0.1, 0.21, 0.11, 0.11, 0.15, 0.16, 0.16])
p('Labels are mapped onto the 117 TotalSegmentator structures (unmapped ones, such as tumours, are kept out of the '
  'primary analysis); scans are de-duplicated across datasets before any external test; MRI gets its own intensity '
  'normalisation. Leave-one-site-out runs test generalisation; CHAOS is never used for training.')
h2('5.3  Baselines (same backbone and the same self-prompting where applicable)')
bullets(['Local-only; centralised training on pooled data with each scan’s own labels (reference).',
         'FedAvg = FedMed-LoRA with class tokens and masked loss; FedProx (μ = 0.01); FedAvg-naive (unannotated '
         'structures trained as absent: the label-conflict failure).',
         'Partial-label mechanisms on our backbone: per-class aggregation as in Fed-MENU (C2 without reweighting), '
         'conditional distillation as in ConDistFL (C3 with FedAvg).',
         'Federated LoRA: FFA-LoRA, FedSA-LoRA and IAT (personalised, scored with each site’s model).',
         'References, inference only: TotalSegmentator, nnU-Net trained on TotalSegmentator (Phase 1), VISTA3D '
         '(automatic), SAT, MedSAM with oracle boxes; oracle and 3D-box prompts as upper and practical references.'])
h2('5.4  Metrics, statistics, ablations')
bullets(['Dice, normalised surface Dice at 2 mm and HD95 per structure, patient, site and age group; macro means over '
         'the structures present; missed structures and false-positive rates; calibration (expected calibration '
         'error); MB per round; GPU-hours; seconds per scan.',
         '<b>Primary endpoint</b> as in RQ2, fixed and committed to the repository (time-stamped) before the main runs; '
         'secondary tests Holm-corrected within each table, with 95% bootstrap intervals, rank-biserial effect sizes '
         'and three seeds.',
         'Ablations (S-A, one seed): each prompt kind in the mix; label-aware tokens; reweighting; distillation weight '
         '0 / 0.25 / 0.5 / 1, pool size and per-slice count; stage 2 and the 3D check; number of sites; 50% '
         'participation; local steps.',
         'Analyses: token dilution and forgetting curves by round; oracle-to-automatic gap by structure size; '
         'children vs adults; which structures gain from federation; teacher error on unannotated structures.'])

# ------------------------------------------------------------------ 6 compute and 7 timeline
h1('6  Compute')
table([['Work package', 'Runs', 'GPU-hours'],
       ['Prompt-gap study and inference-only references', '–', '60'],
       ['S-A pilots (one seed, short)', '8', '80'],
       ['S-A main: 9 federated arms × 3 seeds, with evaluation', '27', '600'],
       ['S-A centralised and local-only × 3 seeds', '6', '130'],
       ['S-A ablations and overlap sweep (one seed)', '22', '350'],
       ['S-B data import, conversion, de-duplication', '–', '20'],
       ['S-B main: 6 arms × 3 seeds; leave-one-site-out (4 folds × 2 arms)', '26', '600'],
       ['Total, plus 20% for reruns', '≈ 90', '≈ 1,800–2,200']],
      [0.62, 0.12, 0.26])
p('Measured speeds from Phase 1 (T4): about 5,000–6,000 Dual-LoRA steps per hour; distillation adds about 30%; '
  'evaluating 109 scans with every class takes about 3–4 hours.')
h1('7  Timeline and milestones')
table([['Weeks', 'Dates', 'Work', 'Milestone'],
       ['1', '16–22 Nov 2026', 'Sign-off; finish the pipeline (self-prompting evaluation, S-A protocols, IAT, '
        'FedSA-LoRA, FFA-LoRA and FedAvg-naive baselines, schedule); Phase 1 ends; open data imported.', '–'],
       ['2', '23–29 Nov', 'S-A pilots; prompt-gap study; S-B conversion (Pediatric-CT-SEG contours to masks, MRI, label '
        'mapping, de-duplication).', '<b>M1 go/no-go:</b> RQ1 targets met and FedCLASP ≥ FedAvg + 1 point on '
        'validation in a P1 pilot; otherwise the 3D localiser takes over prompting.'],
       ['3', '30 Nov – 6 Dec', 'Freeze protocol and primary endpoint; start S-A main runs.', 'pre-registration committed'],
       ['4–7', '7 Dec – 3 Jan 2027', 'S-A main, centralised and local; S-B main runs; evaluations.',
        '<b>M2:</b> all S-A arms evaluated'],
       ['8–10', '4–24 Jan', 'Ablations, overlap sweep, leave-one-site-out, CHAOS; analyses.',
        '<b>M3:</b> primary endpoint computed and reported, pass or fail'],
       ['11–12', '25 Jan – 7 Feb', 'Reruns, figures, statistics; supervisor review of the results.', '–'],
       ['13–16', '8 Feb – 7 Mar', 'Writing, internal review, preprint, submission.', '<b>M4:</b> submitted by 7 March']],
      [0.08, 0.15, 0.5, 0.27])

# ------------------------------------------------------------------ 8 risks
h1('8  Risks and fallbacks')
table([['Risk', 'Likelihood', 'Fallback'],
       ['Automatic SAM stays below nnU-Net on adults', 'high', 'Expected. The claims are federated with partial labels '
        '(against federated baselines) and the paediatric gap, not beating nnU-Net on its home ground; reported openly.'],
       ['FedCLASP gains less than 2 points', 'medium', 'The primary test is reported as pre-registered; the bias '
        'analysis, the oracle-gap study and the benchmark remain contributions.'],
       ['Self-prompting misses small structures', 'medium', '3D localiser at 6 mm for boxes (decided at M1).'],
       ['A close preprint appears (e.g. IAT’s group in 3D, or FedMed-LoRA’s authors)', 'medium', 'Monthly arXiv alerts; '
        'our differentiators are partial labels at 117 classes, real institutions and children; early preprint.'],
       ['External data conversion is slow (contours, MRI, mapping)', 'medium', 'S-A is self-contained in '
        'TotalSegmentator v3; S-B starts with AMOS and TotalSegmentator MRI (NIfTI), Pediatric-CT-SEG next.'],
       ['Few test children (20) limit power', 'medium', 'Add Pediatric-CT-SEG test scans; bootstrap intervals.'],
       ['MRI does not adapt well with SAM', 'low–medium', 'MRI sites become an extension; the CT federation carries '
        'the paper.']],
      [0.34, 0.12, 0.54])

# ------------------------------------------------------------------ 9 data, 10 contributions, 11 status
h1('9  Data, licences, ethics')
bullets(['Public, de-identified data only; no new patient data, so ethics approval is normally not required (confirm '
         'with the institution). Attribution for every CC BY dataset; KiTS23 and CHAOS are non-commercial and used '
         'for research only; no data are redistributed, only split files.',
         'Federated learning here is simulated. Exchanging LoRA factors and tokens is not a privacy guarantee, and the '
         'paper will say so.'])
h1('10  Contributions and publication plan')
bullets(['<b>Problem and benchmark:</b> the first federated benchmark on TotalSegmentator v3’s real institutions and '
         'paediatric population, plus a real multi-source federation (four countries, CT and MRI, adults and '
         'children, 1–117 labelled structures) with released splits.',
         '<b>Method:</b> FedCLASP, which turns a promptable foundation model into an automatic whole-body segmenter '
         'trained from partially labelled sites.',
         '<b>Theory:</b> the bias of FedAvg under partial labels, and its correction (Propositions 1 and 2).',
         '<b>Findings:</b> the oracle-to-automatic gap over 117 structures, the paediatric gap, which structures gain '
         'from federation, and how forgetting evolves.',
         'Target: Medical Image Analysis; alternative IEEE TMI. Code, configs, split files and seeds are released.'])
h1('11  Pipeline status (14 November 2026)')
p('Implemented and tested in the project repository (36 automated tests pass, including a complete partial-label '
  'federation on synthetic data): class tokens and decoder LoRA; the prompt mix with token-only decoding; partial-label '
  'training in centralised, federated and local modes from label-set files (patterns and groups); label-aware '
  'aggregation; annotation-frequency reweighting; prompt-space distillation; validation of each site on its own '
  'labels. Phase 1 runs are unaffected: every new option is off by default and the original loss is kept bit for bit. '
  'Next (week 1): the self-prompting evaluation mode, the S-A protocol files, the IAT, FedSA-LoRA, FFA-LoRA and '
  'FedAvg-naive baselines, the run schedule, and the import of the open datasets.')

h1('References')
for r in [
    '[1] Zhou et al. FedMed-LoRA. Complex &amp; Intelligent Systems, 2026. doi:10.1007/s40747-026-02548-1 · [2] Kirillov '
    'et al. Segment Anything. ICCV 2023 · [3] Hu et al. LoRA. ICLR 2022.',
    '[4] Wasserthal et al. TotalSegmentator. Radiology: AI 2023, doi:10.1148/ryai.230024; CT v3: '
    'doi:10.5281/zenodo.22688904 · [5] D’Antonoli et al. TotalSegmentator MRI. Radiology 2025, '
    'doi:10.1148/radiol.241613; MRI v3: doi:10.5281/zenodo.22688334.',
    '[6] Ji et al. AMOS. NeurIPS Datasets and Benchmarks 2022 · [7] Jordan et al. Pediatric-CT-SEG. Med Phys 2022, '
    'doi:10.1002/mp.15485; TCIA doi:10.7937/TCIA.X0H0-1706 · [8] KiTS23 challenge data, kits-challenge.org · [9] Kavur '
    'et al. CHAOS. Medical Image Analysis 2021.',
    '[10] Chatterjee et al. TotalSegmentator on paediatric CT. J Imaging Inform Med 2025, doi:10.1007/s10278-024-01273-w.',
    '[11] FedFMS. MICCAI 2024, arXiv:2403.05408 · [12] FLAP-SAM. MICCAI workshop 2024, arXiv:2407.21739 · [13] pFedSAM. '
    'ICASSP 2026, arXiv:2509.15638 · [14] Zhao et al. Shift-dependent asymmetry: orthogonal inverse LoRA (IAT). '
    'ICML 2026, arXiv:2606.08687 · [15] Fed-GPL. npj Digit Med 2026, doi:10.1038/s41746-026-02866-1 · [16] DSFedMed. '
    'AAAI 2026, arXiv:2601.16073 · [17] AlZubi and Mukhtar. Federated knowledge distillation with 3D transformer '
    'adaptation for weakly labeled multi-organ segmentation (Fed3D-KDNet). IEEE Access 2025, '
    'doi:10.1109/ACCESS.2025.3569073.',
    '[18] Xu et al. Fed-MENU. IEEE TMI 2023, doi:10.1109/TMI.2023.3270140 · [19] Wang et al. ConDistFL. MICCAI workshop '
    '2023, arXiv:2308.04070 · [20] Wan et al. FedIOD. IEEE JBHI 2024, doi:10.1109/JBHI.2024.3381844 · [21] Kim et al. '
    'Medical Image Analysis 2024, doi:10.1016/j.media.2024.103156; IEEE TMI 2025, doi:10.1109/TMI.2025.3525581 · '
    '[22] FUNAvg. MICCAI 2024, arXiv:2407.07488 · [23] FedMust. MICAD 2026, arXiv:2609.24627.',
    '[24] Ulrich et al. MultiTalent. MICCAI 2023, arXiv:2303.14444 · [25] Liu et al. CLIP-driven Universal Model. '
    'ICCV 2023, arXiv:2301.00785 · [26] SAMCT. IEEE TMI 2025, arXiv:2403.13258 · [27] MaskSAM. ICCV 2025, '
    'arXiv:2403.14103 · [28] Zhao et al. SAT. npj Digit Med 2025, doi:10.1038/s41746-025-01964-w · [29] Du et al. '
    'SegVol. NeurIPS 2024, arXiv:2311.13385 · [30] He et al. VISTA3D. CVPR 2025, arXiv:2406.05285.',
    '[31] Guo et al. FedSA-LoRA. ICLR 2025, arXiv:2410.01463 · [32] FedTreeLoRA. ICML 2026, arXiv:2603.13282 · '
    '[33] HiLoRA. CVPR 2026, arXiv:2603.02785 · [34] DEeR. arXiv:2410.12926 (preprint) · [35] Sun et al. FFA-LoRA. '
    'ICLR 2024, arXiv:2403.12313 · [36] Ma et al. MedSAM. Nat Commun 2024 · [37] Isensee et al. nnU-Net. Nat Methods '
    '2021 · [38] McMahan et al. FedAvg. AISTATS 2017.',
    'References were checked on 14 November 2026 against arXiv, DOI and proceedings records. The full texts of '
    'Fed3D-KDNet and of paywalled works have not been read yet; that is part of week 1.']:
    p(r, 'note')

OUT.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=2 * cm, title='FedCLASP research proposal', author='FedMed-LoRA project',
                        subject='Redesign of Phase 2: federated, label-aware adaptation of a segmentation foundation model')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT, os.path.getsize(OUT) // 1024, 'KB')
