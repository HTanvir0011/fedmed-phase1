"""Detailed (~5-page) summary of the whole project as a PDF. Usage: python report_pdf.py <out.pdf>"""
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

pdfmetrics.registerFont(TTFont('Arial', r'C:\Windows\Fonts\arial.ttf'))  # has − ≥ ≈ ±, unlike Helvetica
pdfmetrics.registerFont(TTFont('Arial-Bold', r'C:\Windows\Fonts\arialbd.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Italic', r'C:\Windows\Fonts\ariali.ttf'))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial-Italic')
INK, MUTED, RULE, HEAD = colors.HexColor('#1f2933'), colors.HexColor('#52606d'), colors.HexColor('#cbd2d9'), colors.HexColor('#eef2f6')
body = ParagraphStyle('b', fontName='Arial', fontSize=9.8, leading=13.4, textColor=INK, spaceAfter=4)
small = ParagraphStyle('s', parent=body, fontSize=8.3, leading=10.8, textColor=MUTED, spaceAfter=2)
cell = ParagraphStyle('c', parent=body, fontSize=8.6, leading=10.8, spaceAfter=0)
h1 = ParagraphStyle('h1', parent=body, fontName='Arial-Bold', fontSize=17, leading=21, spaceAfter=2)
h2 = ParagraphStyle('h2', parent=body, fontName='Arial-Bold', fontSize=12, leading=15, spaceBefore=9, spaceAfter=4)
h3 = ParagraphStyle('h3', parent=body, fontName='Arial-Bold', fontSize=10, leading=13, spaceBefore=5, spaceAfter=2)
bullet = ParagraphStyle('bl', parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
W = 17 * cm
S = []


def P(text, style=body):
    S.append(Paragraph(text, style))


def B(*items):
    for t in items:
        S.append(Paragraph(t, bullet, bulletText='•'))


def T(rows, widths, note=None):
    t = Table([[Paragraph(f'<b>{c}</b>' if i == 0 else c, cell) for c in r] for i, r in enumerate(rows)],
              colWidths=[w * W for w in widths], repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), HEAD), ('LINEBELOW', (0, 0), (-1, -1), 0.4, RULE),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 2.5),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)]))
    tail = [Paragraph(note, small)] if note else [Spacer(1, 4)]
    S.extend([t] + tail if len(rows) > 8 else [KeepTogether([t] + tail)])  # long tables may split across pages


# ---------------------------------------------------------------- 1. overview
P('FedMed-LoRA and FedCLASP: project summary', h1)
P('Federated adaptation of the Segment Anything Model (SAM) for whole-body CT segmentation · status on 1 December 2026', small)
S.append(Spacer(1, 4))
P('1. Aim and timeline', h2)
P('The project asks whether a large promptable segmentation model (SAM) can be adapted to whole-body CT by hospitals that '
  'cannot share data, using federated learning (FL) and parameter-efficient fine-tuning (LoRA). The target is a Q1 journal '
  'paper, with submission planned for 7 March 2027.')
B('<b>Phase 1 (3–17 Nov): FedMed-LoRA.</b> Reproduce and stress-test FedMed-LoRA (Zhou et al., <i>Complex &amp; Intelligent '
  'Systems</i>, 2026) on a much larger and harder dataset than the original paper used.',
  '<b>Redesign (14 Nov).</b> The supervisor judged the first Phase 2 plan, BranchFed-LoRA, too close to existing work. After a '
  'literature survey it was replaced by <b>FedCLASP</b>: federated SAM with class tokens, partial labels and automatic prompting.',
  '<b>Phase 2 (15–22 Nov): FedCLASP.</b> Full experiments in a simulated federation (S-A) and a real multi-dataset federation (S-B).',
  '<b>Revision (22 Nov – 1 Dec).</b> The supervisor rejected FedCLASP as a method paper. A revision plan with seven diagnostic '
  'experiments and a four-part decision rule was agreed. All seven experiments are now complete.')

# ---------------------------------------------------------------- 2. data
P('2. Datasets', h2)
P('2.1 TotalSegmentator v3 (main dataset, Phase 1 and scenario S-A)', h3)
P('TotalSegmentator v3.0.0 (Zenodo 10.5281/zenodo.22688904, CC BY 4.0): 1,939 CT scans with masks for <b>117 anatomical '
  'structures</b> (organs, bones, muscles, vessels, brain) covering the whole body. Our audit found no unreadable scans, no '
  'mask on the wrong grid and no missing mask files; 44 scans were excluded from the splits. The data have no patient ID, so '
  'each scan is treated as its own patient. We used the official test split and took 10% of each institute\'s training '
  'scans for validation.')
T([['Split', 'Scans', 'Labelled axial slices'], ['Training', '1,608', '398,348'], ['Validation', '178', '45,879'],
   ['Test', '109', '28,659']], [.3, .2, .3])
P('For the federated experiments the scans are grouped into three sites by their <i>institute</i> field, giving the real '
  'differences in hospital, scanner and patient age:')
T([['Site', 'Train / val / test scans', 'Median age', 'Main scanner', 'Structures annotated (protocol P1)'],
   ['J (one large institute)', '1,050 / 117 / 55', '64', 'Siemens', 'musculoskeletal, brain, thorax, thoracic vessels'],
   ['other (institutes A–K merged)', '311 / 34 / 29', '65', 'Siemens', 'abdomen, abdominal vessels, thorax, thoracic vessels'],
   ['unknown (no institute; mostly children)', '247 / 27 / 25', '6', 'GE', 'abdomen, abdominal vessels']],
  [.24, .17, .1, .12, .37],
  'Protocol P1 is the main partial-label setting: each site trains only on its own structures, and every structure is '
  'annotated at some site. P2 makes the label sets disjoint; P4 copies S-B\'s label structure onto S-A\'s sites.')
P('2.2 Real multi-dataset federation (scenario S-B)', h3)
P('Four public CT datasets act as four hospitals, each with its own labels. All were downloaded and prepared inside Kaggle '
  '(resampled to 1.5 mm) and mapped to TotalSegmentator\'s class ids.')
T([['Site (dataset)', 'Structures labelled', 'Test scans'],
   ['TotalSegmentator v3', 'all 117', '109'],
   ['AMOS', '14 abdominal organs (liver, spleen, kidneys, pancreas, stomach, aorta, IVC, adrenals, …)', '60'],
   ['KiTS23', '4 (both kidneys, kidney cysts)', '98'],
   ['Pediatric-CT-SEG', '16 organs in children (heart, colon, small bowel, prostate, …)', '72'],
   ['Total', '', '339']], [.22, .63, .15],
  'The main S-B tables used a 160-scan subset; every run was later scored on all 339 scans and the results agree within .004.')
P('2.3 Preprocessing and prompts', h3)
P('Each axial slice is turned into SAM\'s three input channels with three CT windows (soft tissue −160…240 HU, lung '
  '−1350…150, bone −500…1300), so lung and bone contrast survive across 117 structures. Volumes are reoriented to LPS and '
  'resized by physical extent onto a 1024 × 1024 canvas. SAM needs one box per structure. Evaluation uses <i>oracle</i> boxes '
  '(tight box from the reference, ± up to 20 px), shifted boxes (10/20/40 px), one 3D box per structure (<i>box3d</i>), or, '
  'in Phase 2, boxes the model finds itself (<i>automatic mode</i>).')

# ---------------------------------------------------------------- 3. phase 1
P('3. Phase 1: FedMed-LoRA', h2)
P('<b>Method.</b> SAM ViT-B with its image encoder frozen. LoRA adapters (rank 8) are added to the attention Q/V projections '
  'and both MLP layers of all 12 encoder blocks: 1.03 M trainable parameters of 94.8 M (1.09%). Training uses BCE + Dice per '
  'box, AdamW (lr 1e-4), early stopping on validation Dice, and fp16 on Kaggle T4 GPUs. FL uses FedAvg on each LoRA factor.')
P('<b>Experiments.</b> E0 frozen SAM and MedSAM (no training); E1 attention-LoRA, E2 MLP-LoRA, E3 Dual-LoRA (the paper\'s '
  'method), E4 ranks 4 and 16; full SAM fine-tuning; FedAvg and local-only training across the three sites; and two '
  'automatic references, the released TotalSegmentator model and our own nnU-Net (ResEnc-M, 3D, 1,000 epochs). All trained '
  'models used 3 seeds.')
T([['Model', 'Oracle box', 'Shifted 20 px', '3D box', 'Automatic'],
   ['E0 frozen SAM', '.732', '.695', '.426', '—'], ['MedSAM', '.699', '.602', '.389', '—'],
   ['E1 attention-LoRA', '.879', '.694', '.553', '—'], ['E2 MLP-LoRA', '.889', '.712', '.576', '—'],
   ['<b>E3 Dual-LoRA (r = 8)</b>', '<b>.891</b>', '<b>.716</b>', '<b>.589</b>', '—'],
   ['E4 Dual-LoRA r = 4 / r = 16', '.888 / .894', '.706 / .716', '.571 / .585', '—'],
   ['SAM full fine-tuning', '.902', '.728', '.597', '—'],
   ['FedAvg over 3 sites (Dual-LoRA)', '.885', '.699', '.567', '—'],
   ['Local-only per site (Dual-LoRA)', '.891', '.713', '.579', '—'],
   ['TotalSegmentator (released)', '—', '—', '—', '.885'], ['Our nnU-Net (ResEnc-M)', '—', '—', '—', '.865']],
  [.36, .16, .16, .16, .16],
  'Dice per patient on the 109 test scans, averaged over structures present and over 3 seeds (SD ≤ .016). '
  'TotalSegmentator was trained on part of this test set; on the 65 scans it never saw it scores .928.')
B('Dual-LoRA reproduces the paper\'s ranking: it beats frozen SAM by .159 and MedSAM by .192 Dice (both p &lt; 1e-18), and '
  'adapting both attention and MLP beats either alone.',
  'FedAvg loses only .006 Dice against centralised training on these sites, so FL itself is not the bottleneck.',
  '<b>Key Phase 1 finding:</b> SAM is excellent with a perfect box (.89) but drops to .59 with one realistic 3D box per '
  'structure, while automatic 3D models reach .87–.89 with no prompts. Prompting, not mask quality, limits SAM in practice. '
  'This motivated Phase 2.')

# ---------------------------------------------------------------- 4. phase 2 design
P('4. Phase 2: FedCLASP design', h2)
P('FedCLASP (Federated Class-token, Label-Aware Self-Prompting) targets the gap Phase 1 found: hospitals annotate '
  'different subsets of the 117 structures (partial labels), and the model must segment without user boxes.')
B('<b>Class tokens</b>: one learnable token per structure, added to SAM\'s prompt, plus LoRA (rank 4) in the mask decoder.',
  '<b>Mixed-quality training prompts</b>: tight 40%, shifted 20%, loose 20%, none (token only) 20%.',
  '<b>Label-aware aggregation</b>: each class token is averaged only over the sites that annotate that class.',
  '<b>Loss reweighting</b>: each class\'s loss is scaled by 1 / (share of sites annotating it).',
  '<b>Cross-site distillation</b>: the global model teaches each site the structures it does not annotate (confidence &gt; 0.9).',
  '<b>Automatic mode</b>: a presence head decides which structures are in the slice, and a coarse 64 × 64 mask per structure '
  'gives the box that prompts SAM.')
P('<b>Baselines</b> (all on the same budget of 20,000 steps): FedAvg, FedProx, local-only, centralised, naive (unannotated '
  '= background), MENU- and ConDist-style variants (our own ablations of FedCLASP, not the published methods), and '
  'published personalised FL methods (FedSA-LoRA, FFA-LoRA, IAT). <b>Statistics:</b> Dice per patient on structures present, '
  'averaged over 3 seeds; paired Wilcoxon tests, bootstrap 95% CIs, and Holm correction within each table.')

# ---------------------------------------------------------------- 5. phase 2 results
P('5. Phase 2 results', h2)
P('5.1 Main comparison (S-A, automatic mode)', h3)
T([['Method', 'Dice', 'FedCLASP − method [95% CI]'],
   ['<b>FedCLASP</b>', '<b>.305</b>', '—'], ['FedCLASP without reweighting', '.298', '+.007 [.002, .011]'],
   ['MENU-style ablation', '.296', '+.009 [.005, .013]'], ['ConDist-style ablation', '.295', '+.010 [.006, .015]'],
   ['Local-only', '.276', '+.029 [.006, .054]'], ['FedAvg', '.271', '+.034 [.028, .040]'],
   ['FedProx', '.235', '+.070 [.061, .078]'], ['FFA-LoRA', '.210', '+.095 [.088, .103]'], ['IAT', '.195', '+.110 [.097, .125]'],
   ['FedSA-LoRA', '.180', '+.125 [.110, .143]'], ['Naive partial labels', '.161', '+.144 [.135, .153]'],
   ['Centralised (pooled data)', '.418', '−.113 [−.121, −.105]']], [.45, .15, .4],
  'S-A test set, 109 patients, 3 seeds; all differences significant after Holm correction. With oracle prompts every method scores about .83–.85.')
P('FedCLASP is the best federated method in automatic mode, but the absolute level (.305) is far below centralised '
  'training and very far below what the same models reach with good boxes. The revision experiments asked why, and '
  'whether the gain is real.')
P('5.2 Revision experiments', h3)
T([['Experiment', 'Result'],
   ['Error decomposition (S-A)',
    'Automatic .305 → right structures only .393 → right boxes only .593 → both .822 → oracle .835. Of the .518 gap, '
    '<b>69% is box placement</b> and 31% is deciding which structures are present. Worst: ribs, vertebrae, abdominal vessels.'],
   ['Compute-matched FedAvg',
    'FedCLASP needs 1.3× the compute per step. FedAvg given 26,000 steps scores .323, <b>above FedCLASP</b> (+.018, p &lt; .001). '
    'FedCLASP\'s S-A gain is compute, not method.'],
   ['Real federation S-B (339 scans)',
    'Local .577, centralised .557, ConDist-style .420, FedAvg .417, MENU-style .412, FedCLASP .364, IAT .351, FedSA .325. '
    'FedAvg beats FedCLASP by .053 [.048, .057]; FedCLASP loses at every site.'],
   ['Label structure control (P4)',
    'S-A data with S-B\'s label structure: FedAvg .296, FedCLASP .294 (tie). Most of the S-B loss comes from the dataset shift.'],
   ['Label overlap control (P2, S-B, 339 scans)',
    'With disjoint label sets FedCLASP beats FedAvg by +.084 [.074, .095]. FedCLASP helps only when sites share no labels.'],
   ['Gradient alignment',
    'Median cross-site gradient cosine: S-A .887 / .866, S-B .705 / .646 (FedAvg / FedCLASP; p ≤ .014). The shared-gradient '
    'assumption behind FedCLASP holds in S-A but fails in the real federation.'],
   ['3D self-prompting fix', 'Boxes from coarse masks stacked over slices: .305 → .342, only 7% of the gap.'],
   ['Federated 3D baselines (nnU-Net)',
    'FedAvg-3D .560 ± .002 and ConDistFL-3D .566 ± .005 (3 seeds, 500 rounds each). FedCLASP is .255–.261 lower overall and '
    '.228–.229 lower on structures not annotated at the scan\'s site.'],
   ['SAM prompted by 3D boxes',
    'FedAvg-3D boxes .514, ConDistFL-3D boxes .522 for FedCLASP: closes 40–46% of the gap but stays <b>below the 3D model on its own</b>. '
    'About 85% of the shortfall is imprecise boxes; missed structures explain 14–16%. With centrally trained nnU-Net boxes SAM reaches .789.']],
  [.25, .75])
P('5.3 SAM with federated 3D boxes (final, 3 seeds)', h3)
T([['Dice per patient', 'FedCLASP', 'FedAvg-2D', 'Centralised'],
   ['Automatic mode, per slice', '.305', '.271', '.418'],
   ['SAM + FedAvg-3D boxes (FedAvg-3D alone: .560)', '.514', '.514', '.537'],
   ['SAM + ConDistFL-3D boxes (ConDistFL-3D alone: .566)', '.522', '.522', '.544'],
   ['SAM + centrally trained nnU-Net boxes (upper bound)', '.789', '.787', '.801'],
   ['Gap closed by FedAvg-3D / ConDistFL-3D boxes', '40% / 42%', '44% / 46%', '29% / 30%'],
   ['Structures the 3D model misses entirely', '6.7% / 7.0%', '6.7% / 7.0%', '6.7% / 7.0%'],
   ['Share of the shortfall from missed structures', '14% / 15%', '14% / 15%', '15% / 16%']],
  [.46, .18, .18, .18],
  'Gap = distance from per-slice automatic mode to SAM with nnU-Net boxes. Every difference vs per slice and vs nnU-Net '
  'boxes is significant (Holm p &lt; 1e-14). On structures the 3D models do find, SAM scores .545–.579 against the 3D '
  'models\' own .596–.605: SAM does not repair imprecise boxes.')

# ---------------------------------------------------------------- 6. decision
P('6. Decision rule', h2)
P('Agreed after the rejection: write a new-method paper only if all four conditions hold.')
T([['Condition', 'Result', 'Verdict'],
   ['1. One error source causes ≥ 60% of the gap', 'Box placement causes 69%', '<b>Met</b>'],
   ['2. A fix closes ≥ 50% of the gap', '3D self-prompting 7%; 3D boxes 40–46% but worse than the 3D model alone', '<b>Fails</b>'],
   ['3. Beats the 3D baselines on unannotated structures', '−.228 vs FedAvg-3D, −.229 vs ConDistFL-3D', '<b>Fails</b>'],
   ['4. Non-inferior on the real federation (S-B)', 'FedAvg better by .053', '<b>Fails</b>']], [.38, .47, .15])
P('<b>Recommendation: a benchmark / failure-analysis paper.</b> Its contribution would be the first controlled study of '
  'federated promptable segmentation at 117-structure scale with partial labels and a real multi-dataset federation. The '
  'main findings: automatic prompting, not federation, is the bottleneck; the apparent method gain is compute; '
  'label-aware methods help only with disjoint labels; and federated 3D models beat SAM-based pipelines. The final choice '
  'rests with you and your supervisor.')
P('A possible outline for that paper, using only finished experiments:', body)
B('<b>Benchmark</b>: 117-structure whole-body CT; a simulated federation from real institutes (S-A) and a real four-dataset '
  'federation (S-B); 11 federated methods plus centralised, local and 3D nnU-Net baselines; 3 seeds and paired statistics.',
  '<b>Failure analysis</b>: the error decomposition (box placement 69%), the 3D self-prompting and 3D-box tests, and the '
  'missed-versus-found split showing where automatic federated SAM breaks.',
  '<b>Confounders</b>: compute-matched FedAvg, the P4 label-structure control, the P2 label-overlap control and gradient '
  'alignment, which together explain when label-aware methods help and why they fail on real federations.',
  '<b>Practical guidance</b>: for automatic federated CT segmentation, a federated 3D model is the stronger choice today; '
  'promptable models pay off only when good boxes are available.')

# ---------------------------------------------------------------- 7. compute, limits, next
P('7. Compute and infrastructure', h2)
P('All training ran on Kaggle (2 × T4 GPUs per session, 30 GPU hours per account per week) across 16 accounts owned by '
  'different people. A scheduler (Windows task FedMed-scheduler) pushed sessions, resumed runs across 12-hour limits and '
  'collected results. Data were prepared inside Kaggle, and tokens were only ever passed through environment variables.')
T([['Part', 'GPU hours'], ['Phase 1 (FedMed-LoRA, nnU-Net, references)', '462'], ['Phase 2 training runs', '745'],
   ['Phase 2 evaluation and control runs', '192'], ['Federated 3D baselines', '176'], ['<b>Total</b>', '<b>≈ 1,575</b>']],
  [.5, .2], 'From the scheduler log and saved Kaggle session logs; a few early or unlogged runs are not counted.')
P('8. Limitations', h2)
B('The federation is simulated on public data; there is no differential privacy or secure aggregation.',
  'TotalSegmentator has no patient ID, so scans from one patient could appear in different splits.',
  'SAM ViT-B only: larger SAM models do not fit training on a 16 GB T4 at 1024 × 1024.',
  'Training used a fixed step budget, far below the original paper\'s 100 epochs.',
  'The MENU- and ConDist-style arms are our own ablations, not the published implementations.')
P('9. Next steps', h2)
B('Decide the paper direction with your supervisor.',
  'Apply the reporting fixes: label the ablation arms, state seeds and the S-B 160/339 subset, and report compute per method.',
  'Commit the code and results; nothing from the revision is committed yet.',
  'When finished with Kaggle, ask each account owner to change their password and expire their API token.')

SimpleDocTemplate(sys.argv[1], pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                  title='FedMed-LoRA and FedCLASP: project summary').build(S)
