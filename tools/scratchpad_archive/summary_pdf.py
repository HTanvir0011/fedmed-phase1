"""Short status summary of FedCLASP Phase 2 as a PDF. Usage: python summary_pdf.py <out.pdf>"""
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

pdfmetrics.registerFont(TTFont('Arial', r'C:\Windows\Fonts\arial.ttf'))  # has − and ≥, unlike Helvetica
pdfmetrics.registerFont(TTFont('Arial-Bold', r'C:\Windows\Fonts\arialbd.ttf'))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold')
INK, MUTED, RULE, HEAD = colors.HexColor('#1f2933'), colors.HexColor('#52606d'), colors.HexColor('#cbd2d9'), colors.HexColor('#eef2f6')
body = ParagraphStyle('b', fontName='Arial', fontSize=10, leading=14, textColor=INK, spaceAfter=4)
small = ParagraphStyle('s', parent=body, fontSize=8.5, leading=11, textColor=MUTED)
cell = ParagraphStyle('c', parent=body, fontSize=9, leading=11.5, spaceAfter=0)
h1 = ParagraphStyle('h1', parent=body, fontName='Arial-Bold', fontSize=17, leading=21, spaceAfter=2)
h2 = ParagraphStyle('h2', parent=body, fontName='Arial-Bold', fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=4)
bullet = ParagraphStyle('bl', parent=body, leftIndent=12, bulletIndent=2)


def table(rows, widths):
    t = Table([[Paragraph(f'<b>{c}</b>' if i == 0 else c, cell) for c in r] for i, r in enumerate(rows)], colWidths=widths,
              repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), HEAD), ('LINEBELOW', (0, 0), (-1, -1), 0.4, RULE),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 3),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]))
    return t


S = [Paragraph('FedCLASP Phase 2: status summary', h1),
     Paragraph('1 December 2026 · all experiments finished · nothing committed yet', small), Spacer(1, 6),
     Paragraph('Every planned experiment is done. Of the four conditions for a new-method paper, only the first holds, so '
               'the evidence supports a <b>benchmark / failure-analysis paper</b>. That choice is for you and your supervisor.', body),
     Paragraph('Decision rule: a new-method paper only if all four hold', h2),
     table([['Criterion', 'Result', 'Verdict'],
            ['1. One error source causes ≥ 60% of the automatic-mode gap',
             'Localisation (boxes) causes 69% of the .518 gap; presence detection 31%', '<b>Met</b>'],
            ['2. A fix closes ≥ 50% of the gap',
             '3D self-prompting closes 7%. SAM with federated 3D boxes closes 40–46% but always scores below the 3D model '
             'on its own. Only centrally trained nnU-Net boxes do better, which is an upper bound, not a federated fix.',
             '<b>Fails</b>'],
            ['3. Beats the 3D baselines on structures not annotated at the scan\'s site',
             '−.228 [−.250, −.207] vs FedAvg-3D; −.229 [−.250, −.208] vs ConDistFL-3D (3 seeds)', '<b>Fails</b>'],
            ['4. Non-inferior on the real federation (S-B)', 'FedAvg beats FedCLASP by .052', '<b>Fails</b>']],
           [5.2 * cm, 9.6 * cm, 2.2 * cm]),
     Paragraph('Headline numbers (S-A test set, 109 scans, Dice per patient, mean of 3 seeds)', h2),
     table([['Method', 'Dice', 'Note'],
            ['FedCLASP, automatic mode', '.305', 'the proposed method'],
            ['FedAvg-2D, automatic mode', '.271', 'same training budget in steps'],
            ['FedAvg-2D, compute-matched', '.323', 'given FedCLASP\'s extra compute; beats FedCLASP (+.018, p < .001)'],
            ['Centralised, automatic mode', '.418', 'pooled data, not federated'],
            ['FedAvg-3D', '.560', 'federated 3D baseline'],
            ['ConDistFL-3D', '.566', 'federated 3D baseline'],
            ['SAM + FedAvg-3D / ConDistFL-3D boxes (FedCLASP)', '.514 / .522', 'below either 3D model on its own'],
            ['SAM + Phase 1 nnU-Net boxes (FedCLASP)', '.789', 'upper bound: centrally trained localiser'],
            ['FedCLASP with oracle prompts', '.835', 'masks are good once the prompt is right']],
           [6.6 * cm, 2.2 * cm, 8.2 * cm]),
     Paragraph('What the experiments show', h2)]
for b in ['<b>Automatic mode fails at localisation.</b> The model segments well when given the right box (.835) but finds '
          'and places structures poorly on its own.',
          '<b>FedCLASP\'s gain over FedAvg is compute, not method.</b> FedAvg given the same compute scores .323, above FedCLASP\'s .305.',
          '<b>Federated 3D models beat SAM-based automatic segmentation</b> by about .25 Dice, and feeding their boxes to SAM '
          'makes things worse than using the 3D model directly. About 85% of that shortfall is imprecise boxes; '
          'structures the 3D model misses entirely explain only 14–16%.',
          '<b>On the real federation (S-B)</b>, published personalised methods also lose to FedAvg (FedSA .327, IAT .351, '
          'FedAvg .405). Running S-A data with S-B\'s label structure (P4) shows most of the S-B loss comes from the dataset shift.',
          '<b>FedCLASP helps only when sites\' label sets do not overlap</b> (label-overlap control on all 339 S-B scans: '
          '+.084 [.074, .095] over FedAvg).']:
    S.append(Paragraph(b, bullet, bulletText='•'))
S += [Paragraph('Compute used', h2),
      table([['Part', 'Kaggle GPU hours'], ['Phase 1 (FedMed-LoRA)', '462'], ['Phase 2 training runs', '745'],
             ['Phase 2 evaluation and control runs', '192'], ['3D baselines', '176'], ['<b>Total</b>', '<b>≈ 1,575</b>']],
            [8 * cm, 4 * cm]),
      Paragraph('Counted from the scheduler log and the saved Kaggle session logs. Each session used two T4 GPUs. Runs before '
                '7 Nov and a few runs without a saved log are not included.', small),
      Paragraph('Next steps', h2)]
for b in ['Decide the paper direction with your supervisor. The evidence points to the benchmark / failure-analysis paper.',
          'Then apply the reporting fixes: label the MENU/ConDist variants as our ablations, state the seeds, the S-B 160 of 339 scan subset, and the compute per method.',
          'Commit the results and code (nothing is committed yet).',
          'When you are done with the Kaggle accounts, change their passwords and expire the API tokens.']:
    S.append(Paragraph(b, bullet, bulletText='•'))
SimpleDocTemplate(sys.argv[1], pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title='FedCLASP Phase 2 status summary').build(S)
