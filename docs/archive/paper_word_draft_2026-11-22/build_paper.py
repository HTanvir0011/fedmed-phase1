"""Build the FedCLASP manuscript as a Word document in Springer Nature's two-column journal layout (A4, title block
and abstract in one column, body in two). Numbers in the tables come from the saved statistics; the text is
paper/content.py. python paper/build_paper.py -> paper/FedCLASP_manuscript.docx"""
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import content as C  # noqa: E402
from phase2_summary import load, paired, patient  # noqa: E402

FONT, BODY_PT = 'Times New Roman', 10
COL_CM, FULL_CM, GAP_CM = 8.4, 17.4, 0.6
TW = lambda cm: int(round(cm / 2.54 * 1440))  # noqa: E731  twips
SA, SB = ROOT / 'results' / 'phase2_summary' / 'tables', ROOT / 'results' / 'phase2_summary_sb' / 'tables'
OUT = HERE / 'FedCLASP_manuscript.docx'

doc = Document()
order = []  # citation keys in order of first appearance
counters = {'fig': {}, 'table': 0, 'eq': 0}


# ---------------------------------------------------------------- page, styles
def setup():
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.top_margin, s.bottom_margin, s.left_margin, s.right_margin = Cm(2.0), Cm(2.2), Cm(1.8), Cm(1.8)
    s.header_distance = s.footer_distance = Cm(1.0)
    st = doc.styles['Normal']
    st.font.name, st.font.size = FONT, Pt(BODY_PT)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
    pf = st.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(0), 1.0
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size, before, after in (('Heading 1', 11, 10, 4), ('Heading 2', 10, 7, 3)):
        h = doc.styles[name]
        h.font.name, h.font.size, h.font.bold, h.font.italic = FONT, Pt(size), True, False
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.element.rPr.rFonts.set(qn('w:asciiTheme'), '') if False else None
        rf = h.element.rPr.find(qn('w:rFonts'))
        for a in list(rf.attrib):
            del rf.attrib[a]
        rf.set(qn('w:ascii'), FONT), rf.set(qn('w:hAnsi'), FONT), rf.set(qn('w:eastAsia'), FONT)
        h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(after)
        h.paragraph_format.keep_with_next, h.paragraph_format.alignment = True, WD_ALIGN_PARAGRAPH.LEFT
    settings = doc.settings.element
    settings.append(OxmlElement('w:autoHyphenation'))
    footer = s.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(footer, 'PAGE', 9)


def field(par, instr, size):
    for kind, text in (('begin', None), ('instr', instr), ('separate', None), ('text', '1'), ('end', None)):
        r = par.add_run()
        r.font.size = Pt(size)
        if kind == 'instr':
            el = OxmlElement('w:instrText')
            el.set(qn('xml:space'), 'preserve')
            el.text = f' {text} '
            r._r.append(el)
        elif kind == 'text':
            r.text = text
        else:
            el = OxmlElement('w:fldChar')
            el.set(qn('w:fldCharType'), kind)
            r._r.append(el)


def set_cols(section, n):
    sp = section._sectPr
    for c in sp.findall(qn('w:cols')):
        sp.remove(c)
    cols = OxmlElement('w:cols')
    cols.set(qn('w:num'), str(n))
    cols.set(qn('w:space'), str(TW(GAP_CM)))
    sp.append(cols)


def new_section(n):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(sec, n)


# ---------------------------------------------------------------- inline markup
def cite(m):
    nums = []
    for key in [k.strip().lstrip('@') for k in m.group(1).split(';')]:
        assert key in C.REFS, key
        if key not in order:
            order.append(key)
        nums.append(order.index(key) + 1)
    nums, out, i = sorted(set(nums)), [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f'{nums[i]}–{nums[j]}' if j - i >= 2 else ', '.join(map(str, nums[i:j + 1])))
        i = j + 1
    return '[' + ', '.join(out) + ']'


def md(par, text, size=None, italic=False):
    text = re.sub(r'\[(@[^\]]+)\]', cite, text)
    text = re.sub(r'\{T:(\w+)\}', lambda m: VALUES[m.group(1)], text)
    for seg in re.split(r'(\*\*.+?\*\*|\*[^*\s][^*]*?\*|\$[^$]+\$)', text):
        if not seg:
            continue
        if seg.startswith('**'):
            run(par, seg[2:-2], size, bold=True, italic=italic)
        elif seg.startswith('$'):
            for part in re.split(r'([_^]\{[^}]*\})', seg[1:-1]):
                if part.startswith('_{'):
                    run(par, part[2:-1], size, italic=True, va='subscript')
                elif part.startswith('^{'):
                    run(par, part[2:-1], size, italic=part[2:-1].isalpha(), va='superscript')
                elif part:
                    run(par, part, size, italic=True)
        elif seg.startswith('*'):
            run(par, seg[1:-1], size, italic=True)
        else:
            run(par, seg, size, italic=italic)


def run(par, text, size=None, bold=False, italic=False, va=None):
    r = par.add_run(text)
    r.bold, r.italic = bold or None, italic or None
    if size:
        r.font.size = Pt(size)
    if va:
        r.font.superscript, r.font.subscript = va == 'superscript', va == 'subscript'
    return r


def para(text='', size=None, first=False, align=None, before=0, after=0, italic=False, indent=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0) if (first or not indent) else Cm(0.4)
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    if align is not None:
        pf.alignment = align
    md(p, text, size, italic)
    return p


# ---------------------------------------------------------------- numbers from the statistics
def ms(s, nd=3):
    m = re.match(r'\s*([-\d.]+)(?:\s*±\s*([-\d.]+))?', str(s))
    if not m:
        return '–'
    return f'{float(m.group(1)):.{nd}f}' + (f' ± {float(m.group(2)):.{nd}f}' if m.group(2) else '')


SA2 = pd.read_csv(SA / 'table2_main.csv', index_col=0)
SA4 = pd.read_csv(SA / 'table4_partial_labels.csv', index_col=0)
SB1 = pd.read_csv(SB / 'tableSB1_main.csv', index_col=0)
SB2 = pd.read_csv(SB / 'tableSB2_auto_dice_by_site.csv', index_col=0)
first = lambda s: ms(s).split(' ±')[0]  # noqa: E731
VALUES = {'sa_fedclasp': first(SA2.loc['SA_fedclasp', 'auto Dice']), 'sa_fedavg': first(SA2.loc['SA_fedavg', 'auto Dice']),
          **{f'sb_{a}': first(SB1.loc[f'SB_{a}', 'auto Dice']) for a in ('fedclasp', 'fedavg', 'menu', 'condist', 'local', 'central')}}


def sb_delta_vs_fedavg(arm):
    vols = lambda e: [v for v in (load(ROOT / 'results' / 'phase1', f'{e}_s{s}')['volumes'] for s in range(3)) if v is not None]
    n, d, lo, hi, p = paired(patient(vols(arm), 'auto'), patient(vols('SB_fedavg'), 'auto'))
    return f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]'.replace('-', '−')


# ---------------------------------------------------------------- tables, figures, equations, algorithm
def borders(tbl, inner_header=True):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for side, sz in (('top', 8), ('bottom', 8)):
        el = OxmlElement(f'w:{side}')
        el.set(qn('w:val'), 'single'), el.set(qn('w:sz'), str(sz)), el.set(qn('w:space'), '0'), el.set(qn('w:color'), '000000')
        b.append(el)
    for side in ('left', 'right', 'insideV', 'insideH'):
        el = OxmlElement(f'w:{side}')
        el.set(qn('w:val'), 'nil')
        b.append(el)
    tblPr.append(b)
    if inner_header:
        for cell in tbl.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tb = OxmlElement('w:tcBorders')
            el = OxmlElement('w:bottom')
            el.set(qn('w:val'), 'single'), el.set(qn('w:sz'), '4'), el.set(qn('w:space'), '0'), el.set(qn('w:color'), '000000')
            tb.append(el)
            tcPr.append(tb)


def caption(label, text, size=8.5, keep=True, after=4, before=4):
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
    p.paragraph_format.keep_with_next = keep
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run(p, label + ' ', size, bold=True)
    md(p, text, size)
    return p


def table(rows, widths_cm, header_rows=1, size=7.5, bold_rows=(), group_rows=()):
    tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.width = Cm(widths_cm[j])
            p = cell.paragraphs[0]
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            if i in group_rows and j == 0:
                run(p, val, size, italic=True)
            else:
                md(p, val, size)
                if i < header_rows or i in bold_rows:
                    for r in p.runs:
                        r.bold = True
        if i in group_rows:
            merged = tbl.cell(i, 0).merge(tbl.cell(i, len(row) - 1))
            for extra in merged.paragraphs[1:]:
                extra._p.getparent().remove(extra._p)
    for j, w in enumerate(widths_cm):
        tbl.columns[j].width = Cm(w)
    borders(tbl)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def figure(name, width, text):
    if width == 'full':
        new_section(1)
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before, p.paragraph_format.keep_with_next = Pt(6), True
    p.add_run().add_picture(str(HERE / 'figures' / f'{name}.png'), width=Cm(FULL_CM if width == 'full' else COL_CM))
    label, rest = re.match(r'\*\*(Fig\. \d+)\*\*\s*(.*)', text).groups()
    caption(label, rest, keep=False, after=8)
    if width == 'full':
        new_section(2)


def equation(key, num):
    xml = (f'<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
           f'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"><w:pPr><w:tabs>'
           f'<w:tab w:val="center" w:pos="{TW(COL_CM / 2)}"/><w:tab w:val="right" w:pos="{TW(COL_CM)}"/></w:tabs>'
           f'<w:spacing w:before="80" w:after="80"/><w:jc w:val="left"/></w:pPr><w:r><w:tab/></w:r>{C.EQ[key]}'
           f'<w:r><w:tab/><w:t>({num})</w:t></w:r></w:p>')
    doc.element.body.append(parse_xml(xml))
    # the body's final sectPr must stay last: move it after the appended paragraph
    body = doc.element.body
    sp = body.find(qn('w:sectPr'))
    body.remove(sp), body.append(sp)


def algorithm():
    lines = [('io', k, v) for k, v in C.ALG_IO] + [('ln', lvl, txt) for lvl, txt in C.ALG]
    tbl = doc.add_table(rows=2, cols=1)
    tbl.autofit = False
    head = tbl.cell(0, 0).paragraphs[0]
    head.paragraph_format.keep_with_next = True
    t1, t2 = C.ALG_TITLE.split(' ', 2)[:2], C.ALG_TITLE.split(' ', 2)[2]
    run(head, ' '.join(t1) + ' ', 8.5, bold=True), run(head, t2, 8.5)
    cell = tbl.cell(1, 0)
    num = 0
    for k, (kind, a, txt) in enumerate(lines):
        p = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
        pf = p.paragraph_format
        pf.alignment, pf.keep_with_next = WD_ALIGN_PARAGRAPH.LEFT, k < len(lines) - 1
        if kind == 'io':
            pf.left_indent, pf.first_line_indent = Cm(1.25), Cm(-1.25)
            pf.tab_stops.add_tab_stop(Cm(1.25))
            run(p, a, 8, bold=True), run(p, '\t', 8)
        else:
            num += 1
            left = 0.55 + 0.4 * a
            pf.left_indent, pf.first_line_indent = Cm(left), Cm(-left)
            pf.tab_stops.add_tab_stop(Cm(left))
            run(p, f'{num}:', 8), run(p, '\t', 8)
        md(p, txt, 8)
    for c in (tbl.cell(0, 0), cell):
        c.width = Cm(COL_CM)
    borders(tbl)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


NAMES = {'central': 'Centralised', 'local': 'Local only', 'fedavg': 'FedAvg', 'fedprox': 'FedProx', 'naive': 'FedAvg-naive',
         'ffa': 'FFA-LoRA', 'fedsa': 'FedSA-LoRA', 'iat': 'IAT', 'menu': 'Label-aware averaging',
         'condist': 'Distillation', 'fedclasp_norw': 'FedCLASP w/o reweighting', 'fedclasp': 'FedCLASP (ours)'}


def table_block(name):
    counters['table'] += 1
    n = counters['table']
    if name == 'datasets':
        caption(f'Table {n}', 'Sites, scans per split and number of labelled structures. In S-B, 40 test scans per '
                              'dataset were evaluated (in parentheses).')
        rows = [['Site', 'Train', 'Val.', 'Test', 'Labels'],
                ['S-A: TotalSegmentator v3, protocol P1', '', '', '', ''],
                ['Institute J (adults)', '1,050', '117', '55', '95'],
                ['Other institutes', '311', '34', '29', '42'],
                ['No institute (mostly children)', '247', '27', '25ᵃ', '22'],
                ['S-B: one site per dataset', '', '', '', ''],
                ['TotalSegmentator v3', '1,608', '178', '109 (40)', '117'],
                ['AMOS (CT)', '210', '30', '60 (40)', '14'],
                ['KiTS23', '342', '49', '98 (40)', '4'],
                ['Pediatric-CT-SEG', '251', '36', '72 (40)', '16']]
        table(rows, [3.05, 1.15, 0.95, 1.55, 1.3], group_rows=(1, 5))
        para('ᵃ 20 of them children.', size=7.5, indent=False, after=4)
    elif name == 'sa_main':
        new_section(1)
        caption(f'Table {n}', 'Scenario S-A: results on the 109 test scans (mean ± SD over three seeds). Auto: automatic '
                              'mode; unannotated: Dice on structures annotated only at sites other than the patient’s (96 '
                              'patients); FP and missed: structures per scan in automatic mode; oracle and 3D box: '
                              'prompted references that use the reference mask.')
        arms = ['central', 'local', 'fedavg', 'fedprox', 'naive', 'ffa', 'fedsa', 'iat', 'menu', 'condist', 'fedclasp_norw',
                'fedclasp']
        rows = [['Method', 'Auto Dice', 'Auto NSD', 'Auto Dice, unannotated', 'FP / scan', 'Missed / scan',
                 'Oracle Dice', '3D-box Dice']]
        for a in arms:
            r2, r4 = SA2.loc[f'SA_{a}'], SA4.loc[f'SA_{a}']
            rows.append([NAMES[a], ms(r2['auto Dice']), ms(r2['auto NSD']), ms(r4['auto: not annotated']),
                         ms(r2['auto false-positive structures / scan'], 1), ms(r2['auto missed structures / scan'], 1),
                         ms(r2['oracle Dice']), ms(r2['box3d Dice'])])
        rows.append(['Fully supervised 3D references (all labels, centralised)'] + [''] * 7)
        rows.append(['nnU-Net v2, ResEnc-M (ours)', '0.865', '–', '–', '–', '–', '–', '–'])
        rows.append(['TotalSegmentator (released)', '0.885', '–', '–', '–', '–', '–', '–'])
        table(rows, [3.9, 1.95, 1.95, 2.2, 1.55, 1.55, 1.95, 1.95], bold_rows=(len(arms),), group_rows=(len(arms) + 1,))
        new_section(2)
    elif name == 'sb_main':
        new_section(1)
        caption(f'Table {n}', 'Scenario S-B: automatic Dice per patient on 160 test scans (40 per dataset; each scan scored '
                              'on its own dataset’s structures), mean ± SD over seeds; the last column gives the paired '
                              'difference to FedAvg over 159 patients with its 95% bootstrap interval.')
        arms = ['local', 'central', 'fedavg', 'menu', 'condist', 'fedclasp_norw', 'fedclasp']
        rows = [['Method', 'Seeds', 'All datasets', 'AMOS', 'KiTS23', 'Pediatric', 'TotalSeg.', 'Oracle Dice',
                 'Δ vs FedAvg [95% CI]']]
        for a in arms:
            r1, r2 = SB1.loc[f'SB_{a}'], SB2.loc[f'SB_{a}']
            rows.append([NAMES[a], str(int(r1['seeds'])), ms(r1['auto Dice']), first(r2['amos']), first(r2['kits23']),
                         first(r2['pediatric']), first(r2['totalseg']), first(r1['oracle Dice']),
                         '–' if a == 'fedavg' else sb_delta_vs_fedavg(f'SB_{a}')])
        table(rows, [3.3, 1.2, 2.0, 1.3, 1.35, 1.5, 1.6, 1.85, 3.3], bold_rows=(len(arms),))
        new_section(2)


# ---------------------------------------------------------------- document
def front_matter():
    p = para(C.TITLE, size=16, first=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=8)
    for r in p.runs:
        r.bold = True
    para(C.AUTHORS, size=11, first=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=4)
    for a in C.AFFIL:
        para(a, size=8.5, first=True, align=WD_ALIGN_PARAGRAPH.LEFT, italic=True)
    para(C.CORR, size=8.5, first=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=10)
    para('**Abstract**', size=10, first=True, after=3)
    for head, text in C.ABSTRACT:
        para(f'**{head}** {text}', size=9, first=True, after=3)
    para('**Keywords** ' + ' · '.join(C.KEYWORDS), size=9, first=True, before=3, after=6)


def body(blocks):
    prev = None
    for b in blocks:
        kind = b[0]
        if kind == 'h1':
            doc.add_paragraph(b[1], style='Heading 1')
        elif kind == 'h2':
            doc.add_paragraph(b[1], style='Heading 2')
        elif kind == 'p':
            para(b[1], first=prev in ('h1', 'h2', 'fig', 'table', 'alg', None))
        elif kind == 'bullets':
            for item in b[1]:
                p = para('• ' + item, indent=False)
                p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.4), Cm(-0.3)
        elif kind == 'eq':
            equation(b[1], b[2])
        elif kind == 'fig':
            figure(b[1], b[2], b[3])
        elif kind == 'table':
            table_block(b[1])
        elif kind == 'alg':
            algorithm()
        prev = kind


def back_matter():
    doc.add_paragraph('Declarations', style='Heading 1')
    for head, text in C.DECLARATIONS:
        para(f'**{head}** {text}', first=True, after=2)
    body(C.APPENDIX)
    doc.add_paragraph('References', style='Heading 1')
    for i, key in enumerate(order, 1):
        p = para(f'{i}. ' + C.REFS[key], size=8, indent=False)
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.5), Cm(-0.5)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    new_section(2)  # a continuous break at the end makes Word balance the two columns of the last page


def main():
    setup()
    front_matter()
    new_section(2)
    body(C.BODY)
    back_matter()
    unused = sorted(set(C.REFS) - set(order))
    if unused:
        print('references never cited:', unused)
    doc.save(OUT)
    print('wrote', OUT, '| references:', len(order))


if __name__ == '__main__':
    main()
