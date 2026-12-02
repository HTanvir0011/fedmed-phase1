"""Small helpers over python-pptx for the paper's diagrams: white shapes with coloured borders (filled colour only on the
smallest elements), Arial text, arrows, and export to PDF/PNG through PowerPoint (COM)."""
import subprocess
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Mm, Pt

NPG = dict(red='E64B35', cyan='4DBBD5', teal='00A087', navy='3C5488', salmon='F39B7F', greyblue='8491B4',
           lteal='91D1C2', dred='DC0000', brown='7E6148', beige='B09C85')
INK, MUTED, LINE = '222222', '595959', 'A6A6A6'


def rgb(h):
    return RGBColor.from_string(h)


class Slide:
    def __init__(self, w_mm, h_mm):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Mm(w_mm), Mm(h_mm)
        self.s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.sh = self.s.shapes

    # ---- shapes
    def shape(self, kind, x, y, w, h, fill=None, line=None, lw=0.75, dash=False, rounding=None, rot=0):
        s = self.sh.add_shape(kind, Mm(x), Mm(y), Mm(w), Mm(h))
        if fill is None:
            s.fill.background()
        else:
            s.fill.solid()
            s.fill.fore_color.rgb = rgb(fill)
        if line is None:
            s.line.fill.background()
        else:
            s.line.color.rgb = rgb(line)
            s.line.width = Pt(lw)
            if dash:
                ln = s.line._get_or_add_ln()
                pd = etree.SubElement(ln, qn('a:prstDash'))
                pd.set('val', 'dash')
        if rounding is not None and len(s.adjustments):
            s.adjustments[0] = rounding
        if rot:
            s.rotation = rot
        s.shadow.inherit = False
        s.text_frame.text = ''
        return s

    def box(self, x, y, w, h, line, fill='FFFFFF', lw=0.9, rounding=0.06, dash=False):
        return self.shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, line=line, lw=lw, rounding=rounding, dash=dash)

    def rect(self, x, y, w, h, fill=None, line=None, lw=0.5, dash=False):
        return self.shape(MSO_SHAPE.RECTANGLE, x, y, w, h, fill=fill, line=line, lw=lw, dash=dash)

    def oval(self, x, y, w, h, fill=None, line=None, lw=0.6):
        return self.shape(MSO_SHAPE.OVAL, x, y, w, h, fill=fill, line=line, lw=lw)

    def text(self, x, y, w, h, txt, size=7, color=INK, bold=False, italic=False, align='c', anchor='m', font='Arial',
             runs=None):
        tb = self.sh.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for side in ('margin_left', 'margin_right', 'margin_top', 'margin_bottom'):
            setattr(tf, side, 0)
        tf.vertical_anchor = dict(t=MSO_ANCHOR.TOP, m=MSO_ANCHOR.MIDDLE, b=MSO_ANCHOR.BOTTOM)[anchor]
        lines = txt.split('\n') if runs is None else [None]
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = dict(l=PP_ALIGN.LEFT, c=PP_ALIGN.CENTER, r=PP_ALIGN.RIGHT)[align]
            p.line_spacing = 0.95
            for (t, kw) in (runs if runs is not None else [(ln, {})]):
                r = p.add_run()
                r.text = t
                f = r.font
                f.name = kw.get('font', font)
                f.size = Pt(kw.get('size', size))
                f.bold = kw.get('bold', bold)
                f.italic = kw.get('italic', italic)
                f.color.rgb = rgb(kw.get('color', color))
                if kw.get('sub'):
                    r._r.get_or_add_rPr().set('baseline', '-25000')
                if kw.get('sup'):
                    r._r.get_or_add_rPr().set('baseline', '30000')
        return tb

    def picture(self, path, x, y, w, h=None, line=None, lw=0.5):
        p = self.sh.add_picture(str(path), Mm(x), Mm(y), Mm(w), Mm(h) if h else None)
        if line:
            p.line.color.rgb = rgb(line)
            p.line.width = Pt(lw)
        return p

    def line(self, x1, y1, x2, y2, color=MUTED, lw=0.75, head=None, tail=None, dash=False):
        c = self.sh.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
        c.line.color.rgb = rgb(color)
        c.line.width = Pt(lw)
        ln = c.line._get_or_add_ln()
        if dash:
            pd = etree.SubElement(ln, qn('a:prstDash'))
            pd.set('val', 'dash')
        for tag, kind in (('a:headEnd', head), ('a:tailEnd', tail)):
            if kind:
                e = etree.SubElement(ln, qn(tag))
                e.set('type', kind)
                e.set('w', 'med')
                e.set('len', 'med')
        return c

    def arrow(self, x1, y1, x2, y2, color=MUTED, lw=0.9, dash=False):
        return self.line(x1, y1, x2, y2, color=color, lw=lw, tail='triangle', dash=dash)

    def elbow(self, pts, color=MUTED, lw=0.8, end=True):
        for i in range(len(pts) - 1):
            last = i == len(pts) - 2
            self.line(*pts[i], *pts[i + 1], color=color, lw=lw, tail='triangle' if (last and end) else None)

    def save(self, path_pptx):
        path_pptx = Path(path_pptx)
        self.prs.save(path_pptx)
        return path_pptx


def export(pptx_path, pdf_path, png_path=None, png_width_px=2400):
    """PowerPoint COM: slide 1 -> vector PDF (fonts embedded) and optionally a PNG preview."""
    pptx_path, pdf_path = Path(pptx_path).resolve(), Path(pdf_path).resolve()
    ps = f"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open('{pptx_path}', $true, $false, $false)
$pres.SaveAs('{pdf_path}', 32)
"""
    if png_path:
        ps += f"$pres.Slides(1).Export('{Path(png_path).resolve()}', 'PNG', {png_width_px})\n"
    ps += "$pres.Close()\n$app.Quit()\n"
    r = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(r.stderr or r.stdout)
