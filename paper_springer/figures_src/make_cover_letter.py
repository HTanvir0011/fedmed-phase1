"""Cover letter (Word) for the Springer submission. Numbers are the manuscript's. Placeholders in [brackets] are for the
authors (journal, editor, names). Usage: python make_cover_letter.py <out.docx>"""
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

doc = Document()
st = doc.styles['Normal']
st.font.name, st.font.size = 'Arial', Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Pt(64)


def para(text, bold=False, space=6, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    p.paragraph_format.space_after = Pt(space)
    if align:
        p.alignment = align
    return p


para('[Date]', align=WD_ALIGN_PARAGRAPH.RIGHT)
para('The Editor-in-Chief\n[Journal name]\nSpringer Nature', space=10)
para('Dear [Editor name],', space=8)
para('We submit the manuscript "Federated adaptation of the Segment Anything Model for whole-body CT: prompted '
     'segmentation transfers, automatic localisation does not" for consideration as an original research article in '
     '[Journal name].')
para('Hospitals increasingly want to train segmentation models together without sharing images. Promptable foundation '
     'models such as the Segment Anything Model (SAM) look like a natural basis for this, because one model can learn '
     'from the different structures that each hospital happens to annotate. Whether such a federated model can segment '
     'the whole body automatically, without a clinician drawing a prompt, had not been tested.')
para('We built FedCLASP, a federated self-prompting SAM for partially labelled CT, and benchmarked it against eleven '
     'federated, personalised and partial-label baselines and two federated 3D nnU-Net models, three seeds each, in a '
     'three-site federation built from TotalSegmentator (1,895 scans, 117 structures) and a real federation of four '
     'public datasets (339 test scans). Before the decisive experiments we fixed a decision rule for what would justify '
     'a new-method claim. It was not met, and we say so. Instead, the study locates where federated automatic '
     'segmentation fails:')
for b in ['With correct boxes, every non-personalised federated SAM variant reached a Dice score of 0.83; without '
          'prompts the best reached 0.31 (centralised training 0.42).',
          'Localisation, not mask quality, caused 69% of the automatic-mode gap; 42% of ribs and vertebrae were '
          'segmented at a neighbouring level, and centralised training made the same error.',
          'Boxes from federated 3D models closed 40-46% of the gap but left SAM below the 3D models themselves '
          '(0.514-0.522 versus 0.560-0.566); only a centrally trained localiser closed 94%.',
          "FedCLASP's 0.034 Dice advantage over FedAvg disappeared at matched compute and reversed in the real "
          'federation (-0.053), where the gradients sent by different sites were less aligned.']:
    p = doc.add_paragraph(b, style='List Bullet')
    p.paragraph_format.space_after = Pt(3)
para('')
para('We believe these findings will interest readers of [Journal name] who develop or deploy federated and '
     'foundation-model segmentation: they show what such systems can and cannot do today and how they should be '
     'evaluated, namely in automatic mode, at matched compute and in real federations.')
para('This manuscript is original, has not been published before and is not under consideration by another journal. '
     'All data are public, and the code will be made available on publication [TODO: repository link]. The authors '
     'declare no competing interests [TODO: confirm]. All authors have approved the submission.')
para('Sincerely,', space=2)
para('[Corresponding author name]\n[Affiliation]\n[Institutional e-mail]')
doc.save(sys.argv[1])
print('saved', sys.argv[1])
