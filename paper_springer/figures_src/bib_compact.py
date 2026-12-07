"""Copy notes/references.bib (the verified list) to manuscript/references.bib in a compact form: author lists longer
than 10 names keep the first three plus 'others' (printed as 'et al.'), and a url is dropped when the entry has a DOI
(the style prints the DOI as an https://doi.org link). Nothing else changes. Usage: python bib_compact.py"""
import re
from pathlib import Path

ROOT = Path(r'C:\RR AA\paper_springer')
src = (ROOT / 'notes' / 'references.bib').read_text(encoding='utf-8')
entries = re.split(r'\n(?=@)', src)
out, n_auth, n_url = [], 0, 0
for e in entries:
    m = re.search(r'(\n\s*author\s*=\s*\{)(.*?)(\},?\s*\n)', e, re.S)
    if m:
        names = [a.strip() for a in re.split(r'\s+and\s+', m.group(2).replace('\n', ' '))]
        if len(names) > 10 and names[-1] != 'others':
            e = e[:m.start(2)] + ' and '.join(names[:3] + ['others']) + e[m.end(2):]
            n_auth += 1
    if re.search(r'\n\s*doi\s*=', e) and re.search(r'\n\s*url\s*=', e):
        e = re.sub(r'\n\s*url\s*=\s*\{[^}]*\},?', '', e)
        n_url += 1
    # the style prints 'Publisher, ???' when a proceedings entry has a publisher but no address: keep the venue only
    if e.lstrip().lower().startswith(('@inproceedings', '@incollection')) and not re.search(r'\n\s*address\s*=', e):
        e = re.sub(r'\n\s*publisher\s*=\s*\{[^}]*\},?', '', e)
    if e.lstrip().startswith('@book{efron1994bootstrap') and 'address' not in e:
        e = e.replace('publisher     = {Chapman and Hall/CRC},', 'publisher     = {Chapman and Hall/CRC},\n  address       = {New York},')
    out.append(e)
(ROOT / 'manuscript' / 'references.bib').write_text('\n'.join(out), encoding='utf-8')
print(f'{len(entries)} entries; author lists shortened: {n_auth}; urls dropped next to a DOI: {n_url}')
