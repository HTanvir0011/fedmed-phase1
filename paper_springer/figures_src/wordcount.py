"""Rough word count of main.tex per section (text outside floats), plus caption words. Usage: python wordcount.py main.tex"""
import re
import sys

s = open(sys.argv[1], encoding='utf-8').read()
body = re.sub(r'%.*', '', s.split(r'\begin{document}')[1])
FLOAT = re.compile(r'\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}', re.S)
floats = [m.group(0) for m in FLOAT.finditer(body)]
text = FLOAT.sub('', body)


def words(t):
    t = re.sub(r'\\cite\{[^}]*\}', ' [1] ', t)
    t = re.sub(r'\\(ref|label|eqref)\{[^}]*\}', ' 1 ', t)
    t = re.sub(r'\$[^$]*\$', ' x ', t)
    t = re.sub(r'\\[a-zA-Z]+\*?', ' ', t)
    t = re.sub(r'[{}\[\]]', ' ', t)
    return len([w for w in t.split() if re.search(r'[A-Za-z0-9]', w)])


for sec in re.split(r'\\section\*?\{', text):
    print(f'{words(sec):6d}  {sec.split("}")[0][:45]}')
print('total text words', words(text))
caps = [re.search(r'\\caption\{(.*)\}\\label', f, re.S) for f in floats]
print('caption words', sum(words(c.group(1)) for c in caps if c), 'floats', len(floats))
