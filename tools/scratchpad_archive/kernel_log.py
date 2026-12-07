"""Last lines of a finished kernel's log (prints no tokens). Run from C:\\RR AA: python kernel_log.py user kernel [lines]"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, r'C:\RR AA')
import kaggle_notebook as k

user, kernel = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
with tempfile.TemporaryDirectory() as d:
    print(k.kg(k.accounts()[user], 'kernels', 'output', f'{user}/{kernel}', '-p', d, '--file-pattern', '^$', check=False,
               timeout=600)[-300:])
    text = []
    for p in Path(d).glob('*.log'):
        for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                text += json.loads(line.strip().strip(',[]')).get('data', '').splitlines()
            except ValueError:
                pass
    print('\n'.join(text[-n:]) or 'no log')
