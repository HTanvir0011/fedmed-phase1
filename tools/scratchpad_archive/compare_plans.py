"""Compare the nnU-Net plan kernel's JSON outputs (plans, dataset, splits) of several accounts by SHA-256; the first
account is the reference. Prints no tokens. Run from C:\\RR AA: python compare_plans.py ref_user user ..."""
import hashlib, sys, tempfile
from pathlib import Path
sys.path.insert(0, r'C:\RR AA')
import kaggle_notebook as k

toks, digests = k.accounts(), {}
for user in sys.argv[1:]:
    with tempfile.TemporaryDirectory() as d:
        k.kg(toks[user], 'kernels', 'output', f'{user}/{k.NNUNET_KERNELS[0]}', '-p', d, '--file-pattern', r'.*\.json$',
             check=False, timeout=900)
        digests[user] = {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in Path(d).rglob('*.json')}
ref = sys.argv[1]
for user in sys.argv[2:]:
    same = digests[user] == digests[ref]
    print(user, 'identical to' if same else 'DIFFERS from', ref, f'({len(digests[user])} JSON files)')
    if not same:
        for f in sorted(set(digests[ref]) | set(digests[user])):
            if digests[ref].get(f) != digests[user].get(f):
                print('  ', f, digests[ref].get(f), digests[user].get(f))
