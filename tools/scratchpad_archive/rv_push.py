"""Evaluation kernels for the revision (referee report of 7 Dec 2026). Uploads the runs' checkpoints (run/ without
last.pt; sites/ kept for per-site models) and, with --boxes, 3D label maps for evaluate.py --box-dir as a private dataset
<name>-ckpt on one account, then pushes a two-GPU kernel that evaluates the runs on the test scans, alternating between
the GPUs, and runs --post once all have finished.
  default  scenario S-A, on the account's TotalSegmentator data ({ROOT}, {PREPARED});
  --sb     scenario S-B, on an S-B host: its packages merged with TotalSegmentator into /tmp/sb, as sb_push.py does.
Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set):
    python tools/scratchpad_archive/rv_push.py --user U --name fedmed-rv-a1 --boxes results/phase1/TotalSeg/run/preds \
        --eval "--prompts auto_t0.3 pred3d hybrid --dice-only --save-nifti 0" SA_fedclasp_s0 SA_fedavg_s0"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--user', required=True)
ap.add_argument('--name', required=True, help='kernel slug; the dataset is <name>-ckpt')
ap.add_argument('--sb', action='store_true', help='scenario S-B (an S-B host)')
ap.add_argument('--boxes', help='folder of 3D label maps <subject>.nii.gz (modes pred3d, hybrid)')
ap.add_argument('--eval', required=True, help='evaluate.py options (later ones win over the defaults here)')
ap.add_argument('--post', default='', help='shell command run once every evaluation has finished')
ap.add_argument('--code', nargs='*', default=[], help='files added to the code bundle of this push only')
ap.add_argument('--dry', action='store_true', help='print the kernel command; upload and push nothing')
ap.add_argument('runs', nargs='+')
a = ap.parse_args()

data = 'data.root=/tmp/sb/root data.prepared=/tmp/sb/prepared' if a.sb else 'data.root={ROOT} data.prepared={PREPARED}'
merge = ("python -c \"import fetch_sb; from pathlib import Path; fetch_sb.merge('/tmp/sb', '{ROOT}', '{PREPARED}', "
         "sorted(set(p.parents[1] for p in Path('/kaggle/input').glob('**/sb/prepared/subjects.csv'))))\"; "
         "echo \"merged: $(ls /tmp/sb/root | wc -l) scans\"; ") if a.sb else ''
# Kaggle stores an uploaded .nii.gz as .nii; evaluate.py reads <subject>.nii.gz, so gzip them back into /tmp/boxes
boxes = ('B=$(dirname "$(find /kaggle/input -path "*/boxes/*.nii*" | head -1)"); mkdir -p /tmp/boxes; '
         'for f in "$B"/*; do case "$f" in *.gz) cp "$f" /tmp/boxes/;; *) gzip -1 -c "$f" > "/tmp/boxes/$(basename "$f").gz";; '
         'esac; done; echo "boxes: $(ls /tmp/boxes | wc -l) from $B"; ') if a.boxes else ''
ev = ('R=$(dirname "$(find /kaggle/input -path "*/$1/run/config.json" | head -1)"); CUDA_VISIBLE_DEVICES=$2 python evaluate.py '
      '--run "$R" --split test --overlays 0 --workers 2 --out /kaggle/working/out/$1 --results /kaggle/working/out/$1/results.csv'
      + (' --box-dir /tmp/boxes' if a.boxes else '') + f' {a.eval} --set {data}')
cmd = (merge + boxes + 'ev() { ' + ev + ' > /kaggle/working/log_$1.log 2>&1; echo "$1 exit $?"; }; mkdir -p /kaggle/working/out; '
       + ' & '.join('(' + '; '.join(f'ev {e} {g}' for e in rs) + ')' for g, rs in enumerate([a.runs[0::2], a.runs[1::2]]) if rs)
       + ' & wait; tail -n 3 /kaggle/working/log_*.log' + (f'; {a.post}' if a.post else ''))
if a.dry:
    sys.exit(print(cmd))

env = {**os.environ, 'KAGGLE_API_TOKEN': K.accounts()[a.user], 'KAGGLE_USER': a.user, 'PYTHONUTF8': '1',
       'MSYS_NO_PATHCONV': '1'}
kg = lambda *x: subprocess.run(['kaggle', *x], env=env, capture_output=True, text=True, encoding='utf-8',  # noqa: E731
                               errors='replace', timeout=1800)
folder = Path(__file__).resolve().parent / 'rv_ds' / a.name
if folder.exists():
    shutil.rmtree(folder)
for e in a.runs:
    src = Path('results/phase1') / e / 'run'
    assert (src / 'config.json').exists(), f'{e}: no run folder'
    shutil.copytree(src, folder / 'runs' / e / 'run', ignore=shutil.ignore_patterns('last.pt', 'sites_runs', 'log.jsonl'))
if a.boxes:
    shutil.copytree(a.boxes, folder / 'boxes')
slug = f'{a.user}/{a.name}-ckpt'
(folder / 'dataset-metadata.json').write_text(json.dumps({'title': f'{a.name}-ckpt', 'id': slug,
                                                          'licenses': [{'name': 'CC0-1.0'}]}), encoding='utf-8')
r = kg('datasets', 'create', '-p', str(folder), '--dir-mode', 'zip', '-q')
print(a.user, 'dataset:', ((r.stdout + r.stderr).strip().splitlines() or [r.returncode])[-1], flush=True)
st = ''
for _ in range(60):  # Kaggle must finish processing the upload before a kernel can attach it
    st = (kg('datasets', 'status', slug).stdout.strip().splitlines() or [''])[-1].strip()
    if st == 'ready':
        break
    time.sleep(30)
print(a.user, 'dataset status:', st, flush=True)
boot = f'import kaggle_run as R; R.CODE.extend({a.code!r}); R.main()'  # the scheduler's code version stays unchanged
p = subprocess.run([sys.executable, '-c', boot, 'push', a.name, *(['--after', *K.SB_KERNELS] if a.sb else []),
                    '--datasets', slug, '--', 'bash', '-c', cmd], env=env, capture_output=True, text=True,
                   encoding='utf-8', errors='replace', timeout=1800)
print(a.user, a.name, ((p.stdout + p.stderr).strip().splitlines() or [p.returncode])[-1], flush=True)
