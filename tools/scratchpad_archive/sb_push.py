"""Evaluation-only kernels on an S-B host (revision plan A and C). Uploads the runs' checkpoints (run/ without last.pt,
with sites/ for per-site models) as a private dataset, then pushes a two-GPU kernel that merges the host's S-B packages
with TotalSegmentator exactly as the scheduler's sessions do (fetch_sb.merge) and, runs alternating between the GPUs:
  --job rest  evaluate.py auto + oracle on the S-B test scans the main evaluation left out (--skip-volumes 160);
  --job grad  phase2_grad.py collect (S-A runs on the TotalSegmentator data, S-B runs on the merge).
Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set):
    python sb_push.py --user U --name fedmed-sbrest-1 --job rest SB_fedavg_s0 SB_fedclasp_s0 ..."""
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
ap.add_argument('--job', choices=['rest', 'grad'], required=True)
ap.add_argument('--skip', type=int, default=160, help='rest: scans the main evaluation scored (its --max-volumes)')
ap.add_argument('--args', default='', help='extra arguments for evaluate.py / phase2_grad.py (trial runs)')
ap.add_argument('runs', nargs='+')
a = ap.parse_args()
tok = K.accounts()[a.user]
env = {**os.environ, 'KAGGLE_API_TOKEN': tok, 'KAGGLE_USER': a.user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
kg = lambda *x: subprocess.run(['kaggle', *x], env=env, capture_output=True, text=True, encoding='utf-8',  # noqa: E731
                               errors='replace', timeout=1800)

folder = Path(__file__).resolve().parent / 'sb_ds' / a.name
if folder.exists():
    shutil.rmtree(folder)
for e in a.runs:
    src = Path('results/phase1') / e / 'run'
    assert (src / 'config.json').exists(), f'{e}: no run folder'
    shutil.copytree(src, folder / 'runs' / e / 'run', ignore=shutil.ignore_patterns('last.pt', 'sites_runs', 'log.jsonl'))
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

merge = ("python -c \"import fetch_sb; from pathlib import Path; fetch_sb.merge('/tmp/sb', '{ROOT}', '{PREPARED}', "
         "sorted(set(p.parents[1] for p in Path('/kaggle/input').glob('**/sb/prepared/subjects.csv'))))\"; "
         "echo \"merged: $(ls /tmp/sb/root | wc -l) scans\"; ")
find = 'R=$(dirname "$(find /kaggle/input -path "*/$1/run/config.json" | head -1)"); '
if a.job == 'rest':
    body = (f'CUDA_VISIBLE_DEVICES=$2 python evaluate.py --run "$R" --split test --prompts auto oracle --skip-volumes {a.skip} '
            '--save-nifti 0 --overlays 0 --workers 2 --out /kaggle/working/out/$1 --results /kaggle/working/out/$1/results.csv '
            f'{a.args} --set data.root=/tmp/sb/root data.prepared=/tmp/sb/prepared')
else:
    body = ('case $1 in SA_*) D="data.root={ROOT} data.prepared={PREPARED}";; *) D="data.root=/tmp/sb/root '
            'data.prepared=/tmp/sb/prepared";; esac; CUDA_VISIBLE_DEVICES=$2 python phase2_grad.py collect --run "$R" '
            f'--out /kaggle/working/out {a.args} --set $D')
cmd = (merge + 'ev() { ' + find + body + ' > /kaggle/working/log_$1.log 2>&1; echo "$1 exit $?"; }; mkdir -p /kaggle/working/out; '
       + ' & '.join('(' + '; '.join(f'ev {e} {g}' for e in rs) + ')' for g, rs in enumerate([a.runs[0::2], a.runs[1::2]]) if rs)
       + ' & wait; tail -n 3 /kaggle/working/log_*.log')
p = subprocess.run([sys.executable, 'kaggle_run.py', 'push', a.name, '--after', *K.SB_KERNELS, '--datasets', slug, '--',
                    'bash', '-c', cmd], env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=1800)
print(a.user, a.name, ((p.stdout + p.stderr).strip().splitlines() or [p.returncode])[-1], flush=True)
