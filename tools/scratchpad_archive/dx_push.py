"""Automatic-mode decomposition on Kaggle: for each seed, upload the S-A checkpoints of FedCLASP, FedAvg and centralised
training (run/ folders without last.pt) as a private dataset on one idle account, then push a two-GPU kernel that runs
evaluate.py --prompts auto auto_P auto_B auto_PB oracle on all 109 test scans (label maps saved for later analyses).
Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python dx_push.py [--only <seed>]"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

PLAN = {0: 'ishtiaqueahmed354', 1: 'asirintisarsami', 2: 'tanvirmdmh'}
HERE = Path(__file__).resolve().parent
MODES = 'auto auto_P auto_B auto_PB oracle'
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
only = int(arg('--only', -1)) if '--only' in sys.argv else None
ARMS = arg('--arms', 'fedclasp,fedavg,central').split(',')  # e.g. --arms central --prefix fedmed-dxc --plan 2=<user>
PREFIX = arg('--prefix', 'fedmed-dx')  # a new prefix keeps the outputs (label maps) of earlier kernels
PLAN.update({int(s): u for s, u in (p.split('=') for p in arg('--plan', '').split(',') if p)})
MODES = arg('--modes', MODES.replace(' ', ',')).replace(',', ' ')  # e.g. --modes auto --sets prompt.auto_3d=true
SETS = arg('--sets', '').replace(',', ' ')
BOXES = arg('--boxes', '')  # mode pred3d: a folder of 3D label maps <subject>.nii.gz, uploaded with the checkpoints
toks = K.accounts()


def kg(user, *args, check=True):
    env = {**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
    return subprocess.run(['kaggle', *args], env=env, capture_output=True, text=True, encoding='utf-8', errors='replace',
                          check=check, timeout=1800)


for seed, user in PLAN.items():
    if only is not None and seed != only:
        continue
    runs = [f'SA_{a}_s{seed}' for a in ARMS]
    folder = HERE / 'dx_ds' / user
    if folder.exists():
        shutil.rmtree(folder)
    for e in runs:
        src, dst = Path('results/phase1') / e / 'run', folder / 'dx' / e / 'run'
        dst.mkdir(parents=True)
        for f in src.iterdir():
            if f.is_file() and f.name != 'last.pt':
                shutil.copy(f, dst / f.name)
    if BOXES:
        (folder / 'boxes').mkdir()
        for f in Path(BOXES).glob('*.nii.gz'):
            shutil.copy(f, folder / 'boxes' / f.name)
    name = arg('--dataset', 'fedmed-dx-ckpt')  # a new name when the account already has one (create does not replace it)
    slug = f'{user}/{name}'
    (folder / 'dataset-metadata.json').write_text(json.dumps(
        {'title': name, 'id': slug, 'licenses': [{'name': 'CC0-1.0'}]}), encoding='utf-8')
    r = kg(user, 'datasets', 'create', '-p', str(folder), '--dir-mode', 'zip', '-q', check=False)
    print(user, 'dataset create:', (r.stdout + r.stderr).strip().splitlines()[-1:] if (r.stdout + r.stderr).strip() else r.returncode,
          flush=True)
    for _ in range(60):  # Kaggle must finish processing the upload before a kernel can attach it
        st = kg(user, 'datasets', 'status', slug, check=False).stdout.strip().splitlines()[-1:]  # after a version warning
        st = st[0].strip() if st else ''
        if st == 'ready':
            break
        time.sleep(30)
    print(user, 'dataset status:', st, flush=True)
    box = ' --box-dir /tmp/boxes' if BOXES else ''
    # Kaggle stores an uploaded .nii.gz as .nii; evaluate.py reads <subject>.nii.gz, so gzip them back into /tmp/boxes
    prep = ('B=$(dirname "$(find /kaggle/input -path "*/boxes/*.nii*" | head -1)"); mkdir -p /tmp/boxes; '
            'for f in "$B"/*; do case "$f" in *.gz) cp "$f" /tmp/boxes/;; *) gzip -1 -c "$f" > "/tmp/boxes/$(basename "$f").gz";; '
            'esac; done; echo "boxes: $(ls /tmp/boxes | wc -l) from $B"; ') if BOXES else ''
    ev = prep + (f'ev() {{ R=$(dirname "$(find /kaggle/input -path "*/$1/run/config.json" | head -1)"); '
          f'CUDA_VISIBLE_DEVICES=$2 python evaluate.py --run "$R" --split test --prompts {MODES}{box} --save-nifti 200 '
          f'--overlays 0 --workers 2 --out /kaggle/working/dx/$1 --results /kaggle/working/dx/$1/results.csv '
          f'--set data.root={{ROOT}} data.prepared={{PREPARED}} {SETS} > /kaggle/working/dx_$1.log 2>&1; '
          f'echo "$1 exit $?"; }}; mkdir -p /kaggle/working/dx; '
          + ' & '.join('(' + '; '.join(f'ev {e} {g}' for e in rs) + ')' for g, rs in enumerate([runs[0::2], runs[1::2]]) if rs)
          + ' & wait; tail -n 4 /kaggle/working/dx_*.log')
    env = {**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
    p = subprocess.run([sys.executable, 'kaggle_run.py', 'push', f'{PREFIX}-s{seed}', '--datasets', slug, '--', 'bash', '-c',
                        ev], env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=1800)
    print(user, f'{PREFIX}-s{seed}:', (p.stdout + p.stderr).strip().splitlines()[-1:], flush=True)
