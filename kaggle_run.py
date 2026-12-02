"""Run a project command as a private Kaggle script kernel via the Kaggle API, then fetch its outputs.

    python kaggle_run.py push fedmed-prepare --cpu -- python prepare_data.py --root {ROOT} --out /kaggle/working/prepared --workers 4
    python kaggle_run.py push fedmed-e3-dual --after fedmed-prepare -- python train.py --set data.root={ROOT} data.prepared={PREPARED} model.checkpoint=facebook/sam-vit-base --out /kaggle/working/runs/E3_dual
    python kaggle_run.py status fedmed-e3-dual
    python kaggle_run.py pull fedmed-e3-dual        # -> kaggle_outputs/fedmed-e3-dual/

The local working copy of the code is embedded in the kernel, so a push runs exactly what is on disk here.
Inside Kaggle, {ROOT} becomes the TotalSegmentator folder, {PREPARED} the attached prepare_data.py output and
{RUN:runs/E3_dual} that training run inside an attached kernel output (inputs are read-only: write to /kaggle/working).
Needs KAGGLE_API_TOKEN in the environment (it is never written to disk by this script).
"""
import argparse
import base64
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

USER = os.environ.get('KAGGLE_USER', 'shadmanshahriarmahi')  # the account KAGGLE_API_TOKEN belongs to
PREPARED_DATASET = f'{USER}/fedmed-prepared'  # prepare_data.py output (merged labels, splits, audit)
CT_KERNELS = [f'fedmed-ct-{k}' for k in range(4)]  # fetch_ct.py outputs: the CTs (Kaggle never finished processing the 37 GB zip as a dataset)
CODE = ['fedmed_lora', 'configs', 'prepare_data.py', 'train.py', 'evaluate.py', 'predict.py', 'benchmark.py',
        'fetch_ct.py', 'fetch_sb.py', 'totalseg_predict.py', 'nnunet_prepare.py', 'phase2_grad.py', 'requirements.txt']

BOOT = r'''import base64, io, os, subprocess, sys, tarfile
from pathlib import Path

def first(patterns):
    for p in patterns:
        hits = sorted(Path('/kaggle/input').glob(p))
        if hits:
            return hits[0]

code = Path('/tmp/fedmed_code')
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall(code, filter='data')
cts = [p for d in range(2, 7) for p in sorted(Path('/kaggle/input').glob('*/' * d + 'ct.nii.gz'))]
splits = first(['*/splits.json', '*/*/splits.json', '*/*/*/splits.json', '*/*/*/*/splits.json', '*/prepared/splits.json'])
roots = sorted({p.parent.parent for p in cts})
root = roots[0] if len(roots) == 1 else ''
if len(roots) > 1:  # CT parts from several fetch_ct.py kernels: one root of per-subject symlinks
    root = Path('/tmp/ct_root')
    root.mkdir(exist_ok=True)
    for p in cts:
        if not (root / p.parent.name).exists():
            (root / p.parent.name).symlink_to(p.parent)
print('CT volumes found:', len({p.parent.name for p in cts}), flush=True)
prepared = splits.parent if splits else ''
for p in sorted(Path('/kaggle/input').glob('*/*'))[:20]: print('input:', p, flush=True)
print('ROOT =', root, '| PREPARED =', prepared, flush=True)
subprocess.run('nvidia-smi', shell=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(code / 'requirements.txt')], check=True)
def run_dir(m):  # {RUN:runs/E3_dual} -> that training run inside an attached kernel output
    hit = first([f'*/{m.group(1)}/config.json', f'*/*/{m.group(1)}/config.json'])
    return str(hit.parent) if hit else m.group(0)

import re
cmd = re.sub(r'\{RUN:([^}]+)\}', run_dir, CMD.replace('{ROOT}', str(root)).replace('{PREPARED}', str(prepared)))
print('running:', cmd, flush=True)
sys.exit(subprocess.run(cmd, shell=True, cwd=code).returncode)
'''


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for name in CODE:
            tar.add(name, filter=lambda t: None if '__pycache__' in t.name else t)
    return base64.b64encode(buf.getvalue()).decode()


def kaggle(*args):
    # UTF-8 mode: the Windows code page cannot encode the progress bars in Kaggle logs
    return subprocess.run(['kaggle', '-W', *args], check=True, env={**os.environ, 'PYTHONUTF8': '1'})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['push', 'status', 'pull'])
    ap.add_argument('name', help='kernel slug, e.g. fedmed-e3-dual')
    ap.add_argument('--cpu', action='store_true', help='no GPU (data preparation)')
    ap.add_argument('--accelerator', default='NvidiaTeslaT4', help='Kaggle machine_shape, e.g. NvidiaTeslaT4 or NvidiaL4')
    ap.add_argument('--after', nargs='*', default=[], help='kernels whose outputs are attached as inputs')
    ap.add_argument('--no-data', action='store_true', help='do not attach the TotalSegmentator dataset')
    ap.add_argument('--datasets', nargs='*', default=[], help='further datasets (owner/slug) attached as inputs')
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)  # everything after -- is the command, never parsed here
    a, cmd = ap.parse_args(argv[:cut]), argv[cut + 1:]
    kid = f'{USER}/{a.name}'
    if a.action == 'status':
        return kaggle('kernels', 'status', kid)
    if a.action == 'pull':
        out = Path('kaggle_outputs') / a.name
        out.mkdir(parents=True, exist_ok=True)
        return kaggle('kernels', 'output', kid, '-p', str(out))
    if not cmd:
        sys.exit('give the command after --')
    job = Path('kaggle_jobs') / a.name
    job.mkdir(parents=True, exist_ok=True)
    (job / 'script.py').write_text(f'CODE = {bundle()!r}\nCMD = {shlex.join(cmd)!r}\n' + BOOT, encoding='utf-8')
    meta = dict(id=kid, title=a.name, code_file='script.py', language='python', kernel_type='script', is_private=True,
                enable_gpu=not a.cpu, enable_tpu=False, enable_internet=True,
                dataset_sources=([] if a.no_data else [PREPARED_DATASET]) + a.datasets,
                kernel_sources=[f'{USER}/{k}' for k in a.after + ([] if a.no_data else CT_KERNELS)], competition_sources=[], model_sources=[],
                machine_shape='' if a.cpu else a.accelerator)
    (job / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    kaggle('kernels', 'push', '-p', str(job))


if __name__ == '__main__':
    main()
