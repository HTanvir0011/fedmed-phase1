"""Push or fetch the CPU kernels that run phase2_confusion.py collect on the label maps of our own diagnostics kernels
(no GPU quota; nothing large is downloaded: only the confusion CSVs come back).
Tokens only via env var. Usage (repo dir, FEDMED_ACCOUNTS_FILE set):
    python conf_push.py push  user=kernel1+kernel2 ...
    python conf_push.py fetch user=kernel ...     # -> results/phase2_conf/*.csv, prints the state of each"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

toks = K.accounts()
action, items = sys.argv[1], sys.argv[2:]
CMD = 'python phase2_confusion.py collect --prepared {PREPARED} --inputs /kaggle/input --out /kaggle/working/conf'
# phase2_confusion.py joins the code bundle in this process only, so kaggle_run.CODE (the scheduler's code version) is unchanged
BOOT = "import kaggle_run as R; R.CODE.append('phase2_confusion.py'); R.main()"


def env(user):
    return {**os.environ, 'KAGGLE_API_TOKEN': toks[user], 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}


def run(args, user):
    p = subprocess.run(args, env=env(user), capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=1800)
    return (p.stdout + p.stderr).strip()


for item in items:
    user, kernels = (item.split('=') + [''])[:2]
    if action == 'push':
        out = run([sys.executable, '-c', BOOT, 'push', 'fedmed-conf', '--cpu', '--no-data', '--datasets',
                   f'{user}/fedmed-prepared', '--after', *kernels.split('+'), '--', *CMD.split()], user)
        print(user, 'push:', out.splitlines()[-1:], flush=True)
    else:
        st = run(['kaggle', 'kernels', 'status', f'{user}/fedmed-conf'], user).splitlines()[-1:]
        state = next((s for s in ('COMPLETE', 'ERROR', 'RUNNING', 'QUEUED', 'CANCEL') if st and s in st[0].upper()), st)
        if state == 'COMPLETE':
            tmp = Path(tempfile.mkdtemp())
            run(['kaggle', 'kernels', 'output', f'{user}/fedmed-conf', '-p', str(tmp)], user)
            dst = Path('results/phase2_conf')
            dst.mkdir(parents=True, exist_ok=True)
            # kernels pushed before the fix named files after the mount folder ('notebooks__<run>.csv'): fetch user=kernel
            got = [shutil.copy(f, dst / (f.name if f.name.startswith('fedmed-') else f"{kernels}__{f.name.split('__', 1)[1]}"))
                   for f in tmp.glob('**/conf/*.csv')]
            log = next(iter(tmp.glob('*.log')), None)
            print(user, state, 'fetched', [Path(g).name for g in got], flush=True)
            if not got and log:
                print(log.read_text(encoding='utf-8', errors='replace')[-1500:])
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(user, state, flush=True)
