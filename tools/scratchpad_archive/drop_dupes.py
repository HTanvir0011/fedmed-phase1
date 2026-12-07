"""Delete redoyahmmed's duplicate copies of fedmed-sbrest-1/-4 (QUEUED since 28 Nov; user OK on 29 Nov) once each
original's results are in: sb_fetch.py's flag sb_out/<kernel>/fetched names the original's COMPLETE copy and every run of
that kernel has its tables in results/phase2_sbrest. A duplicate stays when its original failed or the download is
incomplete (it may then be needed). Polls every 5 min. Tokens only via env var.
Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python drop_dupes.py"""
import sys
import time
from pathlib import Path

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

HERE, REST = Path(__file__).resolve().parent, Path('results/phase2_sbrest')
DUP, ORIG = 'redoyahmmed', {'fedmed-sbrest-1': 'atikahamed55', 'fedmed-sbrest-4': 'tipusultanprince12'}


def decide(fetched, landed, orig, orig_status):
    """fetched: the flag's words (account, status) or []; landed: every run of the kernel has its tables in REST
    -> 'delete' the duplicate, 'keep: <why>', or 'wait'."""
    if fetched == [orig, 'COMPLETE']:
        return 'delete' if landed else 'keep: the download is incomplete'
    if fetched:
        return f'keep: sb_fetch.py took the copy {fetched}'
    return 'keep: the original failed' if orig_status in ('ERROR', 'CANCEL_ACKNOWLEDGED') else 'wait'


assert decide(['atikahamed55', 'COMPLETE'], True, 'atikahamed55', 'COMPLETE') == 'delete'
assert decide(['atikahamed55', 'COMPLETE'], False, 'atikahamed55', 'COMPLETE').startswith('keep')
assert decide(['redoyahmmed', 'COMPLETE'], True, 'atikahamed55', 'RUNNING').startswith('keep')
assert decide([], False, 'atikahamed55', 'COMPLETE') == 'wait'  # complete, not downloaded yet
assert decide([], False, 'atikahamed55', 'ERROR').startswith('keep')


def log(*a):
    print(time.strftime('%m-%d_%H:%M'), *a, flush=True)


if __name__ == '__main__':
    toks, todo = K.accounts(), dict(ORIG)
    while todo:
        for kernel, orig in list(todo.items()):
            d = HERE / 'sb_out' / kernel
            runs = sorted(p.stem[4:] for p in d.rglob('log_*.log'))
            landed = bool(runs) and all((REST / r / 'metrics_volume.csv').exists() for r in runs)
            fetched = (d / 'fetched').read_text().split() if (d / 'fetched').exists() else []
            what = decide(fetched, landed, orig, K.status(toks[orig], orig, kernel))
            if what == 'wait':
                continue
            if what == 'delete':
                out = K.kg(toks[DUP], 'kernels', 'delete', '-y', f'{DUP}/{kernel}', check=False)
                what = (f'original from {orig} in ({", ".join(runs)}); deleted {DUP}/{kernel}: {out.strip()[-200:]} '
                        f'| status now {K.status(toks[DUP], DUP, kernel)}')
            log(kernel, what)
            del todo[kernel]
        if todo:
            time.sleep(300)
    left = [x for x in K.kg(toks[DUP], 'kernels', 'list', '-m', '--page-size', '100', check=False).splitlines() if 'sbrest' in x]
    log('FINISHED; sbrest kernels still on', DUP, ':', left or 'none')
