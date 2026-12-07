"""Anonymised copy of the code, site assignment, label mappings, splits and per-patient results for the reviewers
(referee comment M8), in paper_springer/revision/release/: the folder FedCLASP-review/ and FedCLASP-review.zip.

It copies an allow-list of the repository's files, removes the Kaggle account names and the dataset mirror URL from the
copies only (the scheduler reads the originals), adds the site assignment, the S-B split and every run's metrics in
compact form, and zips the folder. Before zipping it scans everything for identifying strings (account names, the git
user, local paths, e-mail addresses) and stops if one is left.
    PYTHONUTF8=1 python paper_springer/revision/build_release.py
Rerun it after new results are fetched: the copy is rebuilt from scratch."""
import json
import re
import shutil
import subprocess
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'results'
OUT = ROOT / 'paper_springer' / 'revision' / 'release'
PKG = OUT / 'FedCLASP-review'
CODE = ['benchmark.py', 'evaluate.py', 'fetch_ct.py', 'fetch_sb.py', 'kaggle_notebook.py', 'kaggle_run.py',
        'nnunet_prepare.py', 'phase1_summary.py', 'phase2_confusion.py', 'phase2_dx_stats.py', 'phase2_grad.py',
        'phase2_sb_stats.py', 'phase2_summary.py', 'predict.py', 'prepare_data.py', 'totalseg_predict.py', 'train.py',
        'requirements.txt', 'run_scheduler.ps1', 'fedmed_lora/*.py', 'configs/*.yaml', 'configs/label_sets/*',
        'tests/*.py', 'paper_springer/analysis_scripts/*.py', 'data/totalseg_v201_meta.csv',
        *[f'data/prepared/{f}' for f in ('classes.json', 'splits.json', 'subjects.csv', 'class_stats.csv', 'audit.json',
                                         'audit.md')],
        *[f'paper_springer/figures_src/{f}' for f in ('figstyle.py', 'make_data_figs.py', 'make_tables.py',
                                                      'make_supp_tables.py')]]
SKIP = {'paper_springer/analysis_scripts/rv_supp_tex.py'}  # writes into the manuscript's supplement
KEEP = ['mode', 'subject', 'site', 'class_id', 'gt_voxels', 'pred_voxels', 'dice', 'nsd']  # HD95: not in the paper
GZ = {'method': 'gzip', 'compresslevel': 9, 'mtime': 0}
TEXT = {'.py', '.md', '.yaml', '.yml', '.json', '.csv', '.txt', '.ps1'}


def hosts(text):
    """The S-B accounts in phase2_sb_runs.yaml become account1..account9 (the scheduler tests need a list)."""
    n = len(yaml.safe_load(text)['hosts'])
    assert n == 9, f'{n} hosts: update release_README.md'
    new = f"hosts: [{', '.join(f'account{k + 1}' for k in range(n))}]  # Kaggle accounts holding the S-B data (names removed)"
    return re.subn(r'hosts: \[[^\]]*\][^\n]*', lambda m: new, text)


REDACT = {  # applied to the copies; each pattern must match exactly once
    'configs/phase2_sb_runs.yaml': [hosts],
    'kaggle_run.py': [lambda t: re.subn(r"os\.environ\.get\('KAGGLE_USER', '[^']*'\)", "os.environ.get('KAGGLE_USER', '')", t)],
    'fetch_ct.py': [lambda t: re.subn(r'^import argparse\n', 'import argparse\nimport os\n', t, flags=re.M),
                    lambda t: re.subn(r"^URL = \('https://www\.dropbox\.com/[^)]*\)\n",
                                      "URL = os.environ.get('TOTALSEG_ZIP_URL', '')  # download URL of "
                                      "Totalsegmentator_dataset_v300.zip (the mirror used is removed)\n", t, flags=re.M)],
}


def identifying():
    names = json.loads((RES / 'phase1' / 'scheduler.json').read_text(encoding='utf-8'))['accounts']
    user = subprocess.run(['git', 'config', 'user.name'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    words = [rf'\b{re.escape(w)}\b' for w in [*names, user, 'swintrust', 'Thesis', 'RR AA'] if w]  # not 'hypothesis'
    return re.compile('|'.join([*words, r'Users[/\\]+\w+', r'[\w.+-]+@[A-Za-z][\w-]*\.[A-Za-z]{2,}\b']), re.I)


def copy(rel):
    dst = PKG / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if rel not in REDACT:
        return shutil.copy2(ROOT / rel, dst)
    t = (ROOT / rel).read_text(encoding='utf-8')
    for f in REDACT[rel]:
        t, n = f(t)
        assert n == 1, f'{rel}: a redaction matched {n} times'
    dst.write_text(t, encoding='utf-8', newline='\r\n' if b'\r\n' in (ROOT / rel).read_bytes() else '\n')


def package_split(ids, ds, seed=0, frac=(0.7, 0.1)):
    """fetch_sb.write_index: a seeded 70/10/20 permutation of one package's scans of one dataset."""
    ids = sorted(ids)
    order = [ids[k] for k in np.random.default_rng([seed, zlib.crc32(ds.encode())]).permutation(len(ids))]
    a, b = round(frac[0] * len(ids)), round(sum(frac) * len(ids))
    return {'train': order[:a], 'val': order[a:b], 'test': order[b:]}


def sites_and_split():
    """Site assignment of both federations, and the S-B split rebuilt from fetch_sb.py's rule (its packages' index
    files live only on Kaggle), checked against the 339 test scans the S-B evaluations scored."""
    for s in ('SA', 'SB'):
        shutil.copy2(RES / 'phase1' / f'{s}_fedclasp_s0' / 'run' / 'sites.json', PKG / 'data' / f'sites_{s}.json')
    site_of = json.loads((RES / 'phase1' / 'SB_fedclasp_s0' / 'run' / 'sites.json').read_text(encoding='utf-8'))['site_of']
    ts = {s: k for k, v in json.loads((ROOT / 'data/prepared/splits.json').read_text(encoding='utf-8'))['splits'].items()
          for s in v}
    rows = []
    for ds in sorted(set(site_of.values())):
        ids = sorted(s for s, d in site_of.items() if d == ds)
        if ds == 'totalseg':
            rows += [(s, ds, ts[s]) for s in ids]
            continue
        for pkg in ([ids[k::2] for k in range(2)] if ds == 'pediatric' else [ids]):  # pediatric: --part k --parts 2
            rows += [(s, ds, k) for k, v in package_split(pkg, ds).items() for s in v]
    t = pd.DataFrame(rows, columns=['id', 'dataset', 'split']).sort_values('id')
    scored = set(pd.read_csv(RES / 'phase2_sbfull/SB_fedclasp_s0/eval/metrics_volume.csv', usecols=['subject']).subject)
    assert set(t.id[t.split == 'test']) == scored and len(scored) == 339, 'S-B split does not give the scored test scans'
    t.to_csv(PKG / 'data' / 'sb_split.csv', index=False)
    print('S-B split:', t.groupby(['dataset', 'split']).size().unstack().to_dict('index'))


def metrics(strings):
    """Every metrics_volume.csv under results/ (raw downloads left out) as one gzip CSV per results folder, plus the
    per-patient means of all of them (phase2_summary.patient: mean over the structures with gt_voxels > 0)."""
    pp = []
    for folder in sorted(p for p in RES.iterdir() if p.is_dir()):
        files = sorted(f for f in folder.rglob('metrics_volume.csv') if '_download' not in f.parts)
        if not files:
            continue
        frames = []
        for f in files:
            run = f.parent.parent if f.parent.name == 'eval' else f.parent
            v = pd.read_csv(f, keep_default_na=False, na_values=['', 'nan']).reindex(columns=KEEP)
            v.insert(0, 'run', run.relative_to(folder).as_posix())
            frames.append(v)
        v = pd.concat(frames, ignore_index=True)
        p = (v[v.gt_voxels > 0].groupby(['run', 'mode', 'subject'])
             .agg(site=('site', 'first'), n_structures=('class_id', 'size'), dice=('dice', 'mean'), nsd=('nsd', 'mean'))
             .reset_index())
        p.insert(0, 'folder', folder.name)
        pp.append(p)
        v = v.round({'dice': 4, 'nsd': 4})
        for c in ('run', 'mode', 'subject', 'site'):
            strings |= set(v[c].astype(str))
        dst = PKG / 'results' / folder.name / 'metrics_volume.csv.gz'
        dst.parent.mkdir(parents=True, exist_ok=True)
        v.to_csv(dst, index=False, compression=GZ)
        print(f'{folder.name}: {len(files)} files, {len(v):,} rows, {dst.stat().st_size / 1e6:.1f} MB')
    pd.concat(pp, ignore_index=True).round({'dice': 6, 'nsd': 6}).to_csv(PKG / 'results' / 'per_patient.csv.gz',
                                                                          index=False, compression=GZ)


def tables():
    """The tables the analysis scripts wrote (CSV, Markdown, text), and the duplicate-check summary."""
    for folder in [*sorted(RES.glob('phase2_*')), RES / 'revision']:
        for f in sorted(folder.rglob('*')):
            if f.is_file() and f.suffix in ('.csv', '.md', '.txt') and f.name != 'metrics_volume.csv':
                copy(f.relative_to(ROOT).as_posix())
    copy('results/revision/duplicates/summary.json')


def main():
    shutil.rmtree(PKG, ignore_errors=True)
    (OUT / f'{PKG.name}.zip').unlink(missing_ok=True)
    files = sorted({p.relative_to(ROOT).as_posix() for g in CODE for p in ROOT.glob(g) if p.is_file()} - SKIP)
    for rel in files:
        copy(rel)
    left = sorted(p.name for p in ROOT.glob('*.py') if p.name not in files)
    print('top-level scripts not copied:', left or 'none')
    shutil.copy2(Path(__file__).with_name('release_README.md'), PKG / 'README.md')
    sites_and_split()
    strings = set()
    metrics(strings)
    tables()

    rx, hits = identifying(), []
    for f in sorted(PKG.rglob('*')):
        rel = f.relative_to(PKG).as_posix()
        hits += [f'{rel}: path' for _ in rx.finditer(rel)]
        if f.is_file() and f.suffix in TEXT:
            for i, line in enumerate(f.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                hits += [f'{rel}:{i}: {m.group(0)}' for m in rx.finditer(line)]
        elif f.is_file() and not f.name.endswith('.csv.gz'):
            hits.append(f'{rel}: unexpected file type')
    hits += [f'metrics value: {s}' for s in sorted(strings) if rx.search(s)]
    if hits:
        print('\n'.join(hits[:50]))
        raise SystemExit(f'{len(hits)} identifying strings left: no zip written')

    z = OUT / f'{PKG.name}.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f in sorted(PKG.rglob('*')):
            if f.is_file():
                zf.write(f, f.relative_to(OUT).as_posix())
    n = sum(1 for f in PKG.rglob('*') if f.is_file())
    print(f'scan clean; {n} files, {sum(f.stat().st_size for f in PKG.rglob("*") if f.is_file()) / 1e6:.0f} MB -> '
          f'{z.relative_to(ROOT).as_posix()} ({z.stat().st_size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
