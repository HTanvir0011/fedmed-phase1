"""Phase 1 summary: every finished experiment in results/phase1/ in one executed notebook, with tables and figures.

    python phase1_summary.py                      # -> results/phase1/summary/summary.ipynb, tables/, figures/

Sections: inputs; A reproduction of the base model (E0-E4 and references, mean ± SD over seeds, paired tests against
E3); B prompt robustness (E5); C federated baselines on S1 by site; D automatic reference (TotalSegmentator, on the 65
test scans its authors held out and the 116 classes both label sets share); E efficiency. Paired comparisons use the
Wilcoxon signed-rank test over patients (patient-mean Dice, averaged over seeds) with Holm correction within a table.
Figures are 7.0 in wide (3.5 in for single-column panels), 300 dpi PNG + PDF.
"""
import argparse
import json
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

CELLS = [
    ('md', """# FedMed-LoRA · Phase 1 · Summary of all experiments

Every finished experiment in `results/phase1/` (copied there from the Kaggle sessions), compared on the same 109
held-out test scans of TotalSegmentator v3.0.0. Seeds 0, 1 and 2 are summarised as mean ± SD; paired tests use
per-patient Dice averaged over seeds. Experiments that are not finished yet are listed but left out of the tables.

**Sections.** 1 Inputs · 2 Reproduction of the base model · 3 Prompt robustness · 4 Federated baselines (S1) ·
5 Automatic reference (TotalSegmentator) · 6 Efficiency · 7 Saved files"""),
    ('md', """## 1. Inputs
One row per experiment: status from the scheduler's sessions, training length and the best validation Dice."""),
    ('code', r"""import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

RESULTS = Path(__RESULTS__)
OUT = Path(__OUT__)
for sub in ('tables', 'figures'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 9, 'axes.titlesize': 9.5,
                     'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.constrained_layout.use': True})
FIG_W = 7.0  # inches: double-column journal width (single column is 3.5 in)
MODES = ['oracle', 'shift10', 'shift20', 'shift40', 'box3d']


def save_fig(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / 'figures' / f'{name}.{ext}')
    plt.show()


def load(e):
    d = RESULTS / e
    st = json.loads((d / 'status.json').read_text()) if (d / 'status.json').exists() else {}
    ev = json.loads((d / 'eval' / 'summary.json').read_text())['modes'] if (d / 'eval' / 'summary.json').exists() else None
    tr = json.loads((d / 'run' / 'summary.json').read_text()) if (d / 'run' / 'summary.json').exists() else {}
    pp = None
    if ev:
        mv = pd.read_csv(d / 'eval' / 'metrics_volume.csv', keep_default_na=False, na_values=['', 'nan'])  # csv writes NaN as 'nan'
        mv = mv[mv.gt_voxels > 0].assign(site=lambda x: x.site.fillna('unknown').astype(str))
        pp = mv
    return dict(status=st, eval=ev, train=tr, volumes=pp)


R = {d.name: load(d.name) for d in sorted(RESULTS.iterdir()) if d.is_dir() and (d / 'status.json').exists()}
pd.DataFrame({e: {'done': r['status'].get('done'), 'sessions': len(r['status'].get('sessions', [])),
                  'steps': r['train'].get('steps', ''), 'train h': r['train'].get('hours', ''),
                  'stopped': r['train'].get('stopped', ''), 'best validation Dice': r['status'].get('best validation Dice'),
                  'evaluated': r['eval'] is not None} for e, r in R.items()}).T"""),
    ('code', r"""GROUPS = {  # model -> experiment name pattern (seeds collapse into one row)
    'E0 frozen SAM': r'E0_frozen$', 'MedSAM': r'MedSAM$', 'E1 attention-LoRA': r'E1_attn_s\d$',
    'E2 MLP-LoRA': r'E2_mlp_s\d$', 'E3 Dual-LoRA (r = 8)': r'E3_dual_s\d$', 'E4 Dual-LoRA r = 4': r'E4_dual_r4_s\d$',
    'E4 Dual-LoRA r = 16': r'E4_dual_r16_s\d$', 'SAM full fine-tuning': r'FT_full_s\d$',
    'FedAvg (S1)': r'S1_fedavg_s\d$', 'Local-only (S1)': r'S1_local_s\d$', 'TotalSegmentator': r'TotalSeg$'}
RUNS = {g: [e for e in R if re.fullmatch(p, e) and R[e]['eval']] for g, p in GROUPS.items()}
RUNS = {g: es for g, es in RUNS.items() if es}


def patient(es, mode, metric='dice', subjects=None, classes=None):
    # per-patient mean over structures, averaged over the runs `es`; optional subject / class subsets
    cols = []
    for e in es:
        v = R[e]['volumes']
        v = v[v['mode'] == mode]
        if classes is not None:
            v = v[v.structure.isin(classes)]
        s = v.groupby('subject')[metric].mean()
        cols.append(s if subjects is None else s[s.index.isin(subjects)])
    return pd.concat(cols, axis=1).mean(axis=1)


def per_run(es, mode, key):
    return [R[e]['eval'][mode][key] for e in es if mode in R[e]['eval']]


def fmt(v, nd=4):
    v = [x for x in v if x == x]
    if not v:
        return ''
    return f'{np.mean(v):.{nd}f} ± {np.std(v, ddof=1):.{nd}f}' if len(v) > 1 else f'{v[0]:.{nd}f}'


def holm(p):
    p = np.asarray(p, float)
    adj, ok = np.full_like(p, np.nan), np.flatnonzero(~np.isnan(p))
    run = 0.0
    for k, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, (len(ok) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired(a, b):
    j = a.index.intersection(b.index)
    if len(j) < 6:
        return len(j), np.nan, np.nan
    return len(j), float((a[j] - b[j]).mean()), float(stats.wilcoxon(a[j], b[j]).pvalue)


print({g: es for g, es in RUNS.items()})"""),
    ('md', """## 2. Reproduction of the base model (E0 to E4) and references
**Table A.** Oracle boxes (the paper's setting). Dice and NSD (3 mm) on 3D volumes as the macro mean over structures,
Dice per patient, the paper's slice-pair Dice, and HD95; mean ± SD over seeds. Δ and p compare each model's per-patient
Dice (averaged over its seeds) with E3 on the same patients; p is Holm-corrected within the table."""),
    ('code', r"""ref = RUNS.get('E3 Dual-LoRA (r = 8)')
rows = []
for g, es in RUNS.items():
    if g in ('FedAvg (S1)', 'Local-only (S1)', 'TotalSegmentator'):
        continue
    n, diff, p = paired(patient(es, 'oracle'), patient(ref, 'oracle')) if ref and g != 'E3 Dual-LoRA (r = 8)' else (len(patient(es, 'oracle')), np.nan, np.nan)
    rows.append({'model': g, 'seeds': len(es), 'trainable params': R[es[0]]['train'].get('trainable_params', 0),
                 'steps': fmt([R[e]['train'].get('steps', np.nan) for e in es], 0),
                 'Dice macro': fmt(per_run(es, 'oracle', 'dice_volume_macro')),
                 'NSD macro': fmt(per_run(es, 'oracle', 'nsd_volume_macro')),
                 'Dice per patient': fmt(per_run(es, 'oracle', 'dice_subject_mean')),
                 'Dice slice pairs': fmt(per_run(es, 'oracle', 'dice_pairs')),
                 'HD95 mm': fmt(per_run(es, 'oracle', 'hd95_volume_macro_mm'), 2),
                 'Δ Dice vs E3': round(diff, 4), 'p (Wilcoxon)': p, 'patients': n})
tA = pd.DataFrame(rows)
if len(tA):
    tA['p (Holm)'] = holm(tA['p (Wilcoxon)'])
tA.to_csv(OUT / 'tables' / 'tableA_reproduction.csv', index=False)
tA"""),
    ('md', """## 3. Prompt robustness (E5)
**Table B.** Dice per patient (mean ± SD over seeds) for each box-prompt mode: `oracle` (tight box grown by up to
20 px), `shift10/20/40` (each box side moved by up to ±10/20/40 px), `box3d` (one 3D box per structure).
**Figure B** shows the same as lines."""),
    ('code', r"""tB = pd.DataFrame({g: {m: fmt(per_run(es, m, 'dice_subject_mean')) for m in MODES}
                   for g, es in RUNS.items() if g != 'TotalSegmentator'}).T
tB.to_csv(OUT / 'tables' / 'tableB_prompt_robustness.csv')
display(tB)
fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
for k, (g, es) in enumerate((g, es) for g, es in RUNS.items() if g != 'TotalSegmentator'):
    m = [np.mean(per_run(es, x, 'dice_subject_mean') or [np.nan]) for x in MODES]
    sd = [np.std(per_run(es, x, 'dice_subject_mean'), ddof=1) if len(es) > 1 else 0 for x in MODES]
    ax.errorbar(np.arange(len(MODES)) + (k - 4) * 0.03, m, yerr=sd, marker='o', ms=3, lw=1, capsize=2, label=g)
ax.set_xticks(np.arange(len(MODES)), MODES)
ax.set(xlabel='Box prompts', ylabel='Dice per patient', title='Figure B. Prompt robustness')
ax.grid(axis='y', alpha=0.3)
fig.legend(loc='outside right upper', fontsize=7)
save_fig(fig, 'figB_prompt_robustness')"""),
    ('md', """## 4. Federated baselines on S1 (three institute sites)
**Table C.** Dice per patient with oracle boxes, overall and per site, mean ± SD over seeds, for centralised training
on pooled data (E3), FedAvg and local-only Dual-LoRA. The tests compare per-patient Dice (averaged over seeds) between
arms, Holm-corrected. **Figure C** shows the sites; **Figure D** each test patient (FedAvg against local-only)."""),
    ('code', r"""ARMS = {k: RUNS[k] for k in ('E3 Dual-LoRA (r = 8)', 'FedAvg (S1)', 'Local-only (S1)') if k in RUNS}
site_of = {}
for es in ARMS.values():
    for e in es:
        site_of.update(R[e]['volumes'].drop_duplicates('subject').set_index('subject').site.to_dict())
sites = sorted(set(site_of.values()))
rows, site_vals = [], {}
for a, es in ARMS.items():
    site_vals[a] = {s: [patient([e], 'oracle')[lambda x: x.index.map(site_of) == s].mean() for e in es] for s in sites}
    rows.append({'arm': a, 'seeds': len(es), 'all sites': fmt(per_run(es, 'oracle', 'dice_subject_mean')),
                 **{s: fmt(v) for s, v in site_vals[a].items()}, 'NSD macro': fmt(per_run(es, 'oracle', 'nsd_volume_macro')),
                 'HD95 mm': fmt(per_run(es, 'oracle', 'hd95_volume_macro_mm'), 2)})
tC = pd.DataFrame(rows)
tests = []
for a, b in [('FedAvg (S1)', 'Local-only (S1)'), ('E3 Dual-LoRA (r = 8)', 'FedAvg (S1)'), ('E3 Dual-LoRA (r = 8)', 'Local-only (S1)')]:
    if a in ARMS and b in ARMS:
        n, diff, p = paired(patient(ARMS[a], 'oracle'), patient(ARMS[b], 'oracle'))
        tests.append({'comparison': f'{a} − {b}', 'patients': n, 'mean Δ Dice': round(diff, 4), 'p (Wilcoxon)': p})
tCt = pd.DataFrame(tests)
if len(tCt):
    tCt['p (Holm)'] = holm(tCt['p (Wilcoxon)'])
tC.to_csv(OUT / 'tables' / 'tableC_federated_S1.csv', index=False)
tCt.to_csv(OUT / 'tables' / 'tableC_tests.csv', index=False)
display(tC)
display(tCt)
if ARMS:
    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    w = 0.8 / len(ARMS)
    for k, (a, sv) in enumerate(site_vals.items()):
        ax.errorbar(np.arange(len(sites)) + (k - (len(ARMS) - 1) / 2) * w, [np.mean(sv[s]) for s in sites],
                    yerr=[np.std(sv[s], ddof=1) if len(sv[s]) > 1 else 0 for s in sites], fmt='o', ms=5, capsize=3, label=a)
    ax.set_xticks(np.arange(len(sites)), sites)
    ax.set(xlabel='Site (meta.csv institute)', ylabel='Dice per patient', title='Figure C. S1 arms by site (oracle boxes)')
    ax.grid(axis='y', alpha=0.3)
    fig.legend(ncol=len(ARMS), loc='outside lower center')
    save_fig(fig, 'figC_federated_by_site')
if 'FedAvg (S1)' in ARMS and 'Local-only (S1)' in ARMS:
    f, l = patient(ARMS['FedAvg (S1)'], 'oracle'), patient(ARMS['Local-only (S1)'], 'oracle')
    j = f.index.intersection(l.index)
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    for k, s in enumerate(sites):
        jj = [i for i in j if site_of.get(i) == s]
        ax.scatter(l[jj], f[jj], s=12, alpha=0.8, label=s, color=f'C{k}')
    lim = [min(f[j].min(), l[j].min()) - 0.02, max(f[j].max(), l[j].max()) + 0.02]
    ax.plot(lim, lim, 'k--', lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel='Local-only Dice', ylabel='FedAvg Dice', title='Figure D. Per patient')
    ax.set_aspect('equal')
    ax.legend(title='site')
    save_fig(fig, 'figD_fedavg_vs_local')"""),
    ('md', """## 5. Automatic reference (TotalSegmentator)
TotalSegmentator's released 'total' model needs no prompts. **Table D** compares it with the prompted models on the 65
test scans that its authors held out (the test split of dataset v2.0.1; its weights were trained on that version's
training split) and on the 116 structures both label sets share (dataset v3 has `vertebrae_L6`, TotalSegmentator
`vertebrae_S1`); the last column repeats Dice on all 109 test scans for completeness. **Figure E** compares E3 (oracle
boxes) with TotalSegmentator per structure."""),
    ('code', r"""CLEAN = __CLEAN__  # the 65 test scans in dataset v2.0.1's test split
if 'TotalSegmentator' in RUNS:
    ts = RUNS['TotalSegmentator'][0]
    shared = sorted(set(R[ts]['volumes'].structure) - {'vertebrae_L6'})
    rows = []
    for g, es in RUNS.items():
        if g in ('FedAvg (S1)', 'Local-only (S1)'):
            continue
        for m in (['totalseg'] if g == 'TotalSegmentator' else ['oracle', 'box3d']):
            d = patient(es, m, 'dice', CLEAN, shared)
            n = patient(es, m, 'nsd', CLEAN, shared)
            rows.append({'model': g, 'prompts': 'none (automatic)' if m == 'totalseg' else m, 'scans': len(d),
                         'Dice per patient': f'{d.mean():.4f} ± {d.std():.4f}', 'NSD per patient': f'{n.mean():.4f} ± {n.std():.4f}',
                         'Dice, all 109 scans': f"{patient(es, m, 'dice', None, shared).mean():.4f}"})
    tD = pd.DataFrame(rows)
    tD.to_csv(OUT / 'tables' / 'tableD_totalsegmentator.csv', index=False)
    display(tD)
    if 'E3 Dual-LoRA (r = 8)' in RUNS:
        def per_structure(es, m):
            v = pd.concat([R[e]['volumes'][lambda x: (x['mode'] == m) & x.subject.isin(CLEAN)] for e in es])
            return v.groupby('structure').dice.mean()
        a, b = per_structure(RUNS['E3 Dual-LoRA (r = 8)'], 'oracle'), per_structure([ts], 'totalseg')
        j = a.index.intersection(b.index).intersection(shared)
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        ax.scatter(b[j], a[j], s=8, alpha=0.8)
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
        for name in (a[j] - b[j]).abs().sort_values().index[-5:]:
            ax.annotate(name.replace('_', ' '), (b[name], a[name]), fontsize=5)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='TotalSegmentator Dice', ylabel='E3 Dice (oracle boxes)',
               title='Figure E. Per structure (65 scans)')
        ax.set_aspect('equal')
        save_fig(fig, 'figE_e3_vs_totalsegmentator')
else:
    print('TotalSegmentator has not finished yet')"""),
    ('md', """## 6. Efficiency
**Figure F.** Dice per patient (oracle boxes, mean over seeds) against trainable parameters (log scale) and against
training GPU-hours, for every trained model."""),
    ('code', r"""trained = {g: es for g, es in RUNS.items() if R[es[0]]['train'].get('trainable_params')}
if trained:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 2.9))
    for k, (g, es) in enumerate(trained.items()):
        y = np.mean(per_run(es, 'oracle', 'dice_subject_mean'))
        a1.scatter(R[es[0]]['train']['trainable_params'], y, color=f'C{k}', label=g)
        a2.scatter(np.mean([R[e]['train'].get('hours', np.nan) for e in es]), y, color=f'C{k}')
    a1.set(xscale='log', xlabel='Trainable parameters', ylabel='Dice per patient', title='(a) Parameters')
    a2.set(xlabel='Training GPU-hours (mean over seeds)', title='(b) Training time')
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.legend(loc='outside lower center', ncol=4, fontsize=7)
    fig.suptitle('Figure F. Efficiency')
    save_fig(fig, 'figF_efficiency')"""),
    ('md', """## 7. Saved files"""),
    ('code', r"""pd.DataFrame({'file': [p.relative_to(OUT).as_posix() for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.ipynb']})"""),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='results/phase1')
    ap.add_argument('--out', default=None, help='default <results>/summary')
    ap.add_argument('--prepared', default='data/prepared')
    ap.add_argument('--v2-meta', default='data/totalseg_v201_meta.csv',
                    help="dataset v2.0.1's meta.csv (image_id;split), for the 65 scans TotalSegmentator never trained on")
    a = ap.parse_args()
    out = Path(a.out or Path(a.results) / 'summary').resolve()
    out.mkdir(parents=True, exist_ok=True)
    test = json.loads((Path(a.prepared) / 'splits.json').read_text(encoding='utf-8'))['splits']['test']
    v2 = {}
    for line in Path(a.v2_meta).read_text(encoding='utf-8-sig').splitlines()[1:]:
        parts = line.split(';') if ';' in line else line.split(',')
        v2[parts[0]] = parts[1]
    clean = sorted(s for s in test if v2.get(s) == 'test')
    fill = lambda t: (t.replace('__RESULTS__', repr(str(Path(a.results).resolve()))).replace('__OUT__', repr(str(out)))
                      .replace('__CLEAN__', repr(clean)))
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(t) if kind == 'md' else nbformat.v4.new_code_cell(fill(t)) for kind, t in CELLS]
    NotebookClient(nb, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(out)}}).execute()
    nbformat.write(nb, out / 'summary.ipynb')
    print(f'{out / "summary.ipynb"} ({len(clean)} TotalSegmentator-clean test scans)')


if __name__ == '__main__':
    main()
