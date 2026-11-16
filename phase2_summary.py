"""Phase 2 summary (FedCLASP, scenario S-A): every experiment of the S-A run matrix in one executed notebook, with tables
and figures.

    python phase2_summary.py                      # -> results/phase2_summary/summary.ipynb, tables/, figures/

Sections: inputs; main table (test scans, main runs: Dice and NSD per prompt mode, false-positive and missed structures in
auto mode); primary endpoint (FedCLASP against FedAvg and every other arm, auto mode); partial labels (structures annotated
at the scan's own site against those annotated only elsewhere); the same structure by structure (annotation gap per
structure, arms tested per patient on the structures its site does not annotate, auto-mode misses per group), for main
runs and pilots; anatomical
groups and sites; pilots (the breakdowns of sections 2, 4 and 6 on validation scans). Dice per patient is the macro mean over the patient's structures with gt_voxels > 0, then the mean
over patients; seeds are summarised as mean ± SD. Paired comparisons use the Wilcoxon signed-rank test over patients
(patient Dice averaged over seeds) with a bootstrap 95% CI of the mean difference and Holm correction within a table.
Tables are saved as CSV + markdown; figures are 7.0 in wide (3.5 in for single-column panels), 300 dpi PNG + PDF. The
functions after CELLS are copied into the notebook; tests/test_phase2_summary.py tests them.
"""
import argparse
import inspect
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient
from scipy import stats

from fedmed_lora.metrics import bootstrap_ci

ROOT = Path(__file__).resolve().parent

CELLS = [
    ('md', """# FedCLASP · Phase 2 · Scenario S-A · Summary

Every experiment of the S-A run matrix (`configs/phase2_sa_runs.yaml`) found in `results/phase1/` (copied there from the
Kaggle sessions). The sites J, other and unknown (the paediatric group) each annotate only part of the 117 structures
(protocol P1; P2 for the two P2 pilots). The main runs (11 arms × seeds 0, 1, 2) are scored on the 109 held-out test
scans, the pilots on validation scans only. Prompt modes: `auto` (automatic self-prompting with the class tokens, no
reference used: the primary endpoint), `oracle` (tight box from the reference, grown by up to 20 px) and `box3d` (one 3D
box per structure). Dice per patient is the mean over the structures present in the patient's scan (gt_voxels > 0), then
over patients; seeds are summarised as mean ± SD, and paired tests use per-patient Dice averaged over seeds. Experiments
that are not finished yet are listed but left out of the tables.

**Sections.** 1 Inputs · 2 Main table · 3 Primary endpoint · 4 Partial labels · 5 Partial labels, structure by
structure · 6 Anatomical groups and sites · 7 Pilots · 8 Saved files"""),
    ('md', """## 1. Inputs
One row per experiment of the run matrix: status from the scheduler's sessions, training steps, the best validation Dice,
the label sets it was trained with and what it was evaluated on. Only evaluated experiments enter the tables."""),
    ('code', r"""import fnmatch, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from scipy import stats

ROOT, RESULTS, OUT = Path(__ROOT__), Path(__RESULTS__), Path(__OUT__)
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore', 'IProgress not found')  # tqdm, via train.py's imports
from fedmed_lora.metrics import bootstrap_ci
from train import resolve_label_sets  # the label sets exactly as training resolved them

for sub in ('tables', 'figures'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 9, 'axes.titlesize': 9.5,
                     'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.constrained_layout.use': True})
FIG_W = 7.0  # inches: double-column journal width (single column is 3.5 in)
MODES = ['auto', 'oracle', 'box3d']  # auto: automatic self-prompting, the primary endpoint
LABELLED = ['annotated', 'not annotated']
mu = lambda s: np.mean(s) if len(s) else np.nan  # mean and SD over seeds of a table cell
sd = lambda s: np.std(s, ddof=1) if len(s) > 1 else 0.0
r4 = lambda t: t.round({c: 4 for c in t.columns if not c.startswith('p (')})  # p-values unrounded


def save_fig(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / 'figures' / f'{name}.{ext}')
    plt.show()


def save_table(t, name):
    t = t.reset_index()
    t.to_csv(OUT / 'tables' / f'{name}.csv', index=False)
    (OUT / 'tables' / f'{name}.md').write_text(t.to_markdown(index=False, disable_numparse=True) + '\n', encoding='utf-8')
    return t


__HELPERS__


PLAN = yaml.safe_load(Path(__RUNS__).read_text(encoding='utf-8'))
ARMS = {a: [f'{a}_s{s}' for s in PLAN['seeds']] for a in PLAN['arms']}
KIND = {**{p: 'pilot' for p in PLAN.get('pilots', {})}, **{p: 'pilot (negatives)' for p in PLAN.get('pilots2', {})},
        **{p: 'pilot (IoU presence)' for p in PLAN.get('pilots3', {})},
        **{p: 'pilot (dense presence)' for p in PLAN.get('pilots4', {})},
        **{p: 'pilot (coarse masks)' for p in PLAN.get('pilots5', {})},
        **{p: 'pilot (class queries)' for p in PLAN.get('pilots6', {})}, **{e: 'main' for es in ARMS.values() for e in es}}
classes = json.loads((Path(__PREPARED__) / 'classes.json').read_text(encoding='utf-8'))
NAMES = [n for n, _ in sorted(classes.items(), key=lambda kv: kv[1])]  # NAMES[class id], as in train.py
GROUPS = yaml.safe_load((ROOT / 'configs' / 'label_sets' / 'groups.yaml').read_text(encoding='utf-8'))
GROUP_OF = {c: g for g, ids in resolve_label_sets(GROUPS, list(GROUPS), NAMES).items() for c in ids}
R = {e: load(RESULTS, e) for e in KIND}
for r in R.values():
    if r['volumes'] is not None:  # every run under its own label sets (P1, or P2 for the P2 pilots)
        L = resolve_label_sets(str(ROOT / r['config']['federated']['label_sets']), sorted(set(r['volumes'].site)), NAMES)
        r['volumes'] = annotate(r['volumes'], L, GROUP_OF)
SITES = sorted({s for r in R.values() if r['volumes'] is not None for s in r['volumes'].site})
save_table(inputs(R, KIND), 'table1_inputs')"""),
    ('md', """## 2. Main table (test scans)
**Table 2.** One row per arm: Dice and NSD (3 mm) per patient for each prompt mode, mean ± SD over seeds; for `auto` also
the false-positive structures per scan (predicted, but absent from the scan) and the missed structures per scan (present,
nothing predicted). **Figure 2** shows Dice per patient by arm and prompt mode."""),
    ('code', r"""MAIN = finished(R, ARMS)
VM = {a: [R[e]['volumes'] for e in es] for a, es in MAIN.items()}
VP = {p: [R[p]['volumes']] for p in finished(R, {p: [p] for p, k in KIND.items() if k != 'main'})}


def overview(V, unit):
    # cells: per-seed values (t) and mean ± SD (shown)
    t = table(V, {f'{m} {n}': (m, k, {}) for m in MODES for k, n in (('dice', 'Dice'), ('nsd', 'NSD'))})
    t.insert(2, 'auto false-positive structures / scan', [[errors(v)[0].mean() for v in vs] for vs in V.values()])
    t.insert(3, 'auto missed structures / scan', [[errors(v)[1].mean() for v in vs] for vs in V.values()])
    shown = t.map(fmt)
    for c in t.columns[2:4]:
        shown[c] = t[c].map(lambda x: fmt(x, 2))
    shown.insert(0, 'seeds', [len(vs) for vs in V.values()])
    shown.insert(1, f'{unit} scans', [vs[0].subject.nunique() for vs in V.values()])
    return t, shown


def plot_overview(t, title, name):
    fig, ax = plt.subplots(figsize=(FIG_W, 1.0 + 0.2 * len(t)))
    y = np.arange(len(t))[::-1]
    for k, m in enumerate(MODES):
        c = t[f'{m} Dice']
        ax.errorbar(c.map(mu), y + (1 - k) * 0.22, xerr=c.map(sd), fmt='o', ms=3.5, capsize=2, label=m)
    ax.set_yticks(y, [e.removeprefix('SA_') for e in t.index])
    ax.set(xlim=(0, 1), xlabel='Dice per patient', title=title)
    ax.grid(axis='x', alpha=0.3)
    fig.legend(loc='outside right upper', title='prompts')
    save_fig(fig, name)


if VM:
    t2, shown = overview(VM, 'test')
    display(save_table(shown.rename_axis('arm'), 'table2_main'))
    plot_overview(t2, 'Figure 2. Main runs by prompt mode (test scans)', 'fig2_main')
else:
    print('No main run has been evaluated yet')"""),
    ('md', """## 3. Primary endpoint
**Table 3.** FedCLASP against FedAvg (the primary comparison, first row) and against every other arm in `auto` mode: the
mean difference in Dice per patient (averaged over seeds) on the same test patients, its bootstrap 95% CI (patients
resampled 1,000 times, seed 0), the Wilcoxon signed-rank p and p Holm-corrected within the table. **Figure 3** shows
(a) the differences and (b) every test patient, FedCLASP against FedAvg."""),
    ('code', r"""OTHERS = [a for a in sorted(VM, key=lambda a: a != 'SA_fedavg') if a != 'SA_fedclasp']  # the primary comparison first
ci_err = lambda t, d: [(d - t['95% CI low']).clip(lower=0), (t['95% CI high'] - d).clip(lower=0)]
if 'SA_fedclasp' in VM:
    ref = patient(VM['SA_fedclasp'], 'auto')
    t3 = versus(ref, {a: patient(VM[a], 'auto') for a in OTHERS}).rename_axis('comparison')
    if len(t3):
        display(save_table(r4(t3), 'table3_primary_endpoint'))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 3.2))
        y = np.arange(len(t3))[::-1]
        d = t3['mean Δ Dice']
        a1.errorbar(d, y, xerr=ci_err(t3, d), fmt='o', ms=4, capsize=2)
        a1.axvline(0, color='k', lw=0.8, ls='--')
        a1.xaxis.set_major_locator(plt.MaxNLocator(5))
        a1.set_yticks(y, [c.split(' − ')[1].removeprefix('SA_') for c in t3.index])
        a1.set(xlabel='Δ Dice per patient, FedCLASP − arm', title='(a) Against every arm (auto)')
        if 'SA_fedavg' in VM:
            f = patient(VM['SA_fedavg'], 'auto')
            j = ref.index.intersection(f.index)
            site_of = VM['SA_fedclasp'][0].drop_duplicates('subject').set_index('subject').site
            for k, s in enumerate(SITES):
                jj = [i for i in j if site_of.get(i) == s]
                a2.scatter(f[jj], ref[jj], s=10, alpha=0.8, label=s, color=f'C{k}')
            a2.plot([0, 1], [0, 1], 'k--', lw=0.8)
            a2.set(xlim=(0, 1), ylim=(0, 1), xlabel='FedAvg Dice (auto)', ylabel='FedCLASP Dice (auto)',
                   title='(b) Per test patient')
            a2.set_aspect('equal')
            a2.legend(title='site')
        else:
            a2.axis('off')
        fig.suptitle('Figure 3. Primary endpoint')
        save_fig(fig, 'fig3_primary_endpoint')
else:
    print('SA_fedclasp has not been evaluated yet')"""),
    ('md', """## 4. Partial labels
**Table 4** splits the structures of every test scan by whether its own site annotates them (`annotated`) or only other
sites do (`not annotated`), under the run's own label sets, and gives Dice per patient over each part (mean ± SD over
seeds) for every prompt mode; **Table 4b** repeats it per site. The two parts hold different structures (at J, for
instance, the abdomen is the unannotated part), so compare arms within a column rather than the two columns of one arm.
**Figure 4** shows Table 4."""),
    ('code', r"""PARTIAL = {f'{m}: {x}': (m, 'dice', {'labelled': x}) for m in MODES for x in LABELLED}
by_site = lambda V: {(g, s): [v[v.site == s] for v in vs] for g, vs in V.items() for s in SITES}


def plot_labelled(t, title, name):
    fig, axes = plt.subplots(1, len(MODES), figsize=(FIG_W, 1.2 + 0.2 * len(t)), sharey=True)
    y = np.arange(len(t))[::-1]
    for ax, m in zip(axes, MODES):
        for k, x in enumerate(LABELLED):
            c = t[f'{m}: {x}']
            ax.errorbar(c.map(mu), y + (0.5 - k) * 0.3, xerr=c.map(sd), fmt=('o', 's')[k], ms=3.5, capsize=2,
                        color=f'C{k}', label=x)
        ax.set(xlim=(0, 1), xlabel='Dice per patient', title=m)
        ax.grid(axis='x', alpha=0.3)
    axes[0].set_yticks(y, [e.removeprefix('SA_') for e in t.index])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2)
    fig.suptitle(title)
    save_fig(fig, name)


if VM:
    t4 = table(VM, PARTIAL)
    display(save_table(t4.map(fmt).rename_axis('arm'), 'table4_partial_labels'))
    display(save_table(table(by_site(VM), PARTIAL).map(fmt).rename_axis(['arm', 'site']), 'table4b_partial_labels_by_site'))
    plot_labelled(t4, "Figure 4. Structures annotated at the scan's own site or only elsewhere (test scans)",
                  'fig4_partial_labels')"""),
    ('md', """## 5. Partial labels, structure by structure
Section 4 compares different structures; here every structure is compared with itself. **Table 5a** gives, per prompt
mode, the annotation gap of each structure that some sites annotate and others do not (under the run's own label sets):
its Dice averaged over the patients of the annotating sites minus that over the patients of the other sites, then the
mean over structures with a bootstrap 95% CI over structures (resampled 1,000 times, seed 0). That CI is descriptive,
not a test: the structures share their patients. A smaller gap means the labels travel better between sites; the gap
also holds the difference between the sites themselves (the paediatric site, for instance), which affects every arm
alike. **Table 5b** averages the gaps per anatomical group. **Table 5c** tests FedCLASP against every other arm on the
structures that each patient's own site does not annotate: per patient, the mean Dice over those structures (present
in the scan), averaged over seeds; the mean difference with a bootstrap 95% CI over patients (1,000 resamples, seed 0),
the Wilcoxon signed-rank p over patients and p Holm-corrected within each prompt mode. Patients without such a
structure drop out (n in the table). Patients are the unit because the (site, structure) cells of one site share their
patients; seeds are averaged per patient, so the seed-to-seed variation is reported separately, as the SD over seeds of
the arm-level mean (Table 4, `not annotated` columns). **Table 5d** is descriptive only, without a test: the same
comparison averaged per (site, structure) cell. **Table 5e** (`auto`): per anatomical group, and for the level-specific
series `vertebrae_*` and `rib_*` within the musculoskeletal group, the missed-volume rate (present structures with
nothing predicted, over all present structures), the missed volumes per scan and the false-positive volumes per scan,
mean ± SD over seeds. **Tables 5f–j** are the same for the pilots on validation scans; each stage of pilots (with the
same label sets) is compared with its own FedCLASP pilot. **Figures 5a** and **5b** show Tables 5a and 5f."""),
    ('code', r"""CATS = {**{g: {c for c, x in GROUP_OF.items() if x == g} for g in GROUPS},  # and the level-specific series:
        **{s: {i for i, n in enumerate(NAMES) if fnmatch.fnmatchcase(n, s)} for s in ('vertebrae_*', 'rib_*')}}
ERR = {'missed-volume rate': 3, 'missed volumes / scan': 2, 'false-positive volumes / scan': 2}  # column: decimals
NAMES5 = ['annotation_gap', 'annotation_gap_by_group', 'unannotated_patients', 'unannotated_cells_descriptive',
          'auto_errors_by_group']
unannotated = lambda vs, m, by='subject': patient(vs, m, by=by, labelled='not annotated')  # per patient, or per cell


def structure_matched(V, refs, who):
    # Tables a-e of this section for {run: [one metrics DataFrame per seed]}; refs: {reference run: [runs compared]}
    gaps = {(m, g): gap(vs, m) for m in MODES for g, vs in V.items()}
    ta = pd.DataFrame.from_dict({k: {'structures': len(x), 'mean gap': x.mean(),
                                     **dict(zip(('95% CI low', '95% CI high'), bootstrap_ci(x)))}
                                 for k, x in gaps.items()}, orient='index')
    tb = pd.DataFrame({k: x.groupby(x.index.map(GROUP_OF)).mean() for k, x in gaps.items()}).T.reindex(columns=list(GROUPS))
    def compare(by, unit):  # every reference against the runs of its stage, per prompt mode
        t = {m: pd.concat([versus(unannotated(V[r], m, by), {o: unannotated(V[o], m, by) for o in os}, unit, r)
                           for r, os in refs.items()]) for m in MODES}
        return r4(pd.concat(t)).rename_axis(['mode', 'comparison'])

    tc = compare('subject', 'patients') if refs else None
    td = compare(['site', 'class_id'], 'cells')[['cells', 'reference Dice', 'other Dice', 'mean Δ Dice']] if refs else None
    te = pd.DataFrame.from_dict({(g, k): {c: fmt(x, nd) for (c, nd), x in zip(ERR.items(), zip(*(group_errors(v, ids) for v in vs)))}
                                 for g, vs in V.items() for k, ids in CATS.items()}, orient='index')
    return r4(ta).rename_axis(['mode', who]), r4(tb).rename_axis(['mode', who]), tc, td, te.rename_axis([who, 'structures'])


def plot_gap(ta, title, name):
    runs = list(ta.loc[MODES[0]].index)
    fig, axes = plt.subplots(1, len(MODES), figsize=(FIG_W, 1.2 + 0.2 * len(runs)), sharey=True)
    y = np.arange(len(runs))[::-1]
    for ax, m in zip(axes, MODES):
        t = ta.loc[m].reindex(runs)
        ax.errorbar(t['mean gap'], y, xerr=ci_err(t, t['mean gap']), fmt='o', ms=3.5, capsize=2)
        ax.axvline(0, color='k', lw=0.8, ls='--')
        ax.set_title(m)
        ax.grid(axis='x', alpha=0.3)
    axes[0].set_yticks(y, [e.removeprefix('SA_') for e in runs])
    fig.supxlabel('Annotation gap: Dice at the annotating sites − at the other sites', fontsize=9)
    fig.suptitle(title)
    save_fig(fig, name)


if VM:
    t5 = structure_matched(VM, {'SA_fedclasp': OTHERS} if 'SA_fedclasp' in VM else {}, 'arm')
    for t, x, n in zip(t5, 'abcde', NAMES5):
        if t is not None:
            display(save_table(t, f'table5{x}_{n}'))
    plot_gap(t5[0], 'Figure 5a. Annotation gap per structure (test scans)', 'fig5a_annotation_gap')
if VP:
    stage, refs = {}, {}
    for p in VP:  # pilots are compared within their stage and label sets
        stage.setdefault((KIND[p], Path(R[p]['config']['federated']['label_sets']).stem), []).append(p)
    for ps in stage.values():
        # shortcut: a stage's own FedCLASP pilot is its shortest SA_fedclasp_* name (the kd* variants are longer); name it
        # explicitly if a stage ever breaks that
        fc = sorted((p for p in ps if p.startswith('SA_fedclasp_')), key=len)
        if fc and len(ps) > 1:
            refs[fc[0]] = [p for p in ps if p != fc[0]]
    t5p = structure_matched(VP, refs, 'pilot')
    for t, x, n in zip(t5p, 'fghij', NAMES5):
        if t is not None:
            display(save_table(t, f'table5{x}_pilots_{n}'))
    plot_gap(t5p[0], 'Figure 5b. Pilots: annotation gap per structure (validation scans)', 'fig5b_pilots_annotation_gap')"""),
    ('md', """## 6. Anatomical groups and sites
**Table 6.** `auto` mode: Dice per patient over the structures of each anatomical group (`configs/label_sets/groups.yaml`)
and over the scans of each site, mean ± SD over seeds. **Figure 6** shows the means."""),
    ('code', r"""ANATOMY = {**{g: ('auto', 'dice', {'group': g}) for g in GROUPS},
           **{f'site {s}': ('auto', 'dice', {'site': s}) for s in SITES}}


def plot_heatmap(t, title, name):
    m = t.map(mu).astype(float)
    fig, ax = plt.subplots(figsize=(FIG_W, 1.4 + 0.22 * len(m)))
    im = ax.imshow(m.to_numpy(), vmin=0, vmax=1, cmap='viridis', aspect='auto')
    for (i, j), x in np.ndenumerate(m.to_numpy()):
        if x == x:
            ax.text(j, i, f'{x:.2f}', ha='center', va='center', fontsize=6.5, color='w' if x < 0.6 else 'k')
    ax.set_xticks(range(m.shape[1]), [c.replace('_', ' ') for c in m.columns], rotation=30, ha='right')
    ax.set_yticks(range(len(m)), [e.removeprefix('SA_') for e in m.index])
    fig.colorbar(im, ax=ax, label='Dice per patient (auto)', shrink=0.8)
    ax.set_title(title)
    save_fig(fig, name)


if VM:
    t6 = table(VM, ANATOMY)
    display(save_table(t6.map(fmt).rename_axis('arm'), 'table6_groups_sites'))
    plot_heatmap(t6, 'Figure 6. Anatomical groups and sites, auto mode (test scans)', 'fig6_groups_sites')"""),
    ('md', """## 7. Pilots (validation scans)
The same breakdowns for the pilots, one row per pilot (seed 0; 60 validation scans, 30 for the later pilots `*_pilot2`
and `*_pilot3`, so compare those only within their stage). The decisions they inform: the distillation weight
(`SA_fedclasp_kd025_pilot` 0.25, `SA_fedclasp_pilot` 0.5, `SA_fedclasp_kd1_pilot` 1.0); protocol P2, where no structure
is annotated at two sites (`SA_fedclasp_p2_pilot` against `SA_fedavg_p2_pilot`); FedCLASP's parts one at a time
(`SA_menu_pilot` label-aware aggregation, `SA_condist_pilot` distillation); the naive baseline that trains unannotated
structures as absent (`SA_naive_pilot`) and the local bound (`SA_local_pilot`, 3 × 7,000 steps). The first pilots were
trained without negative token prompts, which left `auto` mode unusable (see the run matrix); their `oracle` and `box3d`
results stand; the `*_pilot2` stage (negative token prompts) predicted nothing at all in `auto`, and the `*_pilot3`
stage adds a presence head. The structure-matched breakdowns of the pilots are in Section 5. **Table 7a** is laid out as
Table 2, **7b** and **7c** as Tables 4 and 4b, **7d** as Table 6; **Figures 7a–c** as Figures 2, 4 and 6."""),
    ('code', r"""if VP:
    t7, shown = overview(VP, 'validation')
    shown = shown.drop(columns='seeds')
    shown.insert(0, 'label sets', [Path(R[p]['config']['federated']['label_sets']).stem for p in VP])
    shown.insert(1, 'steps', [R[p]['status'].get('steps', '') for p in VP])
    display(save_table(shown.rename_axis('pilot'), 'table7a_pilots'))
    t7b = table(VP, PARTIAL)
    display(save_table(t7b.map(fmt).rename_axis('pilot'), 'table7b_pilots_partial_labels'))
    display(save_table(table(by_site(VP), PARTIAL).map(fmt).rename_axis(['pilot', 'site']),
                       'table7c_pilots_partial_labels_by_site'))
    t7d = table(VP, ANATOMY)
    display(save_table(t7d.map(fmt).rename_axis('pilot'), 'table7d_pilots_groups_sites'))
    plot_overview(t7, 'Figure 7a. Pilots by prompt mode (validation scans)', 'fig7a_pilots')
    plot_labelled(t7b, "Figure 7b. Pilots: structures annotated at the scan's own site or only elsewhere",
                  'fig7b_pilots_partial_labels')
    plot_heatmap(t7d, 'Figure 7c. Pilots: anatomical groups and sites, auto mode', 'fig7c_pilots_groups_sites')
else:
    print('No pilot has been evaluated yet')"""),
    ('md', """## 8. Saved files"""),
    ('code', r"""pd.DataFrame({'file': [p.relative_to(OUT).as_posix() for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.ipynb']})"""),
]


def load(results, e):
    """One experiment's files: status, training summary, config, evaluation split and metrics_volume.csv (`volumes`, None
    until it has been evaluated). Missing files load as empty, so an experiment that has not started loads too."""
    d = Path(results) / e
    read = lambda p: json.loads((d / p).read_text(encoding='utf-8')) if (d / p).exists() else {}
    ev, vol = read('eval/summary.json'), None
    if ev and (d / 'eval' / 'metrics_volume.csv').exists():
        vol = pd.read_csv(d / 'eval' / 'metrics_volume.csv', keep_default_na=False, na_values=['', 'nan'])  # csv writes NaN as 'nan'
        vol['site'] = vol.site.fillna('unknown').astype(str)
    return dict(status=read('status.json'), train=read('run/summary.json'), config=read('run/config.json'),
                split=ev.get('split'), volumes=vol)


def annotate(vol, label_sets, group_of):
    """metrics_volume rows plus `labelled`: 'annotated' if the scan's own site annotates the structure, 'not annotated' if
    only other sites do ('' if no site does), and `group`, the structure's anatomical group ({class id: group})."""
    own = [c in label_sets.get(s, ()) for s, c in zip(vol.site, vol.class_id)]
    elsewhere = [any(c in ids for t, ids in label_sets.items() if t != s) for s, c in zip(vol.site, vol.class_id)]
    return vol.assign(labelled=np.select([own, elsewhere], ['annotated', 'not annotated'], ''),
                      group=vol.class_id.map(group_of))


def finished(R, groups):
    """{group: its evaluated experiments} for {group: experiment names}; experiments that are missing or not evaluated
    yet are left out, and so are groups without any."""
    done = {g: [e for e in es if e in R and R[e]['volumes'] is not None] for g, es in groups.items()}
    return {g: es for g, es in done.items() if es}


def inputs(R, kinds):
    """Section 1: one row per experiment of {name: load(...)}, finished or not; kinds: {name: main | pilot ...}."""
    rows = {}
    for e, r in R.items():
        st, v = r['status'], r['volumes']
        rows[e] = {'kind': kinds[e], 'status': 'done' if st.get('done') else 'not finished' if st else 'not started',
                   'sessions': len(st.get('sessions', [])), 'steps': st.get('steps', ''),
                   'best validation Dice': st.get('best validation Dice', ''),
                   'label sets': Path(r['config'].get('federated', {}).get('label_sets') or '').stem,
                   'evaluated': f"{r['split']}, {v.subject.nunique()} scans" if v is not None else '',
                   'error': st.get('error') or ''}
    return pd.DataFrame.from_dict(rows, orient='index').rename_axis('experiment')


def patient(vols, mode, metric='dice', by='subject', **where):
    """Per-patient macro mean of `metric` over the patient's structures with gt_voxels > 0 (or the mean per `by` group,
    e.g. by=['site', 'class_id']), averaged over runs (one metrics_volume DataFrame per seed); `where` keeps rows by
    column value, e.g. site='J' or labelled='annotated'."""
    cols = []
    for v in vols:
        keep = (v['mode'] == mode) & (v.gt_voxels > 0)
        for k, x in where.items():
            keep &= v[k] == x
        cols.append(v[keep].groupby(by)[metric].mean())
    return pd.concat(cols, axis=1).mean(axis=1) if cols else pd.Series(dtype=float)


def gap(vols, mode):
    """Annotation gap per structure (class_id) that some sites annotate and others do not: its Dice averaged over the
    patients of the annotating sites minus that over the patients of the other sites (each side averaged over seeds)."""
    side = patient(vols, mode, by=['class_id', 'labelled']).unstack().reindex(columns=['annotated', 'not annotated'])
    return (side['annotated'] - side['not annotated']).dropna()


def group_errors(vol, ids, mode='auto'):
    """One run, over the structures `ids`: the missed-volume rate (present, gt_voxels > 0, but nothing predicted, over
    all present volumes), missed volumes per scan and false-positive volumes (predicted, gt_voxels == 0) per scan."""
    v = vol[vol['mode'] == mode]
    scans, v = v.subject.nunique(), v[v.class_id.isin(ids)]
    present, missed = int((v.gt_voxels > 0).sum()), int(((v.gt_voxels > 0) & (v.pred_voxels == 0)).sum())
    per_scan = lambda n: n / scans if scans else np.nan
    return missed / present if present else np.nan, per_scan(missed), per_scan(int((v.gt_voxels == 0).sum()))


def versus(ref, others, unit='patients', name='SA_fedclasp'):
    """`ref` (a Series per patient or per cell) against each of {name: Series}, paired over their common units: both
    means, the mean difference ref - other with its bootstrap 95% CI and the Wilcoxon p, Holm-corrected in the table."""
    rows = {}
    for a, b in others.items():
        j = ref.index.intersection(b.index)
        n, d, lo, hi, p = paired(ref, b)
        rows[f'{name} − {a}'] = {unit: n, 'reference Dice': ref[j].mean(), 'other Dice': b[j].mean(),
                                 'mean Δ Dice': d, '95% CI low': lo, '95% CI high': hi, 'p (Wilcoxon)': p}
    t = pd.DataFrame.from_dict(rows, orient='index')
    if len(t):
        t['p (Holm)'] = holm(t['p (Wilcoxon)'])
    return t


def errors(vol, mode='auto'):
    """Per scan of one run: false-positive structures (predicted on a scan without them: gt_voxels == 0) and missed
    structures (gt_voxels > 0, nothing predicted)."""
    v = vol[vol['mode'] == mode]
    return (v.gt_voxels == 0).groupby(v.subject).sum(), ((v.gt_voxels > 0) & (v.pred_voxels == 0)).groupby(v.subject).sum()


def table(groups, columns):
    """One row per {name: [one metrics_volume DataFrame per seed]}, one column per {name: (mode, metric, row filters)};
    each cell lists the per-seed means over patients of the per-patient `metric` (seeds without such rows left out)."""
    cell = lambda vs, m, k, w: [x for x in (patient([v], m, k, **w).mean() for v in vs) if x == x]
    return pd.DataFrame({c: [cell(vs, m, k, w) for vs in groups.values()] for c, (m, k, w) in columns.items()},
                        index=pd.Index(list(groups)))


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


def paired(a, b, seed=0):
    """Two per-patient Series on their common patients: (patients, mean difference a - b, its bootstrap 95% CI with the
    patients resampled 1,000 times from a fixed seed, Wilcoxon signed-rank p). Fewer than 6 patients: no estimate; all
    differences zero: no p."""
    j = a.index.intersection(b.index)
    if len(j) < 6:
        return len(j), np.nan, np.nan, np.nan, np.nan
    d = a[j] - b[j]
    p = float(stats.wilcoxon(a[j], b[j]).pvalue) if d.any() else np.nan
    return (len(j), float(d.mean()), *bootstrap_ci(d, seed=seed), p)


HELPERS = (load, annotate, finished, inputs, patient, gap, errors, group_errors, table, fmt, holm, paired, versus)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='results/phase1')
    ap.add_argument('--out', default='results/phase2_summary')
    ap.add_argument('--runs', default='configs/phase2_sa_runs.yaml', help='the S-A run matrix: arms, seeds, pilots')
    ap.add_argument('--prepared', default='data/prepared', help='its classes.json names the class ids, as in train.py')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = {'__ROOT__': ROOT, '__RESULTS__': a.results, '__OUT__': out, '__RUNS__': a.runs, '__PREPARED__': a.prepared}

    def fill(t):
        for k, p in paths.items():
            t = t.replace(k, repr(str(Path(p).resolve())))
        return t.replace('__HELPERS__', '\n\n'.join(inspect.getsource(f) for f in HELPERS))

    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(t) if kind == 'md' else nbformat.v4.new_code_cell(fill(t)) for kind, t in CELLS]
    NotebookClient(nb, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(out)}}).execute()
    nbformat.write(nb, out / 'summary.ipynb')
    print(out / 'summary.ipynb')


if __name__ == '__main__':
    main()
