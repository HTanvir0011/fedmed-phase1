"""LaTeX for the supplementary tables added in the revision (referee report of 7 Dec 2026), written from the CSVs of
rv_tables.py and rv_duplicates.py into the marked blocks of revision/revised/supplementary.tex:
    %% <rv:NAME> ... %% </rv:NAME>
A table whose results are not in yet (its CSV is missing) keeps its placeholder block.
    python paper_springer/analysis_scripts/rv_supp_tex.py"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / 'results/revision/tables'
SUPP = ROOT / 'paper_springer/revision/revised/supplementary.tex'
MINUS = '−'


def num(x, signed=False):
    """'-0.014' -> '$-$0.014' (LaTeX minus); numbers get three decimals."""
    s = f'{x:+.3f}' if signed else (f'{x:.3f}' if isinstance(x, float) else str(x))
    return s.replace(MINUS, '-').replace('-', '$-$')


def tex(s):
    return str(s).replace(MINUS, '-').replace('-', '$-$').replace('±', '$\\pm$').replace('–', '--')


def pval(p):
    return '$<$0.0001' if p < 1e-4 else f'{p:.4f}'


def s8():
    t = pd.read_csv(T / 'rv1_sa_sites.csv', index_col=0)
    t.columns = [c.replace(MINUS, '-') for c in t.columns]
    sites = ['J', 'O', 'U']
    rows = [('Training / test scans', [f"{int(r['training scans']):,} / {int(r['test scans'])}" for _, r in t.iterrows()]),
            ('Age, median (IQR)', [tex(r['age, median (IQR)']) for _, r in t.iterrows()]),
            ('Female (\\%)', [f"{r['female (%)']:.0f}" for _, r in t.iterrows()]),
            ('Structures annotated (P1)', [str(int(r['structures annotated'])) for _, r in t.iterrows()])]
    auto = [('Centralised', 'auto: Centralised'), ('Local', 'auto: Local'), ('FedAvg', 'auto: FedAvg'),
            ('FedAvg, compute-matched', 'auto: FedAvg (compute-matched)'), ('FedCLASP', 'auto: FedCLASP'),
            ('FedCLASP, oracle boxes', 'oracle: FedCLASP')]
    diff = [('FedCLASP $-$ FedAvg', 'FedCLASP - FedAvg', 'p Holm (FedCLASP - FedAvg)'),
            ('FedCLASP $-$ FedAvg-cm', 'FedCLASP - FedAvg (compute-matched)',
             'p Holm (FedCLASP - FedAvg (compute-matched))')]
    out = [r'\begin{table}[!htbp]',
           r'\caption{Results per S-A site (protocol P1). Each site\textquoteright s test scans are scored against their '
           r'complete 117-structure reference. Dice per patient, mean $\pm$ SD over three seeds; differences are paired per '
           r'patient with seeds averaged, with 95\% bootstrap CIs and Holm correction over the three sites. Site U holds '
           r'the scans without a recorded institution, mostly of children}\label{tab:s8}',
           r'\footnotesize\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccc@{}}', r'\toprule',
           r'& J (institution J) & O (other institutions) & U (no institution)\\', r'\midrule']
    out += [f'{k} & ' + ' & '.join(v) + r'\\' for k, v in rows]
    out += [r'\midrule', r'\multicolumn{4}{@{}l}{\textit{Automatic Dice}}\\']
    out += [f'{k} & ' + ' & '.join(tex(t.loc[t.index[i], c]) for i in range(3)) + r'\\' for k, c in auto[:-1]]
    out += [r'\multicolumn{4}{@{}l}{\textit{Prompted Dice}}\\']
    out += [f'{auto[-1][0]} & ' + ' & '.join(tex(t.loc[t.index[i], auto[-1][1]]) for i in range(3)) + r'\\']
    out += [r'\midrule', r'\multicolumn{4}{@{}l}{\textit{Paired differences, automatic mode [95\% CI]}}\\']
    for k, c, p in diff:
        out.append(f'{k} & ' + ' & '.join(tex(t.loc[t.index[i], c]) for i in range(3)) + r'\\')
        out.append(r'\quad $p$ (Holm) & ' + ' & '.join(pval(t.loc[t.index[i], p]) for i in range(3)) + r'\\')
    out += [r'\botrule', r'\end{tabular*}', r'\par\smallskip', r'\begin{minipage}{\textwidth}', r'\footnotesize',
            r'FedAvg-cm: FedAvg trained for 26,100 steps to match FedCLASP\textquoteright s training time.',
            r'\end{minipage}', r'\end{table}']
    assert len(sites) == len(t)
    return '\n'.join(out)


def s10():
    t = pd.read_csv(T / 'rv3_sb_seeds.csv')
    t.columns = ['arm', 'seed', 'all', 'amos', 'kits23', 'pediatric', 'totalseg']
    t = t[~t.arm.str.contains(MINUS)]
    rank = pd.read_csv(T / 'rv3b_sb_rank_per_seed.csv', index_col=0)
    c = pd.read_csv(T / 'rv3c_sb_seed_pairs.csv')
    out = [r'\begin{table}[!htbp]',
           r'\caption{S-B per seed. (a) Automatic Dice per patient on all 339 test scans and per dataset, with the rank '
           r'of each method among the nine within the seed. (b) Paired differences within each seed (338 patients with '
           r'scored structures; 95\% bootstrap CI; Wilcoxon signed-rank test, Holm correction over the nine '
           r'comparisons)}\label{tab:s10}',
           r'\footnotesize\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llcccccc@{}}', r'\toprule',
           r'(a) Method & Seed & All scans & TotalSeg. & AMOS & KiTS23 & Pediatric & Rank\\', r'\midrule']
    last = None
    for _, r in t.iterrows():
        if last is not None and r.arm != last:
            out.append(r'\addlinespace[2pt]')
        out.append(f"{r.arm if r.arm != last else ''} & {r.seed} & {r['all']:.3f} & {r.totalseg:.3f} & {r.amos:.3f} & "
                   f"{r.kits23:.3f} & {r.pediatric:.3f} & {int(rank.loc[r.arm, str(r.seed)])}" + r'\\')
        last = r.arm
    out += [r'\botrule', r'\end{tabular*}', r'\par\medskip',
            r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccc@{}}', r'\toprule',
            r'(b) Comparison & Seed & Difference [95\% CI] & $p$ (Holm)\\', r'\midrule']
    last = None
    for _, r in c.iterrows():
        name = r.comparison.replace(MINUS, '$-$').replace('w/o reweighting', 'w/o rw.')
        out.append(f"{name if r.comparison != last else ''} & {r.seed} & {num(r.difference, True)} "
                   f"[{num(r.lo, True)}, {num(r.hi, True)}] & {pval(r['p Holm'])}" + r'\\')
        last = r.comparison
    out += [r'\botrule', r'\end{tabular*}', r'\end{table}']
    return '\n'.join(out)


def s11a():
    t = pd.read_csv(T / 'rv4_sb_structures.csv')
    t.columns = [c.replace(MINUS, '-') for c in t.columns]
    names = {'amos': 'AMOS', 'kits23': 'KiTS23', 'pediatric': 'Pediatric-CT-SEG', 'totalseg': 'TotalSegmentator'}
    alike = ('liver', 'spleen', 'kidney_left', 'kidney_right')
    out = [r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llcccccc@{}}', r'\toprule',
           r'(a) Dataset & Structure & Scans & Local & Central & FedAvg & FedCLASP & \twoline{FedAvg $-$\\Local}\\',
           r'\midrule']
    for k, (ds, g) in enumerate(t.groupby('dataset', sort=True)):
        g = g.sort_values('oracle FedAvg - Local')
        pick = pd.concat([g.head(3), g[g.structure.isin(alike)]]).drop_duplicates('structure')
        if k:
            out.append(r'\addlinespace[2pt]')
        for i, (_, r) in enumerate(pick.iterrows()):
            out.append(f"{names[ds] if i == 0 else ''} & {r.structure.replace('_', ' ')} & {int(r.scans)} & "
                       f"{r['oracle Local']:.3f} & {r['oracle Centralised']:.3f} & {r['oracle FedAvg']:.3f} & "
                       f"{r['oracle FedCLASP']:.3f} & {num(r['oracle FedAvg - Local'], True)}" + r'\\')
    out += [r'\botrule', r'\end{tabular*}']
    return '\n'.join(out)


def s13():
    d = ROOT / 'results/revision/duplicates'
    s = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    r = pd.read_csv(d / 'rescore_without_twins.csv', index_col=0)
    twins = (d / 'test_scans_with_twin.txt').read_text(encoding='utf-8').split()
    rows = [('CT scans in TotalSegmentator v3.0.0', f"{s['scans']:,}"),
            ('Scans with $\\geq$10 completely covered bones', f"{s['scans with >= 10 complete bones']:,}"),
            ('Pairs sharing $\\geq$10 such bones', f"{s['comparable pairs']:,}"),
            ('\\quad of them within one institution', f"{s['comparable pairs, same institute']:,}"),
            ('Candidate duplicate pairs', str(s['candidates'])),
            ('\\quad within one institution', str(s['candidates, same institute'])),
            ('\\quad across institutions (chance)', str(s['candidates, different institutes (chance)'])),
            ('Expected by chance within institutions', f"{s['expected chance candidates among same-institute pairs']:.1f}"),
            ('Candidate pairs across training/validation and test', str(s['candidates across train/val and test'])),
            ('Test scans with a candidate twin in training or validation', f"{s['test scans with a candidate twin in train or val']} ({', '.join(twins)})")]
    out = [r'\begin{table}[!htbp]',
           r'\caption{Duplicate-patient check on TotalSegmentator v3.0.0. (a) Candidate pairs: scans whose completely '
           r'covered bones (vertebrae, ribs, sacrum, hips, femora, humeri, scapulae, claviculae, sternum, skull) number at '
           r'least ten in common and agree in volume within 4\% for 80\% of them, with sex and age (within two years) not '
           r'contradicting. Pairs across institutions estimate the chance rate. (b) Main S-A comparisons in automatic mode '
           r'with and without the test scans that have a candidate twin in training or validation}\label{tab:s13}',
           r'\footnotesize',
           r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lr@{}}', r'\toprule', r'(a) Check & Count\\', r'\midrule']
    out += [f'{k} & {v}' + r'\\' for k, v in rows]
    out += [r'\botrule', r'\end{tabular*}', r'\par\medskip', r'\setlength{\tabcolsep}{2pt}',
            r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccc@{}}', r'\toprule',
            r'(b) Test scans & $n$ & FedCLASP & FedAvg & FedAvg-cm & \twoline{FedCLASP $-$\\FedAvg {[}95\% CI{]}} & '
            r'\twoline{FedCLASP $-$\\FedAvg-cm {[}95\% CI{]}}\\', r'\midrule']
    for label, x in r.iterrows():
        d1, d2 = (re.sub(r', p = .*', '', x[c]) for c in ('FedCLASP - fedavg', 'FedCLASP - fedavg_cm'))
        out.append(f"{'All' if label.startswith('all') else 'Without twins'} & {x['test scans']} & "
                   f"{x['auto Dice fedclasp']:.3f} & {x['auto Dice fedavg']:.3f} & {x['auto Dice fedavg_cm']:.3f} & "
                   f'{tex(d1)} & {tex(d2)}' + r'\\')
    out += [r'\botrule', r'\end{tabular*}', r'\end{table}']
    return '\n'.join(out)


def ci(s, two=False):
    """'+0.034 [+0.028, +0.040]' -> LaTeX; two: the CI on a second line."""
    if s != s:
        return ''
    s = tex(s.replace('+', ''))
    return r'\twoline{' + s.replace(' [', r'\\{[}').replace(']', '{]}') + '}' if two else s  # \\[ would read a length


def s9():
    """(a) the threshold sweep (rv5); (b) the retrained arms, still a placeholder until their table exists."""
    if not (T / 'rv5_sa_thresholds.csv').exists():
        return None
    t = pd.read_csv(T / 'rv5_sa_thresholds.csv', index_col=0)
    t.columns = [c.replace(MINUS, '-') for c in t.columns]
    arms = ['FedCLASP', 'FedAvg', 'FedAvg (compute-matched)', 'Centralised']
    mean = lambda c: float(str(c).split('±')[0])  # noqa: E731
    sd = max(float(str(c).split('±')[1]) for a in arms for c in t[a] if '±' in str(c))
    out = [r'\setlength{\tabcolsep}{2pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccc@{}}', r'\toprule',
           r'(a) Setting & FedCLASP & FedAvg & FedAvg-cm & Central & \twoline{FedCLASP\\$-$ FedAvg} & '
           r'\twoline{FedCLASP\\$-$ FedAvg-cm}\\', r'\midrule',
           r'\multicolumn{7}{@{}l}{\textit{Presence threshold (region fraction 0.5)}}\\']
    for k, r in t.iterrows():
        if k == 'region 0.3':
            out.append(r'\multicolumn{7}{@{}l}{\textit{Region fraction (presence threshold 0.3)}}\\')
        label = k.split()[1] + (' (default)' if k == 'presence 0.3' else '')
        out.append(f'\\quad {label} & ' + ' & '.join(f'{mean(r[a]):.3f}' for a in arms) +
                   f" & {ci(r['FedCLASP - FedAvg'], True)} & {ci(r['FedCLASP - FedAvg (compute-matched)'], True)}" + r'\\')
        if k == 'region 0.3':
            out.append(r'\quad 0.5 (default) & \multicolumn{6}{c}{as presence threshold 0.3}\\')
    out += [r'\botrule', r'\end{tabular*}', r'\par\smallskip', r'\begin{minipage}{\textwidth}', r'\footnotesize',
            f'Dice per patient, mean over three seeds (SD over seeds at most {sd:.3f}); differences paired per patient '
            'with seeds averaged, 95\\% bootstrap CI in brackets. Ranking of the four arms at every '
            'setting: ' + tex('; '.join(sorted(set(t.ranking)))).replace('FedAvg (compute$-$matched)', 'FedAvg-cm')
            .replace(' > ', ' $>$ ') + '.',
            r'\end{minipage}', r'\par\medskip']
    if not (T / 'rv10_training_settings.csv').exists():
        out.append(r'\pend{(b) Retrained arms: teacher threshold 0.7, distillation weight 0.25 and 1.0, $\gamma=0.5$ on S-A, '
                   r'$\gamma=0.5$ on S-B.}')
        return '\n'.join(out)
    b = pd.read_csv(T / 'rv10_training_settings.csv', index_col=[0, 1])
    b.columns = [c.replace(MINUS, '-') for c in b.columns]
    out += [r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llccccc@{}}', r'\toprule',
            r'(b) & Setting changed & Dice & \twoline{$-$ FedCLASP\\(default)} & $p$ (Holm) & $-$ FedAvg & $-$ FedAvg-cm\\',
            r'\midrule']
    for k, ((scen, setting), r) in enumerate(b.iterrows()):
        if k and scen != b.index[k - 1][0]:
            out.append(r'\addlinespace[2pt]')
        first = scen if k == 0 or scen != b.index[k - 1][0] else ''
        cell = lambda c: ci(r[c], True) if c in r and isinstance(r[c], str) else ''  # noqa: E731
        p = pval(r['p Holm']) if 'p Holm' in r and r['p Holm'] == r['p Holm'] else ''
        out.append(f"{first} & {tex(setting).replace('γ', '$\\gamma$')} & {tex(r['Dice'])} & {cell('- FedCLASP')} & {p} & "
                   f"{cell('- FedAvg')} & {cell('- FedAvg-cm')}" + r'\\')
    out += [r'\botrule', r'\end{tabular*}', r'\par\smallskip', r'\begin{minipage}{\textwidth}', r'\footnotesize',
            r'Defaults: teacher threshold 0.9, distillation weight 0.5, $\gamma=1$. S-B: all 339 test scans. Differences '
            r'paired per patient with seeds averaged, 95\% bootstrap CI in brackets; Holm over the changed settings of a '
            r'scenario.', r'\end{minipage}']
    return '\n'.join(out)


def s11b():
    if not (T / 'rv7_sb_kits.csv').exists():
        return None
    t = pd.read_csv(T / 'rv7_sb_kits.csv', index_col=0)
    t.index = [i.replace(MINUS, '-') for i in t.index]
    cols = ['Dice, kidney with tumour', 'Dice, tumour left out', 'tumour predicted as kidney (%)']
    n = int(t['KiTS23 test scans'].dropna().max())
    out = [r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccc@{}}', r'\toprule',
           f'(b) KiTS23 ({n} test scans) & \\twoline{{Dice, kidney\\\\with tumour}} & '
           r'\twoline{Dice, tumour\\left out} & \twoline{Tumour predicted\\as kidney (\%)}\\', r'\midrule']
    for k, r in t.iterrows():
        cells = [ci(r[c]) if k == 'FedAvg - FedCLASP' else tex(r[c]) if r[c] == r[c] else '' for c in cols]
        out.append(('FedAvg $-$ FedCLASP {[}95\\% CI{]}' if k == 'FedAvg - FedCLASP' else k) + ' & ' + ' & '.join(cells) + r'\\')
    out += [r'\botrule', r'\end{tabular*}']
    return '\n'.join(out)


def s12():
    if not (T / 'rv8_sb_taxonomy.csv').exists():
        return None
    t = pd.read_csv(T / 'rv8_sb_taxonomy.csv')
    names = {'all': 'All', 'totalseg': 'TotalSeg.', 'amos': 'AMOS', 'pediatric': 'Pediatric', 'kits23': 'KiTS23'}
    cats = ['right structure', 'neighbouring level', 'left-right twin', 'another structure', 'outside the labelled structures',
            'missed']
    out = [r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llrcccccccc@{}}', r'\toprule',
           r'Dataset & Model & $n$ & \twoline{Right\\structure} & \twoline{Neighb.\\level} & \twoline{Left-right\\twin} & '
           r'\twoline{Another\\structure} & \twoline{Outside\\labelled} & Missed & \twoline{False alarms\\per scan}\\',
           r'\midrule']
    for k, (ds, g) in enumerate(sorted(t.groupby('dataset'), key=lambda x: list(names).index(x[0]))):
        if k:
            out.append(r'\addlinespace[2pt]')
        for i, (_, r) in enumerate(g.set_index('arm').reindex(['Local', 'Centralised', 'FedAvg', 'FedCLASP']).dropna(how='all').iterrows()):
            out.append(f"{names[ds] if i == 0 else ''} & {r.name.replace('Centralised', 'Central')} & "
                       f"{int(r['structures present']):,} & " +
                       ' & '.join(f'{r[c]:.1f}' for c in cats) + f" & {r['false alarms per scan']:.2f}" + r'\\')
    out += [r'\botrule', r'\end{tabular*}', r'\par\smallskip', r'\begin{minipage}{\textwidth}', r'\footnotesize',
            r'$n$: structures present per seed. False alarms: structures that the scan\textquoteright s dataset labels, '
            r'absent from the scan but predicted. Local: the model of the scan\textquoteright s own dataset.',
            r'\end{minipage}']
    return '\n'.join(out)


def s14():
    """(a) SAM with TotalSegmentator boxes (rv6; a placeholder until the kernels are in); (b) where TotalSegmentator's own
    rib and vertebra masks land (rv6b), against FedCLASP's self-prompting (phase2_conf, as Fig. 6)."""
    out = []
    if (T / 'rv6_sa_localiser.csv').exists():
        t = pd.read_csv(T / 'rv6_sa_localiser.csv', header=[0, 1], index_col=[0, 1])
        g = lambda r, part, m: r.get((part, m), float('nan'))  # noqa: E731
        f = lambda v: f'{v:.3f}' if v == v else ''  # noqa: E731
        # on the ribs and vertebrae both TS settings give SAM the same boxes, so that part shows own, TS and true boxes
        parts = (('all structures', ['own boxes', 'TS boxes for ribs and vertebrae', 'TS boxes for all', 'true boxes']),
                 ('ribs and vertebrae', ['own boxes', 'TS boxes for ribs and vertebrae', 'true boxes']))
        out += [r'\setlength{\tabcolsep}{2.5pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llccccccc@{}}', r'\toprule',
                r'& & \multicolumn{4}{c}{All structures, boxes from} & \multicolumn{3}{c}{Ribs and vertebrae, boxes from}\\',
                r'\cmidrule(lr){3-6}\cmidrule(l){7-9}',
                r'(a) Scans & SAM & own & TS r+v & TS all & true & own & TS & true\\', r'\midrule']
        for k, (subset, g_) in enumerate(t.groupby(level=0, sort=False)):
            if k:
                out.append(r'\addlinespace[2pt]')
            for i, ((_, arm), r) in enumerate(g_.iterrows()):
                first = subset.split()[0] if i == 0 else ''
                if arm == 'TotalSegmentator alone':
                    out.append(f'{first} & TS alone & \\multicolumn{{4}}{{c}}{{{f(g(r, "all structures", "own boxes"))}}} & '
                               f'\\multicolumn{{3}}{{c}}{{{f(g(r, "ribs and vertebrae", "own boxes"))}}}' + r'\\')
                    continue
                cells = []
                for part, ms in parts:
                    for m in ms:
                        v = f(g(r, part, m))
                        gap = g(r, part, f'% of gap, TS boxes for {"ribs and vertebrae" if "ribs" in m else "all"}')
                        cells.append(v + (f' ({gap:.0f}\\%)' if m.startswith('TS') and gap == gap else ''))
                out.append(f"{first} & {arm.replace('SAM, ', '').replace('FedAvg (compute-matched)', 'FedAvg-cm').replace('Centralised', 'Central')} & " +
                           ' & '.join(cells) + r'\\')
        out += [r'\botrule', r'\end{tabular*}', r'\par\smallskip', r'\begin{minipage}{\textwidth}', r'\footnotesize',
                r'Dice per patient, seeds averaged. TS: TotalSegmentator; TS r+v: its boxes for the ribs and vertebrae only. '
                r'In brackets: share of the gap between own and true boxes that the TotalSegmentator boxes close (as Fig.~8; '
                r'not available for FedAvg-cm, which was not evaluated with true boxes). TS alone: TotalSegmentator\textquoteright s '
                r'own segmentation, over the 116 classes it shares with our label set.',
                r'\end{minipage}', r'\par\medskip']
    else:
        out += [r'\pend{(a) SAM with TotalSegmentator boxes: from the S-A evaluation kernels (modes pred3d and hybrid).}',
                r'\par\medskip']
    lv = pd.read_csv(T / 'rv6b_ts_levels.csv', index_col=0)
    c2 = pd.read_csv(ROOT / 'results/phase2_conf/tables/conf2_by_group.csv')
    fc = c2[(c2.arm == 'FedCLASP') & (c2['mode'] == 'auto') & (c2.group == 'ribs and vertebrae')].iloc[0]
    cats = ['right structure', 'neighbouring level', 'left-right twin', 'another structure', 'background', 'missed']
    out += [r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccc@{}}', r'\toprule',
            r'(b) Ribs and vertebrae & \twoline{Right\\structure} & \twoline{Neighb.\\level} & '
            r'\twoline{Left-right\\twin} & \twoline{Another\\structure} & Background & Missed\\', r'\midrule',
            r'FedCLASP, own boxes & ' + ' & '.join(f'{fc[c]:.1f}' for c in cats) + r'\\']
    for k, r in lv.iterrows():
        out.append(f"TotalSegmentator, {k.replace(' test scans', '').replace(' held-out scans', ' held out')} & "
                   + ' & '.join(f'{r[c]:.1f}' for c in cats) + r'\\')
    counts = ' and '.join(f"{int(r['ribs and vertebrae present']):,} in the {k.split()[0]} scans" for k, r in lv.iterrows())
    out += [r'\botrule', r'\end{tabular*}', r'\par\smallskip', r'\begin{minipage}{\textwidth}', r'\footnotesize',
            r'Percentage of the ribs and vertebrae present in the test scans, by where the predicted mask overlaps most '
            r'(as Fig.~6). FedCLASP: all 109 test scans, three seeds. TotalSegmentator: its own label maps; ribs and '
            f'vertebrae present: {counts}.',
            r'\end{minipage}']
    return '\n'.join(out)


def put(text, name, body):
    pat = re.compile(rf'(%% <rv:{name}>\n)(?:.*?\n)?(%% </rv:{name}>)', re.S)
    assert pat.search(text), f'marker rv:{name} missing'
    return pat.sub(lambda m: m.group(1) + body + '\n' + m.group(2), text)


if __name__ == '__main__':
    s = SUPP.read_text(encoding='utf-8')
    for name, f in (('S8', s8), ('S9', s9), ('S10', s10), ('S11a', s11a), ('S11b', s11b), ('S12', s12), ('S13', s13),
                    ('S14', s14)):
        body = f()
        if body is not None:  # None: its results are not in yet, the placeholder stays
            s = put(s, name, body)
    SUPP.write_text(s, encoding='utf-8')
    print('written:', SUPP)
