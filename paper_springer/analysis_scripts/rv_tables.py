"""Revision tables (referee report of 7 Dec 2026), from the local results only (no GPU):
  rv1_sa_sites           M3  per S-A site: data, automatic and oracle Dice of the main arms, FedCLASP - FedAvg and
                             FedCLASP - compute-matched FedAvg within the site (bootstrap 95% CI, Wilcoxon, Holm over sites)
  rv2_communication      M5  payload per round and per run (fp32, both directions, all sites) and server aggregation time
  rv3_sb_seeds           M7  S-B automatic Dice per seed and dataset (339 test scans), FedCLASP - FedAvg per seed
  rv4_sb_structures      M2  S-B oracle Dice per dataset and structure: own-dataset (local) model against federated ones
  rv6b_ts_levels         M4  where TotalSegmentator's own rib and vertebra masks land (local label maps)
and, once the revision kernels (tools/scratchpad_archive/rv_push.py, rv_fetch.py) are in results/revision/fedmed-rv-*:
  rv5_sa_thresholds      M6  S-A automatic Dice over the presence threshold and the region fraction
  rv6_sa_localiser       M4  S-A SAM with TotalSegmentator boxes (all structures; ribs and vertebrae only)
  rv7_sb_kits            M2  KiTS23 kidneys rescored without the tumour
  rv8_sb_taxonomy        M2  where S-B automatic masks land, per arm and dataset
and, once the retrained arms are evaluated (S-B: also their remaining test scans, sb_push.py --job rest, sb_fetch.py --build):
  rv9_p2_compute         M7  under P2, FedAvg given FedCLASP's compute against FedCLASP (S-A, S-B)
  rv10_training_settings M6  FedCLASP retrained with teacher threshold 0.7, distillation weight 0.25 / 1.0, gamma 0.5
Usage (repo dir): python paper_springer/analysis_scripts/rv_tables.py   # -> results/revision/tables/*.csv + *.md"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from phase2_summary import annotate, fmt, holm, load, paired, patient  # noqa: E402
from train import fedavg, label_aware_rows, resolve_label_sets  # noqa: E402

OUT = ROOT / 'results' / 'revision' / 'tables'
RV = ROOT / 'results' / 'revision'
SEEDS = (0, 1, 2)
SA_ARMS = {'FedCLASP': 'SA_fedclasp', 'FedAvg': 'SA_fedavg', 'FedAvg (compute-matched)': 'SA_fedavg_cm',
           'Centralised': 'SA_central'}
SB_ARMS = {'SB_local': 'Local', 'SB_central': 'Centralised', 'SB_fedavg': 'FedAvg', 'SB_fedclasp': 'FedCLASP'}
CLASSES = json.loads((ROOT / 'data/prepared/classes.json').read_text(encoding='utf-8'))
NAMES = {i: n for n, i in CLASSES.items()}
RIBS_VERTEBRAE = {i for n, i in CLASSES.items() if n.startswith(('rib_', 'vertebrae_'))}


def save(t, name):
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f'{name}.csv')
    (OUT / f'{name}.md').write_text(t.to_markdown(), encoding='utf-8')
    print(f'\n## {name}\n{t.to_markdown()}')


def runs(results, arm):
    return [v for v in (load(results, f'{arm}_s{s}')['volumes'] for s in SEEDS) if v is not None]


def sa_sites():
    meta = pd.read_csv(ROOT / 'data/TotalSegmentator_v3/Totalsegmentator_dataset_v300/meta.csv', sep=';', encoding='utf-8-sig')
    splits = json.loads((ROOT / 'data/prepared/splits.json').read_text(encoding='utf-8'))['splits']
    split_of = {s: k for k, ids in splits.items() for s in ids}
    meta = meta[meta.image_id.isin(split_of)].assign(split=lambda m: m.image_id.map(split_of),
                                                     site=lambda m: np.where(m.institute.isna(), 'unknown',
                                                                             np.where(m.institute == 'J', 'J', 'other')))
    classes = json.loads((ROOT / 'data/prepared/classes.json').read_text(encoding='utf-8'))
    names = [n for n, _ in sorted(classes.items(), key=lambda kv: kv[1])]
    own = resolve_label_sets(str(ROOT / 'configs/label_sets/sa_p1.yaml'), ['J', 'other', 'unknown'], names)
    arms = {'Centralised': 'SA_central', 'Local': 'SA_local', 'FedAvg': 'SA_fedavg', 'FedAvg (compute-matched)': 'SA_fedavg_cm',
            'FedCLASP': 'SA_fedclasp'}
    V = {k: runs(ROOT / 'results/phase1', a) for k, a in arms.items()}
    rows, tests = {}, {'FedCLASP − FedAvg': 'FedAvg', 'FedCLASP − FedAvg (compute-matched)': 'FedAvg (compute-matched)'}
    for site in ('J', 'other', 'unknown'):
        m = meta[meta.site == site]
        q = m.age.quantile([0.25, 0.5, 0.75])
        r = {'training scans': int((m.split == 'train').sum()), 'test scans': int((m.split == 'test').sum()),
             'age, median (IQR)': f'{q[0.5]:.0f} ({q[0.25]:.0f}–{q[0.75]:.0f})',
             'female (%)': round(100 * (m.gender == 'f').sum() / m.gender.notna().sum(), 1),
             'structures annotated': len(own[site])}
        for k, vs in V.items():
            r[f'auto: {k}'] = fmt([patient([v], 'auto', site=site).mean() for v in vs], 3)
        r['oracle: FedCLASP'] = fmt([patient([v], 'oracle', site=site).mean() for v in V['FedCLASP']], 3)
        for name, other in tests.items():
            n, d, lo, hi, p = paired(patient(V['FedCLASP'], 'auto', site=site), patient(V[other], 'auto', site=site))
            r[name] = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]'
            r[f'p ({name})'] = p
        rows[site] = r
    t = pd.DataFrame.from_dict(rows, orient='index')
    for name in tests:
        t[f'p Holm ({name})'] = holm(t[f'p ({name})'])
    save(t.rename(index={'J': 'J', 'other': 'O (other institutes)', 'unknown': 'U (no institute; paediatric)'}),
         'rv1_sa_sites')


def nnunet_resenc_m_params(f=(32, 64, 128, 256, 320), blocks=(1, 3, 4, 6, 6), k=27, cin=1, ncls=118):
    """Parameters of nnU-Net's ResidualEncoderUNet as its plans configure it for our data (5 stages, 3x3x3 kernels,
    stride 2 from stage 1, conv bias, affine instance norm, one decoder conv per stage, a 1x1x1 output conv per decoder
    stage), counted as dynamic_network_architectures builds it: stem conv; BasicBlockD (two convs, an avg-pool + 1x1x1
    projection without bias where stride or width change); transposed conv + conv on the concatenated skip."""
    conv = lambda i, o, kk=k, bias=True: i * o * kk + (o if bias else 0) + 2 * o  # conv + its affine norm
    n, prev = conv(cin, f[0]), f[0]
    for s, (c, b) in enumerate(zip(f, blocks)):
        for j in range(b):
            i = prev if j == 0 else c
            n += conv(i, c) + conv(c, c) + (conv(i, c, 1, False) if j == 0 and i != c else 0)
        prev = c
    for s in range(len(f) - 1, 0, -1):  # decoder, deepest first
        n += f[s] * f[s - 1] * 8 + f[s - 1] + conv(2 * f[s - 1], f[s - 1]) + f[s - 1] * ncls + ncls
    return n


# trainable parameters a site sends (methods notes; model_info.json): every 2D arm trains 2,233,345; FedSA and IAT keep
# 525,312 of them local; FFA-LoRA freezes the B factors
SHARED = {'fedavg': 2_233_345, 'fedsa': 1_708_033, 'iat': 1_708_033, 'ffa': 1_702_913}


def communication():
    """Shared parameters x 4 bytes x 2 directions x sites per round (train.py's comm_mb_round), from the training logs."""
    rows = {}
    for scen, arms, sites in (('S-A', ['SA_fedavg', 'SA_fedavg_cm', 'SA_fedprox', 'SA_menu', 'SA_condist', 'SA_fedclasp',
                                       'SA_fedsa', 'SA_iat', 'SA_ffa'], 3),
                              ('S-B', ['SB_fedavg', 'SB_menu', 'SB_condist', 'SB_fedclasp', 'SB_fedsa', 'SB_iat'], 4)):
        for arm in arms:
            logs = [ROOT / 'results/phase1' / f'{arm}_s{s}' / 'run' / 'log.jsonl' for s in SEEDS]
            L = [[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] for p in logs if p.exists()]
            mb = {r['comm_mb_round'] for rs in L for r in rs if r.get('comm_mb_round') is not None}
            rounds = {max(r.get('round') or 0 for r in rs) for rs in L}
            assert len(mb) == 1 and len(rounds) == 1, (arm, mb, rounds)
            mb, rounds = mb.pop(), rounds.pop()
            hours = [max(r.get('hours') or 0 for r in rs) for rs in L]
            n = SHARED.get(arm.split('_', 1)[1], SHARED['fedavg'])
            assert round(8 * sites * n / 1e6, 2) == mb, (arm, n, mb)  # the logged payload is these parameters
            rows[(scen, arm)] = {'shared parameters': n, 'sites': sites,
                                 'MB per site and round (up + down)': round(mb / sites, 2), 'MB per round (all sites)': mb,
                                 'rounds': rounds, 'GB per run': round(mb * rounds / 1e3, 2),
                                 'training hours (T4)': fmt(hours, 2)}
    p3 = nnunet_resenc_m_params()
    rows[('S-A', 'SA3D_fedavg / SA3D_condist')] = {'shared parameters': p3, 'sites': 3,
                                                   'MB per site and round (up + down)': round(8 * p3 / 1e6, 2),
                                                   'MB per round (all sites)': round(24 * p3 / 1e6, 2), 'rounds': 500,
                                                   'GB per run': round(24 * p3 * 500 / 1e9, 1), 'training hours (T4)': ''}
    t = pd.DataFrame.from_dict(rows, orient='index').rename_axis(['scenario', 'arm'])
    t['server aggregation per round (ms, CPU)'] = [aggregation_ms(r['shared parameters'], r['sites'], a.endswith(('menu', 'fedclasp')))
                                                   for (_, a), r in t.iterrows()]
    save(t, 'rv2_communication')


def aggregation_ms(params, sites, label_aware, reps=5):
    """Wall time of one server aggregation on this machine's CPU (torch, fp32): train.fedavg over the sites' states, plus
    label_aware_rows for the class tokens and head queries (118 x 256 each) where the arm averages them per class.
    The states are random tensors of the real total size in 20 tensors (the timing depends on the size only)."""
    torch.manual_seed(0)
    shapes = [(params // 20,)] * 19 + [(params - 19 * (params // 20),)]
    states = [{f't{i}': torch.randn(s) for i, s in enumerate(shapes)} for _ in range(sites)]
    tokens = [torch.randn(118, 256) for _ in range(sites)]
    ls = {s: set(range(1, 118, 1 + s)) for s in range(sites)}
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fedavg(states, [1.0] * sites)
        if label_aware:
            for _ in range(2):
                label_aware_rows(tokens, tokens[0], ls, list(range(sites)), [1.0] * sites)
        best = min(best, time.perf_counter() - t0)
    return round(1e3 * best, 1)


def sb_seeds():
    arms = {'Local': 'SB_local', 'Centralised': 'SB_central', 'FedAvg': 'SB_fedavg', 'MENU-style': 'SB_menu',
            'ConDist-style': 'SB_condist', 'FedSA-LoRA': 'SB_fedsa', 'IAT': 'SB_iat', 'FedCLASP': 'SB_fedclasp',
            'FedCLASP w/o reweighting': 'SB_fedclasp_norw'}
    R = ROOT / 'results/phase2_sbfull'
    rows = {}
    for k, a in arms.items():
        for s in SEEDS:
            v = load(R, f'{a}_s{s}')['volumes']
            if v is None:
                continue
            r = {'all (339)': patient([v], 'auto').mean()}
            for site in sorted(v.site.unique()):
                r[site] = patient([v], 'auto', site=site).mean()
            rows[(k, s)] = r
    t = pd.DataFrame.from_dict(rows, orient='index').rename_axis(['arm', 'seed'])
    d = (t.loc['FedCLASP'] - t.loc['FedAvg']).assign(arm='FedCLASP − FedAvg').set_index('arm', append=True).swaplevel()
    t = pd.concat([t, d]).round(3)
    save(t, 'rv3_sb_seeds')
    rank = t.drop(index='FedCLASP − FedAvg', level=0)['all (339)'].unstack('seed').rank(ascending=False).astype(int)
    save(rank, 'rv3b_sb_rank_per_seed')
    # each seed on its own: paired per-patient differences, so seed variance and patient pairing are not mixed
    P = {k: {s: patient([load(R, f'{a}_s{s}')['volumes']], 'auto') for s in SEEDS}
         for k, a in (('FedCLASP', 'SB_fedclasp'), ('FedCLASP w/o reweighting', 'SB_fedclasp_norw'), ('FedAvg', 'SB_fedavg'))}
    pairs = {(f'{x} − {y}', s): paired(P[x][s], P[y][s]) for x, y in (('FedCLASP', 'FedAvg'),
             ('FedCLASP w/o reweighting', 'FedAvg'), ('FedCLASP', 'FedCLASP w/o reweighting')) for s in SEEDS}
    c = pd.DataFrame.from_dict(pairs, orient='index', columns=['patients', 'difference', 'lo', 'hi', 'p'])
    c['p Holm'] = holm(c.p.to_numpy())
    c.index = pd.MultiIndex.from_tuples(c.index, names=['comparison', 'seed'])
    save(c.round({'difference': 4, 'lo': 4, 'hi': 4}), 'rv3c_sb_seed_pairs')


def sb_structures():
    classes = json.loads((ROOT / 'data/prepared/classes.json').read_text(encoding='utf-8'))
    name = {i: n for n, i in classes.items()}
    arms = {'Local': 'SB_local', 'Centralised': 'SB_central', 'FedAvg': 'SB_fedavg', 'FedCLASP': 'SB_fedclasp'}
    R = ROOT / 'results/phase2_sbfull'
    cols = {}
    for k, a in arms.items():
        for mode in ('oracle', 'auto'):
            cols[(mode, k)] = patient(runs(R, a), mode, by=['site', 'class_id'])
    t = pd.DataFrame(cols)
    n = runs(R, 'SB_local')[0].query("mode == 'oracle' and gt_voxels > 0").groupby(['site', 'class_id']).subject.nunique()
    t.insert(0, ('', 'scans'), n)
    t[('oracle', 'FedAvg − Local')] = t[('oracle', 'FedAvg')] - t[('oracle', 'Local')]
    t[('oracle', 'FedCLASP − Local')] = t[('oracle', 'FedCLASP')] - t[('oracle', 'Local')]
    t.index = pd.MultiIndex.from_tuples([(s, name[c]) for s, c in t.index], names=['dataset', 'structure'])
    t.columns = [' '.join(x for x in c if x) for c in t.columns]
    save(t.round(3).sort_values(['dataset', 'oracle FedAvg − Local']), 'rv4_sb_structures')


def rv_runs(arm):
    """An arm's metrics_volume per seed from the revision kernels (results/revision/fedmed-rv-*/**/<arm>_s<seed>/), as
    far as fetched."""
    out = []
    for s in SEEDS:
        f = next(RV.glob(f'fedmed-rv-*/**/{arm}_s{s}/metrics_volume.csv'), None)
        if f is not None:
            v = pd.read_csv(f, keep_default_na=False, na_values=['', 'nan'])
            out.append(v.assign(site=v.site.fillna('unknown').astype(str)))
    return out


def cut(vols, ids=None, cls=None):
    """The rows of the given subjects and class ids (None: all)."""
    out = []
    for v in vols:
        keep = pd.Series(True, index=v.index)
        if ids is not None:
            keep &= v.subject.isin(ids)
        if cls is not None:
            keep &= v.class_id.isin(cls)
        out.append(v[keep])
    return out


def clean65():
    """The 65 test scans in the test split of dataset v2.0.1, which TotalSegmentator's released model never trained on
    (as phase1_summary.py)."""
    test = json.loads((ROOT / 'data/prepared/splits.json').read_text(encoding='utf-8'))['splits']['test']
    v2 = {}
    for line in (ROOT / 'data/totalseg_v201_meta.csv').read_text(encoding='utf-8-sig').splitlines()[1:]:
        parts = line.split(';') if ';' in line else line.split(',')
        v2[parts[0]] = parts[1]
    clean = sorted(s for s in test if v2.get(s) == 'test')
    assert len(clean) == 65, len(clean)
    return clean


SWEEP = {**{f'presence {t}': f'auto_t{t}' for t in ('0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7')},
         'region 0.3': 'auto_r0.3', 'region 0.7': 'auto_r0.7'}


def sa_thresholds():
    """S9a (M6): automatic Dice per patient as the presence threshold (region fraction 0.5) or the region fraction
    (presence threshold 0.3) varies; the main setting, presence 0.3 and region 0.5, is auto_t0.3."""
    V = {k: rv_runs(a) for k, a in SA_ARMS.items()}
    if any(len(v) < len(SEEDS) for v in V.values()):
        return print('rv5: waiting for the S-A revision kernels', {k: len(v) for k, v in V.items()})
    for k, a in SA_ARMS.items():  # the main setting must reproduce the Phase 1 evaluation
        p1 = runs(ROOT / 'results/phase1', a)
        print(f'rv5 check, {k}: |auto_t0.3 - Phase 1 auto| per seed',
              [round(abs(patient([v], 'auto_t0.3').mean() - patient([w], 'auto').mean()), 5) for v, w in zip(V[k], p1)])
    rows = {}
    for name, m in SWEEP.items():
        P = {k: patient(vs, m) for k, vs in V.items()}
        r = {k: fmt([patient([v], m).mean() for v in vs], 3) for k, vs in V.items()}
        for other in ('FedAvg', 'FedAvg (compute-matched)'):
            _, d, lo, hi, _ = paired(P['FedCLASP'], P[other])
            r[f'FedCLASP − {other}'] = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]'
        r['ranking'] = ' > '.join(sorted(P, key=lambda k: -P[k].mean()))
        rows[name] = r
    save(pd.DataFrame.from_dict(rows, orient='index').rename_axis('setting'), 'rv5_sa_thresholds')


def sa_localiser():
    """S14 (M4): SAM with boxes from TotalSegmentator's released model (its label maps in results/phase1/TotalSeg): for
    the ribs and vertebrae only, with SAM's own per-slice boxes elsewhere (hybrid), and for every structure (pred3d);
    against its own boxes (auto_t0.3) and the true boxes (auto_PB, results/phase2_dx), on all 109 test scans and on the
    65 that TotalSegmentator never trained on. % of gap = (Dice - own) / (true boxes - own), as in Fig. 8."""
    V = {k: rv_runs(a) for k, a in SA_ARMS.items()}
    if any(len(v) < len(SEEDS) for v in V.values()):
        return print('rv6: waiting for the S-A revision kernels', {k: len(v) for k, v in V.items()})
    ts = load(ROOT / 'results/phase1', 'TotalSeg')['volumes']
    ts = ts[ts.class_id != CLASSES['vertebrae_L6']]  # TotalSegmentator does not segment L6: its shared classes
    DX = {a: [pd.read_csv(ROOT / 'results/phase2_dx' / f'{a}_s{s}' / 'metrics_volume.csv') for s in SEEDS]
          for a in SA_ARMS.values() if (ROOT / 'results/phase2_dx' / f'{a}_s0').exists()}  # true boxes: not for FedAvg-cm
    rows = {}
    for subset, ids in (('109 test scans', None), ('65 held-out scans', clean65())):
        for k, a in SA_ARMS.items():
            r = {}
            for part, cls in (('all structures', None), ('ribs and vertebrae', RIBS_VERTEBRAE)):
                vs = cut(V[k], ids, cls)
                own, hyb, ts3 = (patient(vs, m) for m in ('auto_t0.3', 'hybrid', 'pred3d'))
                r[(part, 'own boxes')] = own.mean()
                r[(part, 'TS boxes for ribs and vertebrae')] = hyb.mean()
                r[(part, 'TS boxes for all')] = ts3.mean()
                if a in DX:
                    pb = patient(cut(DX[a], ids, cls), 'auto_PB')
                    r[(part, 'true boxes')] = pb.mean()
                    for name, x in (('ribs and vertebrae', hyb), ('all', ts3)):
                        _, d, lo, hi, _ = paired(x, own)
                        r[(part, f'% of gap, TS boxes for {name}')] = round(100 * d / (pb - own)[x.index].mean())
            rows[(subset, f'SAM, {k}')] = r
        tsv = cut([ts], ids)
        rows[(subset, 'TotalSegmentator alone')] = {
            ('all structures', 'own boxes'): patient(tsv, 'totalseg').mean(),
            ('ribs and vertebrae', 'own boxes'): patient(cut(tsv, cls=RIBS_VERTEBRAE), 'totalseg').mean()}
    t = pd.DataFrame.from_dict(rows, orient='index')
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    save(t.round(3), 'rv6_sa_localiser')


def ts_levels():
    """S14 (M4): where TotalSegmentator's own masks of the ribs and vertebrae land (phase2_confusion categories), on the
    109 test scans and the 65 held-out ones; FedCLASP's self-prompting put 41.6% of them on a neighbouring level
    (results/phase2_conf/tables/conf2_by_group). The voxel confusion is cached in results/revision/ts_levels/."""
    from fedmed_lora import data
    from phase2_confusion import CATS, classify, confusion
    cache = RV / 'ts_levels' / 'confusion.csv'
    if not cache.exists():
        rows = []
        for f in sorted((ROOT / 'results/phase1/TotalSeg/run/preds').glob('*.nii.gz')):
            sid = f.name[:-len('.nii.gz')]
            lab = data.read_lps(data.label_path(ROOT / 'data/prepared', sid))[0]
            pr = data.read_lps(f)[0]
            assert pr.shape == lab.shape, f'{sid}: {pr.shape} vs {lab.shape}'
            rows += [('totalseg', sid, p, g, v) for p, g, v in zip(*confusion(pr, lab, len(CLASSES)))]
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=['mode', 'subject', 'pred', 'ref', 'voxels']).to_csv(cache, index=False)
    t, _ = classify(pd.read_csv(cache), NAMES)
    t = t[t.ref.isin(RIBS_VERTEBRAE)]
    rows = {}
    for subset, ids in (('109 test scans', None), ('65 held-out scans', clean65())):
        x = t if ids is None else t[t.subject.isin(ids)]
        rows[subset] = {'scans': x.subject.nunique(), 'ribs and vertebrae present': len(x),
                        **(100 * x.category.value_counts(normalize=True)).reindex(CATS, fill_value=0).round(1)}
    save(pd.DataFrame.from_dict(rows, orient='index'), 'rv6b_ts_levels')


def sb_dataset(subject):
    return next((d for d in ('amos', 'kits23', 'pediatric') if subject.startswith(d + '_')), 'totalseg')


def sb_kits():
    """S11b (M2): KiTS23 kidneys in automatic mode, scored against the packaged reference (kidney with its tumour, our
    whole-organ convention) and with the tumour left out of prediction and reference (phase2_confusion.py kits, run by
    the S-B revision kernels); per patient the mean over the sides with a kidney, then per seed."""
    fs = sorted(RV.glob('fedmed-rv-b*/**/kits_no_tumour.csv'))
    if not fs:
        return print('rv7: waiting for the S-B revision kernels')
    k = pd.concat([pd.read_csv(f) for f in fs]).query("mode == 'auto' and ref_voxels > 0").drop_duplicates(['run', 'subject', 'side'])
    print('rv7 check: share of the raw tumour inside the packaged kidney labels, min', round(k.tumour_in_ref.min(), 4))
    a_s = k.run.str.rsplit('_s', n=1, expand=True)
    k = k.assign(arm=a_s[0].map(SB_ARMS), seed=a_s[1].astype(int), tumour_as_kidney=100 * k.tumour_as_kidney)
    cols = {'dice': 'Dice, kidney with tumour', 'dice_no_tumour': 'Dice, tumour left out',
            'tumour_as_kidney': 'tumour predicted as kidney (%)'}
    per = k.groupby(['arm', 'seed', 'subject'])[list(cols)].mean()
    by_seed = per.groupby(['arm', 'seed']).mean()
    t = pd.DataFrame({cols[c]: by_seed[c].groupby('arm').agg(lambda s, c=c: fmt(list(s), 1 if c == 'tumour_as_kidney' else 3))
                      for c in cols})
    t.insert(0, 'seeds', per.reset_index().groupby('arm').seed.nunique())
    t.insert(1, 'KiTS23 test scans', per.reset_index().groupby('arm').subject.nunique())
    seeds_avg = per.groupby(['arm', 'subject']).mean()
    for c in ('dice', 'dice_no_tumour'):
        if {'FedAvg', 'FedCLASP'} <= set(seeds_avg.index.get_level_values('arm')):
            _, d, lo, hi, _ = paired(seeds_avg.loc['FedAvg'][c], seeds_avg.loc['FedCLASP'][c])
            t.loc['FedAvg − FedCLASP', cols[c]] = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]'
    print('rv7: tumour share of the reference kidney, median %', round(100 * k.tumour_share.median(), 1))
    save(t.reindex([a for a in ('Local', 'Centralised', 'FedAvg', 'FedCLASP', 'FedAvg − FedCLASP') if a in t.index]),
         'rv7_sb_kits')


def sb_taxonomy():
    """S12 (M2): where S-B automatic masks land (phase2_confusion categories over the structures present in a test scan;
    'background' is outside every structure the scan's dataset labels), per arm and dataset, seeds pooled; false alarms
    per scan: structures the scan's dataset labels that are absent from it but predicted."""
    from phase2_confusion import CATS, classify
    fs = sorted(RV.glob('fedmed-rv-b*/**/SB_*__SB_*.csv'))
    if not fs:
        return print('rv8: waiting for the S-B revision kernels')
    names = [n for n, _ in sorted(CLASSES.items(), key=lambda kv: kv[1])]
    labelled = resolve_label_sets(str(ROOT / 'configs/label_sets/sb.yaml'), ['totalseg', 'amos', 'kits23', 'pediatric'], names)
    T, F, seen = [], [], set()
    for f in fs:
        run = f.stem.split('__')[1]
        arm, seed = run.rsplit('_s', 1)
        if arm not in SB_ARMS or run in seen:
            continue
        seen.add(run)
        df = pd.read_csv(f)
        t, _ = classify(df, NAMES)
        T.append(t.assign(arm=SB_ARMS[arm], seed=int(seed), dataset=t.subject.map(sb_dataset)))
        pred, pres = (df[df[c] > 0].groupby('subject')[c].agg(set) for c in ('pred', 'ref'))
        F += [dict(arm=SB_ARMS[arm], dataset=sb_dataset(s), false_alarms=len(
            (pred.get(s, set()) & set(labelled[sb_dataset(s)])) - pres.get(s, set()))) for s in df.subject.unique()]
    T, F = pd.concat(T), pd.DataFrame(F)
    pct = lambda x: (100 * x.category.value_counts(normalize=True)).reindex(CATS, fill_value=0).round(1)  # noqa: E731
    rows = {}
    for arm in ('Local', 'Centralised', 'FedAvg', 'FedCLASP'):
        for ds in ('all', 'totalseg', 'amos', 'pediatric', 'kits23'):
            x = T[(T.arm == arm) & ((T.dataset == ds) | (ds == 'all'))]
            fa = F[(F.arm == arm) & ((F.dataset == ds) | (ds == 'all'))]
            if len(x):
                rows[(arm, ds)] = {'seeds': x.seed.nunique(), 'structures present': len(x) // x.seed.nunique(), **pct(x),
                                   'false alarms per scan': round(fa.false_alarms.mean(), 2)}
    t = pd.DataFrame.from_dict(rows, orient='index').rename(columns={'background': 'outside the labelled structures'})
    save(t.rename_axis(['arm', 'dataset']), 'rv8_sb_taxonomy')


def labelled_runs(results, arm, label_sets):
    """An arm's metrics_volume per seed (as far as evaluated), with `labelled` under the given label-set file."""
    names = [n for n, _ in sorted(CLASSES.items(), key=lambda kv: kv[1])]
    out = []
    for s in SEEDS:
        v = load(results, f'{arm}_s{s}')['volumes']
        if v is not None:
            out.append(annotate(v, resolve_label_sets(str(ROOT / label_sets), sorted(set(v.site)), names), {}))
    return out


def p2_compute():
    """rv9, M7: under P2 (every structure annotated at one site), FedAvg given FedCLASP's compute (*_fedavg_cm_p2) against
    FedCLASP, next to the P2 comparisons of Table S4; automatic Dice per patient, seeds averaged; S-A on its 109 test
    scans, S-B on all 339 (results/phase2_sbfull_p2, sb_fetch.py --build); each scenario its own Holm family."""
    blocks = (('S-A', ROOT / 'results/phase1', 'configs/label_sets/sa_p2.yaml', 'elsewhere',
               [('FedCLASP', 'FedAvg'), ('FedCLASP', 'FedAvg-cm-P2')]),
              ('S-B', ROOT / 'results/phase2_sbfull_p2', 'configs/label_sets/sb_p2.yaml', 'hidden',
               [('FedCLASP', 'FedAvg'), ('FedCLASP-nrw', 'FedAvg'), ('FedCLASP', 'FedAvg-cm-P2')]))
    arm = {'FedCLASP': 'fedclasp_p2', 'FedCLASP-nrw': 'fedclasp_norw_p2', 'FedAvg': 'fedavg_p2', 'FedAvg-cm-P2': 'fedavg_cm_p2'}
    out = []
    for scen, R, ls, hidden, pairs in blocks:
        pre = scen.replace('-', '')
        V = {k: labelled_runs(R, f'{pre}_{arm[k]}', ls) for k in {x for p in pairs for x in p}}
        if len(V['FedAvg-cm-P2']) < len(SEEDS):
            print(f'rv9: {scen} FedAvg-cm-P2 has {len(V["FedAvg-cm-P2"])} of {len(SEEDS)} seeds evaluated')
            continue
        rows = {}
        for part, where in (('all', {}), (hidden, {'labelled': 'not annotated'})):
            P = {k: patient(v, 'auto', **where) for k, v in V.items()}
            rows[(scen, part, 'FedAvg-cm-P2 Dice')] = dict(n=len(P['FedAvg-cm-P2']), difference=P['FedAvg-cm-P2'].mean())
            for x, y in pairs:
                n, d, lo, hi, p = paired(P[x], P[y])
                rows[(scen, part, f'{x} − {y}')] = dict(n=n, difference=d, lo=lo, hi=hi, p=p)
        t = pd.DataFrame.from_dict(rows, orient='index')
        tested = t.p.notna()
        t.loc[tested, 'p Holm'] = holm(t.loc[tested, 'p'].to_numpy())
        out.append(t)
    if out:
        t = pd.concat(out)
        t.index = pd.MultiIndex.from_tuples(t.index, names=['scenario', 'structures', 'comparison'])
        save(t.round({'difference': 4, 'lo': 4, 'hi': 4}), 'rv9_p2_compute')


def training_settings():
    """rv10, S9b (M6): FedCLASP retrained with one setting changed (default: teacher threshold 0.9, distillation weight
    0.5, gamma 1), automatic Dice per patient against FedCLASP's main runs and against FedAvg (and compute-matched FedAvg
    on S-A); S-B on all 339 test scans (results/phase2_sbfull). Holm over the changed settings, per scenario."""
    blocks = (('S-A', ROOT / 'results/phase1', 'SA', {'teacher threshold 0.7': 'conf07', 'distillation weight 0.25': 'kd025',
                                                      'distillation weight 1.0': 'kd1', 'γ = 0.5': 'g05'}),
              ('S-B', ROOT / 'results/phase2_sbfull', 'SB', {'γ = 0.5': 'g05'}))
    out = []
    for scen, R, pre, settings in blocks:
        ref = {k: runs(R, f'{pre}_{a}') for k, a in (('FedCLASP', 'fedclasp'), ('FedAvg', 'fedavg'), ('FedAvg-cm', 'fedavg_cm'))}
        rows = {(scen, 'FedCLASP (default)'): {'Dice': fmt([patient([v], 'auto').mean() for v in ref['FedCLASP']], 3)}}
        for name, suffix in settings.items():
            vs = runs(R, f'{pre}_fedclasp_{suffix}')
            if len(vs) < len(SEEDS):
                print(f'rv10: {scen} {name} has {len(vs)} of {len(SEEDS)} seeds evaluated')
                continue
            P = patient(vs, 'auto')
            r = {'Dice': fmt([patient([v], 'auto').mean() for v in vs], 3)}
            for other, w in ref.items():
                if w:
                    n, d, lo, hi, p = paired(P, patient(w, 'auto'))
                    r[f'− {other}'] = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]'
                    if other == 'FedCLASP':
                        r['p'] = p
            rows[(scen, name)] = r
        t = pd.DataFrame.from_dict(rows, orient='index')
        if 'p' in t and t.p.notna().any():
            tested = t.p.notna()
            t.loc[tested, 'p Holm'] = holm(t.loc[tested, 'p'].to_numpy())
        out.append(t)
    t = pd.concat(out)
    if len(t) > 2:  # more than the two default rows
        save(t.rename_axis(['scenario', 'setting']), 'rv10_training_settings')


if __name__ == '__main__':
    only = sys.argv[1:]  # table functions to run (default: all)
    for fn in (sa_sites, communication, sb_seeds, sb_structures, ts_levels, sa_thresholds, sa_localiser, sb_kits,
               sb_taxonomy, p2_compute, training_settings):
        if not only or fn.__name__ in only:
            fn()
