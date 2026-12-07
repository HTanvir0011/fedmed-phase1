"""phase2_summary: per-patient Dice, the annotated / not-annotated split, paired tests with Holm correction and
experiments that are not finished yet, on tiny synthetic metrics_volume tables."""
import json
import warnings

import numpy as np
import pandas as pd
import pytest

import phase2_summary as P

COLS = ['mode', 'subject', 'site', 'class_id', 'structure', 'gt_voxels', 'pred_voxels', 'dice', 'nsd']


def vol(*rows):
    return pd.DataFrame(rows, columns=COLS)


SEED0 = vol(('auto', 'p1', 'J', 1, 'liver', 10, 10, 1.0, 1.0),
            ('auto', 'p1', 'J', 2, 'spleen', 10, 0, 0.0, 0.0),        # missed
            ('auto', 'p1', 'J', 3, 'aorta', 10, 8, 0.5, 0.6),
            ('auto', 'p1', 'J', 4, 'brain', 0, 7, 0.0, np.nan),       # false positive: never averaged
            ('auto', 'p2', 'other', 1, 'liver', 10, 9, 1.0, 1.0),
            ('oracle', 'p1', 'J', 1, 'liver', 10, 10, 0.2, 0.2))


def test_patient_dice_is_the_macro_mean_over_present_structures_then_averaged_over_seeds():
    p = P.patient([SEED0], 'auto')
    assert p.to_dict() == pytest.approx({'p1': 0.5, 'p2': 1.0})  # (1 + 0 + 0.5) / 3, not pooled over structures
    assert p.mean() == pytest.approx(0.75)
    seed1 = SEED0.assign(dice=SEED0.dice.where(SEED0.subject != 'p1', 1.0))
    assert P.patient([SEED0, seed1], 'auto').to_dict() == pytest.approx({'p1': 0.75, 'p2': 1.0})
    assert P.patient([SEED0], 'auto', 'nsd')['p1'] == pytest.approx(1.6 / 3)
    assert P.patient([SEED0], 'oracle').to_dict() == pytest.approx({'p1': 0.2})
    assert P.patient([SEED0], 'auto', site='other').to_dict() == pytest.approx({'p2': 1.0})


def test_false_positive_and_missed_structures_are_counted_per_scan():
    fp, missed = P.errors(SEED0)
    assert fp.to_dict() == {'p1': 1, 'p2': 0} and missed.to_dict() == {'p1': 1, 'p2': 0}


def test_structures_split_by_whether_the_scans_own_site_annotates_them():
    label_sets = {'J': {1, 3}, 'other': {2, 3}, 'unknown': {1}}
    v = P.annotate(SEED0, label_sets, {1: 'abdomen', 2: 'abdomen', 3: 'thoracic_vessels'})
    assert list(v.labelled) == ['annotated', 'not annotated', 'annotated', '', 'not annotated', 'annotated']
    assert list(v.group.iloc[:3]) == ['abdomen', 'abdomen', 'thoracic_vessels'] and pd.isna(v.group.iloc[3])
    assert P.patient([v], 'auto', labelled='annotated').to_dict() == pytest.approx({'p1': 0.75})
    assert P.patient([v], 'auto', labelled='not annotated').to_dict() == pytest.approx({'p1': 0.0, 'p2': 1.0})


def test_annotation_gap_compares_each_structure_with_itself_across_sites():
    # J annotates 1 and 3, other annotates 2 and 3: structures 1 and 2 have a gap, 3 (annotated at both) has none
    v = P.annotate(vol(('auto', 'p1', 'J', 1, 'liver', 10, 9, 0.8, 0.8), ('auto', 'p1', 'J', 2, 'aorta', 10, 9, 0.3, 0.3),
                       ('auto', 'p1', 'J', 3, 'heart', 10, 9, 0.9, 0.9), ('auto', 'p2', 'J', 1, 'liver', 10, 9, 0.6, 0.6),
                       ('auto', 'p2', 'J', 2, 'aorta', 10, 9, 0.5, 0.5), ('auto', 'p3', 'other', 1, 'liver', 10, 9, 0.5, 0.5),
                       ('auto', 'p3', 'other', 2, 'aorta', 10, 9, 0.9, 0.9), ('auto', 'p3', 'other', 3, 'heart', 10, 9, 0.7, 0.7),
                       ('auto', 'p3', 'other', 2, 'aorta', 0, 9, 0.0, np.nan)),  # a false positive: never averaged
                   {'J': {1, 3}, 'other': {2, 3}}, {})
    assert P.gap([v], 'auto').to_dict() == pytest.approx({1: 0.7 - 0.5, 2: 0.9 - 0.4})  # patients averaged within a side
    seed1 = v.assign(dice=np.where((v.subject == 'p3') & (v.class_id == 1), 0.7, v.dice))
    assert P.gap([v, seed1], 'auto').to_dict() == pytest.approx({1: 0.7 - 0.6, 2: 0.5})
    cells = P.patient([v, seed1], 'auto', by=['site', 'class_id'], labelled='not annotated')
    assert cells.to_dict() == pytest.approx({('J', 2): 0.4, ('other', 1): 0.6})  # patients, then seeds averaged


def test_unannotated_structures_are_compared_per_patient_and_patients_without_them_drop_out():
    rows = [r for i in range(8) for r in (('oracle', f'p{i}', 'J', 1, 'liver', 10, 9, 0.9, 0.9),  # annotated at J
                                          ('oracle', f'p{i}', 'J', 2, 'aorta', 10, 9, 0.5 + i / 100, 0.5))]
    rows.append(('oracle', 'p8', 'other', 2, 'aorta', 10, 9, 0.9, 0.9))  # p8: nothing unannotated at its site
    ref = P.annotate(vol(*rows), {'J': {1}, 'other': {2}}, {})
    other = ref.assign(dice=ref.dice - np.where(ref.labelled == 'not annotated', ref.subject.str[1:].astype(int) / 100 + 0.01, 0))
    a = P.patient([ref, ref.assign(dice=ref.dice + 0.02)], 'oracle', labelled='not annotated')  # two seeds, averaged
    assert 'p8' not in a.index and a['p3'] == pytest.approx(0.54)
    row = P.versus(a, {'SA_fedavg': P.patient([other], 'oracle', labelled='not annotated')}).loc['SA_fedclasp − SA_fedavg']
    assert row['patients'] == 8 and row['mean Δ Dice'] == pytest.approx(0.055)  # 0.01 (seed shift) + mean of 0.01..0.08
    assert row['p (Wilcoxon)'] == pytest.approx(2 / 2 ** 8) and row['other Dice'] == pytest.approx(0.49)


def test_missed_volume_rate_and_false_positives_per_scan_for_a_group_of_structures():
    rate, missed, fp = P.group_errors(SEED0, {1, 2})
    assert (rate, missed, fp) == pytest.approx((1 / 3, 1 / 2, 0.0))  # per scan over both scans, not only those with rows
    rate, missed, fp = P.group_errors(SEED0, {4})
    assert np.isnan(rate) and (missed, fp) == pytest.approx((0.0, 0.5))


def test_reference_against_every_other_run_is_holm_corrected_within_the_table():
    ref = pd.Series(np.linspace(0.5, 0.9, 8), index=[f'u{i}' for i in range(8)])
    t = P.versus(ref, {'A': ref - np.arange(1, 9) / 100, 'B': (ref + [0.01, -0.02, 0.03, -0.04, 0.05, -0.06, 0.07, 0])[:7]},
                 'cells', 'SA_fedclasp_pilot')
    a, b = t.loc['SA_fedclasp_pilot − A'], t.loc['SA_fedclasp_pilot − B']
    assert (a['cells'], b['cells']) == (8, 7) and a['mean Δ Dice'] == pytest.approx(0.045)
    assert (a['reference Dice'], a['other Dice'], b['reference Dice']) == pytest.approx((0.7, 0.655, ref[:7].mean()))
    assert a['p (Wilcoxon)'] == pytest.approx(2 / 2 ** 8) and a['p (Holm)'] == pytest.approx(2 * 2 / 2 ** 8)
    np.testing.assert_allclose(t['p (Holm)'], P.holm(t['p (Wilcoxon)']))


def test_paired_comparison_and_holm_correction():
    idx = [f'p{i}' for i in range(8)]
    b = pd.Series(np.linspace(0.5, 0.9, 8), index=idx)
    a = (b + np.arange(1, 9) / 100).rename(index={'p7': 'other'})  # p7 is not in both: left out
    n, diff, lo, hi, p = P.paired(a, b)
    assert n == 7 and diff == pytest.approx(0.04) and 0.01 < lo < diff < hi < 0.07
    assert P.paired(a, b)[2:4] == (lo, hi)  # bootstrap from a fixed seed
    assert p == pytest.approx(2 / 2 ** 7)  # exact two-sided Wilcoxon p, all 7 differences positive
    assert all(np.isnan(x) for x in P.paired(a.iloc[:5], b)[1:])  # fewer than 6 common patients: no estimate
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # identical runs (e.g. both predict nothing): no p, and no scipy warning
        assert P.paired(b, b)[1:4] == (0.0, 0.0, 0.0) and np.isnan(P.paired(b, b)[4])
    np.testing.assert_allclose(P.holm([0.01, 0.04, 0.03, np.nan]), [0.03, 0.06, 0.06, np.nan])


def test_experiments_not_finished_are_listed_but_left_out_of_the_tables(tmp_path):
    done, running = tmp_path / 'SA_fedavg_s0', tmp_path / 'SA_fedavg_s1'
    for d in (done / 'eval', done / 'run', running):
        d.mkdir(parents=True)
    (done / 'status.json').write_text(json.dumps({'done': True, 'steps': 100, 'best validation Dice': 0.8}))
    (done / 'run' / 'config.json').write_text(json.dumps({'federated': {'label_sets': 'configs/label_sets/sa_p1.yaml'}}))
    (done / 'eval' / 'summary.json').write_text(json.dumps({'split': 'test', 'modes': {}}))
    SEED0.to_csv(done / 'eval' / 'metrics_volume.csv', index=False, na_rep='nan')
    (running / 'status.json').write_text(json.dumps({'done': False, 'steps': 50}))
    arms = {'SA_fedavg': ['SA_fedavg_s0', 'SA_fedavg_s1', 'SA_fedavg_s2'], 'SA_fedclasp': ['SA_fedclasp_s0']}
    R = {e: P.load(tmp_path, e) for es in arms.values() for e in es}
    assert R['SA_fedavg_s0']['volumes'].nsd.isna().sum() == 1 and R['SA_fedavg_s1']['volumes'] is None
    assert P.finished(R, arms) == {'SA_fedavg': ['SA_fedavg_s0']}
    t = P.inputs(R, dict.fromkeys(R, 'main'))
    assert list(t.status) == ['done', 'not finished', 'not started', 'not started']
    assert list(t.evaluated) == ['test, 2 scans', '', '', ''] and t.loc['SA_fedavg_s0', 'label sets'] == 'sa_p1'
    cells = P.table({'SA_fedavg': [R['SA_fedavg_s0']['volumes']]}, {'auto Dice': ('auto', 'dice', {})})
    assert cells.loc['SA_fedavg', 'auto Dice'] == pytest.approx([0.75]) and P.fmt([0.7, 0.8, np.nan]) == '0.7500 ± 0.0707'
