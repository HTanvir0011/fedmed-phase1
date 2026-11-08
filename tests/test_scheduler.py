"""Scheduler: sessions sized to the GPU quota, where nnU-Net runs, and restoring a state carried over from another account."""
import io
import json
import shutil
import tarfile
import time
from pathlib import Path

import pandas as pd
import pytest

import kaggle_notebook as kn

H, NOW, WEEK = 3600, 1_800_000_000.0, 7 * 86400


def acc(*spans, **kw):
    return dict(next=1, running=None, cooldown=0, gpu_log=[list(s) for s in spans], **kw)


def test_session_hours_keep_every_7_day_window_under_the_quota():
    assert kn.session_hours(acc(), NOW) == 12.0
    assert kn.session_hours(acc((NOW - 24 * H, NOW)), NOW) == 5.5  # 30 h - 0.5 h margin - 24 h used
    assert kn.session_hours(acc((NOW - 28.5 * H, NOW)), NOW) == 0.0  # 1 h left: no session
    # 20 of the last 7 days' hours fall out of the window while the session runs: a full session fits, not 9.5 h
    assert kn.session_hours(acc((NOW - WEEK - 5 * H, NOW - WEEK + 20 * H)), NOW) == 12.0


def state(home):
    st = {'accounts': {u: acc(nnunet_ready=u != 'C') for u in 'ABC'},
          'exps': {e: dict(account=None, kernel=None, status='pending', errors=0, sessions=0) for e in kn.EXPS}}
    st['exps']['nnUNet'].update(account=home, kernel='fedmed-s002', kernel_user=home, status='active')
    return st


def test_nnunet_continues_at_home_and_moves_only_when_home_cannot_run_it(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)  # no pulled status.json: every next stage is short
    st = state('A')
    assert kn.pick(st, 'A', now=NOW) == {'nnUNet': 0}
    assert 'nnUNet' not in kn.pick(st, 'B', now=NOW)  # A is free with quota left: no move
    assert kn.pick(st, 'B', now=NOW, users={'B', 'C'}) == {'nnUNet': 0}  # A is not scheduled any more
    st['accounts']['A']['gpu_log'] = [[NOW - 29 * H, NOW]]  # A is out of quota
    assert kn.pick(st, 'B', now=NOW) == {'nnUNet': 0}
    assert 'nnUNet' not in kn.pick(st, 'C', now=NOW)  # C does not hold nnU-Net's preprocessed data
    assert 'nnUNet' not in kn.pick(st, 'B', hours=2.5, now=NOW)  # too short a session
    st['exps']['nnUNet']['carry_failed'] = NOW - 600
    assert 'nnUNet' not in kn.pick(st, 'B', now=NOW)  # a failed carry-over waits 2 hours
    st['exps']['nnUNet']['carry_failed'] = 0
    st['accounts']['A']['running'] = dict(kernel='fedmed-s003', exps=['nnUNet'], pushed=NOW)
    assert 'nnUNet' not in kn.pick(st, 'B', now=NOW)  # already running


def test_short_sessions_skip_experiments_that_wait_for_a_full_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    st = state('A')
    st['exps']['E3_dual_s0'].update(account='B', status='active')
    (tmp_path / 'E3_dual_s0').mkdir()
    (tmp_path / 'E3_dual_s0' / 'status.json').write_text(json.dumps({'trained': True, 'evaluated': False}))
    assert kn.pick(st, 'B', now=NOW)['E3_dual_s0'] == 0
    assert 'E3_dual_s0' not in kn.pick(st, 'B', hours=5.0, now=NOW)  # its evaluation needs 5 h + 1.1 h


def test_a_session_that_ended_in_an_error_has_its_state_carried_over(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)

    def kg(token, *args, **kw):  # the session's output: E3's status.json, written by that session, and the session log
        if args[:2] == ('kernels', 'output'):
            out = Path(args[args.index('-p') + 1])
            (out / 'results' / 'E3_dual_s0').mkdir(parents=True)
            (out / 'results' / 'E3_dual_s0' / 'status.json').write_text(json.dumps({'sessions': ['fedmed-s004'], 'done': False}))
            (out / 'fedmed-s004.log').write_text('[]')
        return ''
    monkeypatch.setattr(kn, 'kg', kg)
    st = state('A')
    for status, carry in (('ERROR', True), ('COMPLETE', False)):
        monkeypatch.setattr(kn, 'status', lambda *a, s=status: s)
        st['accounts']['B']['running'] = dict(kernel='fedmed-s004', exps=['E3_dual_s0'], pushed=time.time() - H)
        kn.finish_session(st, 'B', 'token')
        x = st['exps']['E3_dual_s0']
        assert (x['kernel'], x['kernel_user'], x['carry'], x['status']) == ('fedmed-s004', 'B', carry, 'active')
    assert len(st['accounts']['B']['gpu_log']) == 2
    st['accounts']['B']['running'] = dict(kernel='fedmed-s004', exps=['E3_dual_s0'], pushed=time.time() - 3 * 86400, hours=12.0)
    kn.finish_session(st, 'B', 'token')  # finished 3 days late (scheduler down): the ledger keeps the session's length
    a, b = st['accounts']['B']['gpu_log'][-1]
    assert b - a == pytest.approx(12.5 * H)

    monkeypatch.setattr(kn, 'kg', lambda token, *args, **kw: '')  # the download breaks off: nothing arrives
    st['accounts']['B']['running'] = dict(kernel='fedmed-s005', exps=['E3_dual_s0'], pushed=time.time() - H, hours=12.0)
    before = json.loads(json.dumps(st))
    assert not kn.guarded(st, kn.finish_session, 'B', 'token')  # retried next round, not counted as lost work
    assert st == before


def test_start_session_carries_states_that_cannot_be_attached(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    monkeypatch.chdir(tmp_path)  # write_job writes kaggle_jobs/ here
    carried = []
    monkeypatch.setattr(kn, 'kg', lambda token, *args, **kw: 'Kernel version 1 successfully pushed.')
    monkeypatch.setattr(kn, 'carry_state', lambda items, toks, user, token: carried.append(items))
    meta = lambda slug: json.loads((tmp_path / 'kaggle_jobs' / 'B' / slug / 'kernel-metadata.json').read_text())
    st, toks = state('A'), {'A': 'a', 'B': 'b'}
    st['accounts']['A']['gpu_log'] = [[time.time() - 29 * H, time.time()]]  # A is out of quota: nnU-Net moves to B
    st['exps']['E3_dual_s0'].update(account='B', status='active', kernel='fedmed-s004', kernel_user='B', carry=True)
    assert kn.start_session(st, 'B', 'b', toks) and carried == [[('nnUNet', 'A', 'fedmed-s002')]]
    assert 'B/fedmed-state' in meta('fedmed-s001')['dataset_sources']
    st['accounts']['B']['running'] = None  # next session: nnU-Net runs elsewhere, E3 (its last session failed) is carried over
    st['accounts']['C']['running'] = dict(kernel='fedmed-s009', exps=['nnUNet'], pushed=time.time())
    assert kn.start_session(st, 'B', 'b', toks) and carried[-1] == [('E3_dual_s0', 'B', 'fedmed-s004')]
    assert 'B/fedmed-state' in meta('fedmed-s002')['dataset_sources'] and 'B/fedmed-s004' not in meta('fedmed-s002')['kernel_sources']

    def fails(*a):
        raise RuntimeError('upload failed')
    monkeypatch.setattr(kn, 'carry_state', fails)
    st['accounts']['B']['running'] = None
    assert kn.start_session(st, 'B', 'b', toks)  # E3 waits; the session runs other experiments, with no copy attached
    assert 'E3_dual_s0' not in st['accounts']['B']['running']['exps'] and st['exps']['E3_dual_s0']['carry_failed']
    assert 'B/fedmed-state' not in meta('fedmed-s003')['dataset_sources']


def test_only_one_scheduler_runs_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    first = kn.single_scheduler()
    with pytest.raises(SystemExit, match='already running'):
        kn.single_scheduler()
    first.close()


def test_tokens_come_from_the_token_file_text_or_user_token_pairs(monkeypatch):
    monkeypatch.delenv('FEDMED_ACCOUNTS_FILE', raising=False)
    monkeypatch.setattr(kn, 'whoami', lambda t: {'KGAT_a1': 'alice', 'KGAT_b2': 'bob'}[t])
    monkeypatch.setenv('FEDMED_ACCOUNTS', 'ac_1: KGAT_a1\nac_2: KGAT_b2\n')  # the token file's text, as a GitHub secret
    assert kn.accounts() == {'alice': 'KGAT_a1', 'bob': 'KGAT_b2'}
    monkeypatch.setenv('FEDMED_ACCOUNTS', 'alice=KGAT_a1;bob=KGAT_b2')
    assert kn.accounts() == {'alice': 'KGAT_a1', 'bob': 'KGAT_b2'}


def test_a_failing_scheduler_step_is_undone_and_logged(capsys):
    st = state('A')

    def step(st, user):
        st['accounts'][user]['next'] = 99
        raise KeyError('boom')
    kn.guarded(st, step, 'B')
    assert st['accounts']['B']['next'] == 1 and 'step' in capsys.readouterr().out


def restore(tmp_path, exps):
    """Run the notebook's restore cell on tmp_path/input; returns its table of restored states."""
    cells = [t for kind, t in kn.CELLS if kind == 'code']
    env_cell, cell = next(t for t in cells if 'def find' in t), next(t for t in cells if 'def previous' in t)
    work = tmp_path / 'working'
    ns = dict(INPUT=tmp_path / 'input', WORK=work, EXPS=exps, RES={e: work / 'results' / e for e in exps},
              splits={'test': ['s1', 's2']}, pd=pd, json=json, shutil=shutil, tarfile=tarfile, Path=Path)
    for e in exps:
        for sub in ('run', 'eval', 'tables', 'figures', 'logs'):
            (ns['RES'][e] / sub).mkdir(parents=True, exist_ok=True)
    exec(env_cell[env_cell.index('def find'):env_cell.index('\n\n\nCODE =')], ns)
    exec(cell, ns)
    return ns['rows']


def write_tar(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, 'w') as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))


def test_restore_cell_unpacks_a_carried_over_state_and_checks_its_origin(tmp_path):
    fold = 'results/nnUNet/run/nnunet_results/fold_0'  # shorter than nnU-Net's: Windows paths stop at 260 characters
    write_tar(tmp_path / 'input/datasets/B/fedmed-state/nnUNet.state',
              {'results/nnUNet/status.json': json.dumps({'sessions': ['fedmed-s001', 'fedmed-s002']}),
               'results/nnUNet/carried_from.txt': 'A/fedmed-s002', f'{fold}/checkpoint_latest.pth': 'weights',
               'results/nnUNet/logs/train.log': 'Epoch 85\nEpoch 86\n'})
    e3 = tmp_path / 'input/notebooks/B/fedmed-s004/results/E3_dual_s0'
    (e3 / 'run').mkdir(parents=True)
    (e3 / 'status.json').write_text(json.dumps({'sessions': ['fedmed-s004']}))
    exps = {'nnUNet': dict(kind='nnunet', expect='A/fedmed-s002'), 'E3_dual_s0': dict(kind='train', expect='fedmed-s004')}
    rows = restore(tmp_path, exps)
    assert Path(rows['nnUNet']['restored from']) == Path('datasets/B/fedmed-state') and rows['nnUNet']['steps'] == '86'
    assert (tmp_path / 'working' / fold / 'checkpoint_latest.pth').read_text() == 'weights'
    assert Path(rows['E3_dual_s0']['restored from']) == Path('notebooks/B/fedmed-s004')
    shutil.rmtree(tmp_path / 'working')
    with pytest.raises(AssertionError, match='is from A/fedmed-s002, not A/fedmed-s003'):  # an older version of the dataset
        restore(tmp_path, {'nnUNet': dict(kind='nnunet', expect='A/fedmed-s003')})
