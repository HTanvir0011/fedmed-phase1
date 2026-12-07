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


def test_session_hours_follow_the_hours_kaggle_reports_left():
    full = acc((NOW - 29 * H, NOW))  # our own count: no session
    assert kn.session_hours(dict(full, kaggle_left=30.0), NOW) == 12.0  # Kaggle's week has just reset
    assert kn.session_hours(dict(full, kaggle_left=4.3), NOW) == 3.75  # 4.3 h - 0.5 h margin, in 5-minute steps
    assert kn.session_hours(dict(full, kaggle_left=2.3), NOW) == 0.0  # under 2 h after the margin
    assert kn.session_hours(dict(acc(), kaggle_left=None), NOW) == 12.0  # the quota API failed: our own count


def test_a_used_up_account_is_asked_again_right_at_the_weekly_reset():
    sat = 1_794_614_400.0  # Saturday 2026-11-14 00:00 UTC
    assert time.gmtime(sat).tm_wday == 5 and sat % 86400 == 0
    assert kn.quota_recheck(sat - 10 * 60) == sat  # 10 min before the reset: at the reset, not 20 min after it
    assert kn.quota_recheck(sat - 2 * H) == sat - 1.5 * H  # long before it: in 30 min
    assert kn.quota_recheck(sat + 10 * 60) == sat + 15 * 60  # just after it: every 5 min, Kaggle may be a little late
    assert kn.quota_recheck(sat + 2 * H) == sat + 2.5 * H


def state(home):
    st = {'accounts': {u: acc(nnunet_ready=u != 'C', ready=True) for u in 'ABC'},
          'exps': {e: dict(account=None, kernel=None, status='pending', errors=0, sessions=0) for e in kn.EXPS}}
    st['exps']['nnUNet'].update(account=home, kernel='fedmed-s002', kernel_user=home, status='active')
    return st


def test_a_paused_run_moves_only_when_its_own_account_cannot_continue_it(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)  # no pulled status.json: the next stage is training
    st = state('A')
    for x in st['exps'].values():
        x['status'] = 'done'
    e = 'SA_fedclasp_s0'  # paused at the end of a short session on B
    st['exps'][e].update(status='active', account='B', kernel='fedmed-s009', kernel_user='B', sessions=1)
    for u in 'AB':
        st['accounts'][u].update(code=kn.CODE_VERSION, kaggle_left=20.0)
    assert kn.pick(st, 'A', now=NOW) == {} and kn.pick(st, 'B', now=NOW) == {e: 0}  # B can go on: it stays there
    st['accounts']['B']['kaggle_left'] = 0.4  # B's quota is used up (16 Nov: twelve main runs paused like this)
    assert kn.pick(st, 'A', now=NOW) == {e: 0}  # A takes it over; start_session carries its state from B
    st['accounts']['A']['code'] = 'old'
    assert kn.pick(st, 'A', now=NOW) == {}  # a Phase 2 run moves only to an account holding today's code
    st['accounts']['A']['code'] = kn.CODE_VERSION
    st['accounts']['B'].update(kaggle_left=20.0, running={'kernel': 'fedmed-s010', 'exps': ['E3_dual_s0'], 'pushed': NOW})
    assert kn.pick(st, 'A', now=NOW) == {e: 0}  # B busy with another session: A takes it too
    st['accounts']['B']['running']['exps'] = [e]
    assert kn.pick(st, 'A', now=NOW) == {}  # running already: never twice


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


def test_an_account_kept_for_nnunet_runs_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    st = state('A')
    st['accounts']['A']['running'] = dict(kernel='fedmed-s003', exps=['nnUNet'], pushed=NOW)
    assert kn.pick(st, 'B', now=NOW)  # B runs other experiments while nnU-Net runs in A
    st['accounts']['B']['nnunet_only_until'] = NOW + H
    assert kn.pick(st, 'B', now=NOW) == {}
    st['accounts']['A']['running'] = None
    st['accounts']['A']['gpu_log'] = [[NOW - 29 * H, NOW]]  # A is out of quota: nnU-Net moves to B
    assert kn.pick(st, 'B', now=NOW) == {'nnUNet': 0}
    assert kn.pick(st, 'B', now=NOW + 2 * H) == {'nnUNet': 0} and kn.pick(st, 'C', now=NOW)  # C is not kept


def test_phase2_runs_only_where_todays_code_is(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    pilots = [e for e in kn.PRIORITY if kn.EXPS[e]['phase'] == 2 and 'pilot' in e]
    assert pilots and all('--split' in kn.EXPS[e]['eval_args'] and 'val' in kn.EXPS[e]['eval_args'] for e in pilots)
    st = state('A')
    for e, x in st['exps'].items():
        if kn.EXPS[e]['phase'] == 1:
            x['status'] = 'done'
    st['exps']['E3_dual_s0'].update(status='active', account='B')  # B still runs a Phase 1 experiment
    assert kn.pick(st, 'A', now=NOW) == {} and kn.needs_code(st, 'A', NOW)  # A is idle but holds old code
    assert kn.pick(st, 'B', now=NOW) == {'E3_dual_s0': 0}  # old code: B's free GPU cannot take Phase 2 ...
    assert kn.needs_code(st, 'B', NOW)  # ... so B gets today's code first, its Phase 1 run continues on it
    st['accounts']['B']['code'] = kn.CODE_VERSION
    assert kn.pick(st, 'B', now=NOW) == {'E3_dual_s0': 0, pilots[0]: 1}  # both GPUs busy
    st['accounts']['C']['nnunet_only_until'] = NOW + H
    assert not kn.needs_code(st, 'C', NOW)  # C's quota is kept for nnU-Net
    st['accounts']['A']['code'] = kn.CODE_VERSION
    assert set(kn.pick(st, 'A', now=NOW)) == set(pilots[:2]) and not kn.needs_code(st, 'A', NOW)


def test_idle_accounts_get_todays_code_for_a_run_between_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    st = state('A')
    for x in st['exps'].values():
        x['status'] = 'done'
    e = 'SB_fedclasp_s2'  # nothing pending: one Phase 2 run between sessions, its account short of quota
    st['exps'][e].update(status='active', account='B', kernel='fedmed-s011', kernel_user='B', sessions=1)
    assert kn.needs_code(st, 'A', NOW)  # A must hold today's code before it can take e over
    st['accounts']['B']['running'] = dict(kernel='fedmed-s012', exps=[e], pushed=NOW)
    assert not kn.needs_code(st, 'A', NOW)  # e runs again: nothing waits


def test_main_runs_wait_for_the_key_pilots(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    main = [e for e in kn.PRIORITY if kn.EXPS[e]['phase'] == 2 and 'pilot' not in e and kn.EXPS[e]['data'] is None]
    assert len(main) == 75 and main[0] == 'SA_local_s0' and kn.EXPS[main[0]]['after'] == kn._plan['main_after']  # 25 arms x 3 (agent arm 3 Dec, five revision arms 7 Dec)
    assert '--split' not in kn.EXPS[main[0]]['eval_args']  # test scans: the default split
    sets = kn.EXPS[main[0]]['set']  # the final recipe: presence + coarse-mask head with its own class queries
    assert {'model.presence=true', 'model.locate=true', 'model.presence_queries=true', 'train.keep=last',
            'prompt.presence_threshold=0.3'} <= set(sets)
    assert not any(x.startswith('prompt.negatives_per_slice') for x in sets)
    assert set(kn._plan['main_after']) == set(list(kn._plan['pilots6'])[:3])  # the gate: the first three pilots6
    assert kn.EXPS['SA_fedclasp_pilot6']['min_hours'] < 4.5  # 10,000 steps fit an account with ~4.5 h left
    st = state('A')
    for e, x in st['exps'].items():
        if e in kn._plan['main_after']:
            x.update(status='active', account='B')  # the key pilots still run elsewhere
        elif e not in main:
            x['status'] = 'done'
    st['accounts']['A']['code'] = kn.CODE_VERSION
    assert kn.pick(st, 'A', now=NOW) == {}  # nothing may start before the key pilots finished
    for e in kn._plan['main_after']:
        st['exps'][e]['status'] = 'done'
    assert list(kn.pick(st, 'A', now=NOW)) == main[:2]  # now the main runs start, seed 0 first
    st['exps'][main[0]]['hold'] = True  # held by hand until the pilots are reviewed
    assert list(kn.pick(st, 'A', now=NOW)) == main[1:3]


def test_sb_runs_only_on_hosts_holding_their_data_and_first_there(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    hosts, pilots, sb_main = kn._sb['hosts'], list(kn._sb['pilots']), kn._sb_main
    assert all(kn.EXPS[e]['data'] == 'sb' and kn.EXPS[e]['account'] == hosts for e in pilots + sb_main)
    assert len(sb_main) == 48 and all(kn.EXPS[e]['after'] == pilots and kn.EXPS[e]['hold'] for e in sb_main)  # 16 arms x 3 (agent arm 3 Dec, two revision arms 7 Dec)
    monkeypatch.setattr(kn, 'STATE', tmp_path / 'scheduler.json')
    fresh = kn.load_state()['exps']  # the main runs enter the state held; the S-A main runs (released) do not
    assert fresh[sb_main[0]]['hold'] and not fresh['SA_fedclasp_s0'].get('hold')
    st = state('A')
    for e, x in st['exps'].items():
        x['status'] = 'pending' if kn.EXPS[e]['phase'] == 2 and ('pilot' not in e or e in pilots) else 'done'
    h = hosts[0]
    st['accounts'][h] = acc(ready=True, sb_ready=True)
    for u in ('A', h):
        st['accounts'][u]['code'] = kn.CODE_VERSION
    assert set(kn.pick(st, h, now=NOW)) == set(pilots)  # a host with the packages: the S-B pilots before S-A's runs
    assert not set(kn.pick(st, 'A', now=NOW)) & set(pilots + sb_main)  # never on an account without the data
    st['accounts'][h]['sb_ready'] = False
    assert not set(kn.pick(st, h, now=NOW)) & set(pilots)  # packages not built (yet): S-A work instead
    st['accounts'][h]['sb_ready'] = True
    for e in pilots:
        st['exps'][e]['status'] = 'done'
    assert set(kn.pick(st, h, now=NOW)) & set(sb_main)  # pilots done: the main runs (no hold in this state)
    st['exps'][sb_main[0]]['hold'] = True
    assert sb_main[0] not in kn.pick(st, h, now=NOW)



def test_3d_baselines_run_one_per_gpu_only_where_nnunet_data_is_and_wait_for_release(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    runs = kn._main3d
    assert len(runs) == 6 and all(kn.EXPS[e]['kind'] == 'nnunet' and kn.EXPS[e]['data'] == 'nnunet' and kn.EXPS[e]['hold']
                                  and kn.EXPS[e]['trainer'] == 'nnUNetTrainer_FedPartial' for e in runs)  # 2 arms x 3
    assert '--distill' in kn.EXPS['SA3D_condist_s1']['set'] and kn.EXPS['SA3D_condist_s1']['set'][-2:] == ['--seed', '1']
    st = state('A')
    for e, x in st['exps'].items():
        x['status'] = 'pending' if e in runs else 'done'
        x['hold'] = e in runs
    for u in 'AC':
        st['accounts'][u]['code'] = kn.CODE_VERSION
    assert kn.pick(st, 'A', now=NOW) == {}  # held until released by hand
    for e in runs:
        st['exps'][e]['hold'] = False
    assert kn.pick(st, 'A', now=NOW) == {runs[0]: 0, runs[1]: 1}  # one run per GPU: FedAvg and ConDistFL, seed 0
    assert kn.pick(st, 'C', now=NOW) == {}  # C holds no nnU-Net data
    assert kn.pick(st, 'A', hours=2.5, now=NOW) == {}  # a new run starts only in a session of 3 h or more
    nb = kn.notebook('fedmed-s099', {e: dict(gpu=g, set=kn.EXPS[e]['set'], state='new') for g, e in enumerate(runs[:2])},
                     kn.COMMON_SETS)
    code = '\n'.join(''.join(c['source']) for c in nb['cells'])
    assert "'trainer': 'nnUNetTrainer_FedPartial'" in code and "'--label-sets'" in code
    assert "*x['set'], '--prepared', str(PREP)" in code and "x['kind'] == 'nnunet' and not x.get('trainer')" in code
    monkeypatch.chdir(tmp_path)  # write_job writes kaggle_jobs/ here
    job = kn.write_job('alice', 'fedmed-s001', {runs[0]: dict(gpu=0, set=kn.EXPS[runs[0]]['set'], state='new')}, [])
    assert {f'alice/{k}' for k in kn.NNUNET_KERNELS} <= set(json.loads((job / 'kernel-metadata.json').read_text())['kernel_sources'])


def test_an_sb_session_attaches_the_host_packages_and_trains_on_the_merge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # write_job writes kaggle_jobs/ here
    e = list(kn._sb['pilots'])[0]
    job = kn.write_job('alice', 'fedmed-s001', {e: dict(gpu=0, set=kn.EXPS[e]['set'], state='new', expect=None)}, [])
    meta = json.loads((job / 'kernel-metadata.json').read_text())
    assert {f'alice/{k}' for k in kn.SB_KERNELS} <= set(meta['kernel_sources'])
    code = '\n'.join(''.join(c['source']) for c in json.loads((job / 'notebook.ipynb').read_text())['cells'])
    assert "'sb': True" in code and 'fetch_sb.merge(' in code  # the notebook joins the packages with TotalSegmentator
    assert "data.root={SB_ROOT}" in code and 'SB_ROOT if x.get("sb") else ROOT' in code  # training and evaluation
    plain = kn.write_job('alice', 'fedmed-s002', {'SA_fedclasp_s0': dict(gpu=0, set=[], state='new', expect=None)}, [])
    assert not any('fedmed-sb' in k for k in json.loads((plain / 'kernel-metadata.json').read_text())['kernel_sources'])


def test_a_hung_kaggle_call_times_out_instead_of_stopping_the_scheduler(monkeypatch):
    def hang(cmd, **kw):
        raise kn.subprocess.TimeoutExpired(cmd, kw['timeout'])
    monkeypatch.setattr(kn.subprocess, 'run', hang)
    assert kn.status('t', 'alice', 'fedmed-s001') == 'UNKNOWN'  # asked again next pass
    with pytest.raises(RuntimeError, match='timed out'):
        kn.kg('t', 'kernels', 'push', '-p', '.')


def test_a_pilot_starts_only_in_a_session_long_enough_to_train_and_evaluate_it(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)  # 15 Nov: a 5.7-h session trained two pilots but had no time to evaluate
    st = state('A')  # (then ~3,000 steps/h; pilots5 measured ~4,500 steps/h and 30 validation scans in < 1 h)
    for e, x in st['exps'].items():
        x['status'] = 'pending' if e == 'SA_central_pilot4' else 'done'
    st['accounts']['A']['code'] = kn.CODE_VERSION
    assert kn.pick(st, 'A', hours=4.0, now=NOW) == {}  # 10,000 steps (2.2 h) + start-up + 1.5 h kept for evaluation
    assert list(kn.pick(st, 'A', hours=4.5, now=NOW)) == ['SA_central_pilot4']


def test_a_new_account_gets_sessions_only_once_set_up(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    st = state('A')
    st['accounts']['D'] = acc()  # its token was just added to the token file; setup still copies the CTs
    monkeypatch.setattr(kn, 'status', lambda token, user, slug: 'RUNNING' if slug.startswith('fedmed-ct') else 'COMPLETE')
    monkeypatch.setattr(kn, 'dataset_version', lambda token, user, slug=None: ('ready', 1))
    monkeypatch.setattr(kn, 'kg', lambda *a, **k: pytest.fail('no session may be pushed'))
    assert not kn.start_session(st, 'D', 'd') and st['accounts']['D']['cooldown'] > time.time()
    monkeypatch.setattr(kn, 'status', lambda token, user, slug: 'COMPLETE')
    st['accounts']['D']['kaggle_left'] = 0.0  # ready now (kept); this one has no quota, so still nothing is pushed
    assert not kn.start_session(st, 'D', 'd') and st['accounts']['D']['ready']


def test_a_failed_code_update_never_blocks_phase1(tmp_path, monkeypatch):
    monkeypatch.setattr(kn, 'RESULTS', tmp_path)
    st = state('A')
    for e, x in st['exps'].items():
        if kn.EXPS[e]['phase'] == 1:
            x['status'] = 'done'
    st['exps']['E3_dual_s0'].update(status='active', account='B', kernel='fedmed-s001')
    st['accounts']['B']['kaggle_left'] = 30.0
    monkeypatch.setattr(kn, 'update_code', lambda *a: (_ for _ in ()).throw(RuntimeError('push failed')))
    pushed = []
    monkeypatch.setattr(kn, 'write_job', lambda user, slug, exps, *a, **k: pushed.append(list(exps)) or tmp_path)
    monkeypatch.setattr(kn, 'kg', lambda *a, **k: 'Kernel version 1 successfully pushed')
    assert kn.start_session(st, 'B', 'b', {'A': 'a', 'B': 'b', 'C': 'c'})
    assert pushed == [['E3_dual_s0']]  # the Phase 1 run started anyway; Phase 2 waits for the code


def test_phase2_notebooks_evaluate_on_validation_with_their_own_prompts(tmp_path, monkeypatch):
    import ast

    def payload(e):
        nb = kn.notebook('fedmed-s099', {e: dict(gpu=0, set=kn.EXPS[e]['set'], state='new')}, kn.COMMON_SETS)
        code = '\n'.join(''.join(c['source']) for c in nb['cells'])
        i = code.find('EXPS = {') + len('EXPS = ')
        return ast.literal_eval(code[i:code.find('  # experiment -> GPU', i)])[e]

    pilot = payload([x for x in kn.PRIORITY if kn.EXPS[x]['phase'] == 2][0])
    assert pilot['eval_args'][:2] == ['--prompts', 'auto'] and pilot['eval_hours'] == 4.0
    assert 'eval_args' not in payload('E3_dual_s0')  # Phase 1 notebooks are built exactly as before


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
    for s in ('fedmed-s003', 'fedmed-s004'):  # s003 is attached for another experiment and holds an older E3 state
        e3 = tmp_path / f'input/notebooks/B/{s}/results/E3_dual_s0'
        (e3 / 'run').mkdir(parents=True)
        (e3 / 'status.json').write_text(json.dumps({'sessions': ['fedmed-s003', s][:2 if s == 'fedmed-s004' else 1]}))
    exps = {'nnUNet': dict(kind='nnunet', expect='A/fedmed-s002'), 'E3_dual_s0': dict(kind='train', expect='fedmed-s004')}
    rows = restore(tmp_path, exps)
    assert Path(rows['nnUNet']['restored from']) == Path('datasets/B/fedmed-state') and rows['nnUNet']['steps'] == '86'
    assert (tmp_path / 'working' / fold / 'checkpoint_latest.pth').read_text() == 'weights'
    assert Path(rows['E3_dual_s0']['restored from']) == Path('notebooks/B/fedmed-s004')
    shutil.rmtree(tmp_path / 'working')
    with pytest.raises(AssertionError, match='is from A/fedmed-s002, not A/fedmed-s003'):  # an older version of the dataset
        restore(tmp_path, {'nnUNet': dict(kind='nnunet', expect='A/fedmed-s003')})
