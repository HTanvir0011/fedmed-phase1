from pathlib import Path

p = Path('kaggle_notebook.py')
s = p.read_text(encoding='utf-8')
FOLD = "'nnUNetTrainer_FedMed__nnUNetResEncUNetMPlans__3d_fullres'"
rep = [
# _add: the nnU-Net trainer of a run
("""def _add(name, title, short, question, kind='train', mode='central', sets=(), evaluate=True, after=(), account=None,
         phase=1, eval_args=(), eval_hours=None, min_hours=0.0, data=None, hold=False):""",
 """def _add(name, title, short, question, kind='train', mode='central', sets=(), evaluate=True, after=(), account=None,
         phase=1, eval_args=(), eval_hours=None, min_hours=0.0, data=None, hold=False, trainer=None):"""),
("""    joined with TotalSegmentator (see fetch_sb.py). hold: enters the scheduler state held, to start once reviewed.\"\"\"
    EXPS[name] = dict(title=title, short=short, question=question, kind=kind, mode=mode, set=list(sets),
                      eval=evaluate, after=list(after), account=account, phase=phase, eval_args=list(eval_args),
                      eval_hours=eval_hours, min_hours=min_hours, data=data, hold=hold)""",
 """    joined with TotalSegmentator (see fetch_sb.py); data='nnunet': only accounts holding nnU-Net's preprocessed data.
    hold: enters the scheduler state held, to start once reviewed. trainer: a kind='nnunet' run's nnU-Net trainer (sets
    = its nnunet_prepare.py train options; one GPU, unlike the Phase 1 nnU-Net, which takes both).\"\"\"
    EXPS[name] = dict(title=title, short=short, question=question, kind=kind, mode=mode, set=list(sets),
                      eval=evaluate, after=list(after), account=account, phase=phase, eval_args=list(eval_args),
                      eval_hours=eval_hours, min_hours=min_hours, data=data, hold=hold, trainer=trainer)"""),
# the 3D federated runs
("""SB_RUNS = Path('configs') / 'phase2_sb_runs.yaml'  # scenario S-B1: real federation of four CT datasets
_sb = """,
 """_main3d = [f'{a}_s{s}' for s in _plan.get('seeds', []) for a in _plan.get('arms3d', {})]
for _name in _main3d:  # 3D federated baselines: nnU-Net under protocol P1, scored like the Phase 1 nnU-Net
    _arm, _seed = _plan['arms3d'][_name.rsplit('_s', 1)[0]], _name.rsplit('_s', 1)[1]
    _add(_name, f'Phase 2 S-A 3D baseline: {_name}', _name.replace('_', ' '),
         'Federated 3D baseline (nnU-Net, partial labels P1), scenario S-A, test scans', kind='nnunet',
         sets=[*_arm, '--rounds', str(_plan['rounds3d']), '--local-steps', str(_plan['local_steps3d']), '--seed', _seed],
         phase=2, data='nnunet', min_hours=3.0, trainer='nnUNetTrainer_FedPartial')
SB_RUNS = Path('configs') / 'phase2_sb_runs.yaml'  # scenario S-B1: real federation of four CT datasets
_sb = """),
("""            *_sb.get('pilots', {}), *_sb_main,  # only the S-B hosts can run these: there they come before S-A's main runs
            *_main]""",
 """            *_sb.get('pilots', {}), *_sb_main,  # only the S-B hosts can run these: there they come before S-A's main runs
            *_main, *_main3d]"""),
# notebook: the fold of the run's own trainer, its options, one GPU
("""    fold = RES[e] / 'run' / 'nnunet_results' / 'Dataset501_TotalSegV3' / """ + FOLD + """ / 'fold_0'""",
 """    fold = (RES[e] / 'run' / 'nnunet_results' / 'Dataset501_TotalSegV3' /
            f"{EXPS[e].get('trainer') or 'nnUNetTrainer_FedMed'}__nnUNetResEncUNetMPlans__3d_fullres" / 'fold_0')"""),
("""    if x['kind'] == 'nnunet':
        table[e] = 'nnunetv2==2.8.1, ResEnc-M preset, 3d_fullres, fold 0 = our train / val split, 1,000 epochs'""",
 """    if x['kind'] == 'nnunet':
        table[e] = ('nnunetv2==2.8.1, ResEnc-M preset, 3d_fullres, fold 0 = our train / val split, ' +
                    (f"{x['trainer']}: {' '.join(x['set'])}" if x.get('trainer') else '1,000 epochs'))"""),
("""        return [sys.executable, 'nnunet_prepare.py', 'train', *nn]""",
 """        return [sys.executable, 'nnunet_prepare.py', 'train', *nn, *x['set'], '--prepared', str(PREP)]"""),
("""        return [sys.executable, 'nnunet_prepare.py', 'predict', *nn, '--out', str(RES[e] / 'run' / 'preds')]""",
 """        return [sys.executable, 'nnunet_prepare.py', 'predict', *nn, '--out', str(RES[e] / 'run' / 'preds'),
                '--trainer', x.get('trainer') or 'nnUNetTrainer_FedMed']"""),
("""            gpu_list = ','.join(map(str, range(n_gpu))) if x['kind'] == 'nnunet' else str(g % n_gpu)  # nnU-Net: every GPU""",
 """            # the Phase 1 nnU-Net takes every GPU; the federated ones (a trainer named) one each
            gpu_list = ','.join(map(str, range(n_gpu))) if x['kind'] == 'nnunet' and not x.get('trainer') else str(g % n_gpu)"""),
("""                          if EXPS[e]['phase'] == 2 else {}), **({'sb': True} if EXPS[e]['data'] == 'sb' else {}))""",
 """                          if EXPS[e]['phase'] == 2 else {}), **({'sb': True} if EXPS[e]['data'] == 'sb' else {}),
                       **({'trainer': EXPS[e]['trainer']} if EXPS[e]['trainer'] else {}))"""),
("""                        if EXPS[e]['kind'] == 'train' else {'totalseg': 'TotalSegmentator 2.18.0',
                                                             'nnunet': 'nnU-Net v2.8.1 ResEnc-M, 1,000 epochs'}[EXPS[e]['kind']])""",
 """                        if EXPS[e]['kind'] == 'train' else f"`nnunet_prepare.py train {' '.join(x['set'])}`"
                        if EXPS[e]['trainer'] else {'totalseg': 'TotalSegmentator 2.18.0',
                                                    'nnunet': 'nnU-Net v2.8.1 ResEnc-M, 1,000 epochs'}[EXPS[e]['kind']])"""),
# pick: data='nnunet' needs the account's nnU-Net data
("""    has_data = lambda e: EXPS[e]['data'] != 'sb' or sb_ready(st, user, token)  # asked last: only where e may run""",
 """    has_data = lambda e: {'sb': sb_ready, 'nnunet': nn_ready}.get(EXPS[e]['data'], lambda *_: True)(st, user, token)"""),
]
for a, b in rep:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
p.write_text(s, encoding='utf-8')
print('ok')
