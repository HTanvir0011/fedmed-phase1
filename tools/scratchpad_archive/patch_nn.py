from pathlib import Path

p = Path('nnunet_prepare.py')
s = p.read_text(encoding='utf-8')
rep = [
("""def env(base, results=None):
    return {**os.environ, 'nnUNet_raw': str(Path(base) / 'raw'), 'nnUNet_preprocessed': str(Path(base) / 'preprocessed'),
            'nnUNet_results': str(results or Path(base) / 'results'), 'ITK_NIFTI_SFORM_PERMISSIVE': '1',
            'nnUNet_n_proc_DA': os.environ.get('nnUNet_n_proc_DA', str(max(1, (os.cpu_count() or 4) - 1)))}
""",
"""def env(base, results=None):
    here = str(Path(__file__).resolve().parent)  # nnUNetTrainer_FedPartial imports fedmed_lora from the project code
    return {**os.environ, 'nnUNet_raw': str(Path(base) / 'raw'), 'nnUNet_preprocessed': str(Path(base) / 'preprocessed'),
            'nnUNet_results': str(results or Path(base) / 'results'), 'ITK_NIFTI_SFORM_PERMISSIVE': '1',
            'nnUNet_n_proc_DA': os.environ.get('nnUNet_n_proc_DA', str(max(1, (os.cpu_count() or 4) - 1))),
            'PYTHONPATH': os.pathsep.join(x for x in (here, os.environ.get('PYTHONPATH')) if x)}
"""),
("""def fold_dir(results):
    return Path(results) / DATASET / f'{TRAINER}__{PLANS}__3d_fullres' / 'fold_0'
""",
'''def fold_dir(results, trainer=TRAINER):
    return Path(results) / DATASET / f'{trainer}__{PLANS}__3d_fullres' / 'fold_0'


def fed_config(prepared, label_sets, rounds, local_steps, distill, seed):
    """nnUNetTrainer_FedPartial's settings: the sites and label sets of the 2D runs (train.assign_sites with the default
    config's federated keys, train.resolve_label_sets) and their FedAvg weights (labelled slices per site, as train.py)."""
    import csv
    from collections import Counter
    from fedmed_lora.utils import load_config
    from train import assign_sites, resolve_label_sets
    f = load_config([Path(__file__).parent / 'configs' / 'default.yaml'])['federated']
    with open(Path(prepared) / 'subjects.csv', encoding='utf-8') as fh:
        subjects = {r['id']: r for r in csv.DictReader(fh)}
    site, note = assign_sites(subjects, f['client_key'], f['num_clients'], f['min_test'], seed)
    classes = json.loads((Path(prepared) / 'classes.json').read_text(encoding='utf-8'))
    names = [n for n, _ in sorted(classes.items(), key=lambda kv: kv[1])]
    train = json.loads((Path(prepared) / 'splits.json').read_text(encoding='utf-8'))['splits']['train']
    sites = sorted({site[i] for i in train})
    weights = Counter()
    for i in train:
        weights[site[i]] += int(subjects[i]['labelled_slices'])
    return dict(site_of={i: site[i] for i in train}, label_sets={s: sorted(v) for s, v in
                resolve_label_sets(label_sets, sites, names).items()}, weights=dict(weights), rounds=rounds,
                local_steps=local_steps, distill=distill, seed=seed, sites_note=note, label_set_file=str(label_sets))


def predict_lock(deadline):
    """One nnU-Net prediction per session at a time (two at once ran out of host RAM on 17 Nov); None on Windows."""
    if os.name == 'nt':
        return None
    import fcntl
    fh = open('/tmp/nnunet_predict.lock', 'w')
    while True:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except OSError:
            if deadline and time.time() > deadline:
                print('deadline reached while waiting for the other prediction; run again to continue', flush=True)
                raise SystemExit(3)
            time.sleep(30)
'''),
("""    ap.add_argument('--limit', type=int, default=0, help='local tests only: use the first N training and test scans')
""",
"""    ap.add_argument('--limit', type=int, default=0, help='local tests only: use the first N training and test scans')
    ap.add_argument('--trainer', default=TRAINER, help='predict: the trainer whose fold_0 holds the model')
    ap.add_argument('--label-sets', help='train: federated partial labels (nnUNetTrainer_FedPartial) with this label-set '
                                         'file; --prepared gives the sites and their FedAvg weights')
    ap.add_argument('--distill', type=float, default=0.0, help='train: ConDistFL weight (0 = marginal loss only)')
    ap.add_argument('--rounds', type=int, default=250, help='train: federated rounds (nnU-Net epochs)')
    ap.add_argument('--local-steps', type=int, default=80, help='train: iterations per site and round')
    ap.add_argument('--seed', type=int, default=0)
"""),
("""        dst = Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer' / f'{TRAINER}.py'
        dst.write_text(TRAINER_SRC, encoding='utf-8')
        print('trainer installed:', dst, flush=True)
    elif a.stage == 'train':
        fold = fold_dir(a.results)
        if (fold / 'checkpoint_final.pth').exists():
            print('training already finished', flush=True)
            return
        import torch
        gpus = max(1, torch.cuda.device_count())
        cmd = [exe('nnUNetv2_train'), '501', '3d_fullres', '0', '-p', PLANS, '-tr', TRAINER, '-num_gpus', str(gpus)]
        if (fold / 'checkpoint_latest.pth').exists():
            cmd.append('--c')
        print('$', ' '.join(cmd), flush=True)
        p = subprocess.Popen(cmd, env=env(a.work, a.results), start_new_session=os.name != 'nt')
""",
"""        for name, src in ((TRAINER, TRAINER_SRC), (FED_TRAINER, FED_TRAINER_SRC)):
            dst = Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer' / f'{name}.py'
            dst.write_text(src, encoding='utf-8')
            print('trainer installed:', dst, flush=True)
    elif a.stage == 'train':
        trainer = FED_TRAINER if a.label_sets else TRAINER
        fold, extra = fold_dir(a.results, trainer), {}
        if (fold / 'checkpoint_final.pth').exists():
            print('training already finished', flush=True)
            return
        if a.label_sets:  # the settings travel with the run's results, so every session trains the same federation
            cfg = Path(a.results) / 'fed.json'
            cfg.parent.mkdir(parents=True, exist_ok=True)
            if not cfg.exists():
                cfg.write_text(json.dumps(fed_config(a.prepared, a.label_sets, a.rounds, a.local_steps, a.distill, a.seed),
                                          indent=1), encoding='utf-8')
            # two federated runs share a session (one per GPU) and its 4 CPUs: 2 augmentation workers each
            extra = {'FEDMED_FED': str(cfg), 'nnUNet_n_proc_DA': os.environ.get('nnUNet_n_proc_DA', '2')}
        import torch
        gpus = max(1, torch.cuda.device_count())
        cmd = [exe('nnUNetv2_train'), '501', '3d_fullres', '0', '-p', PLANS, '-tr', trainer, '-num_gpus', str(gpus)]
        if (fold / 'checkpoint_latest.pth').exists():
            cmd.append('--c')
        print('$', ' '.join(cmd), flush=True)
        p = subprocess.Popen(cmd, env={**env(a.work, a.results), **extra}, start_new_session=os.name != 'nt')
"""),
("""        images = Path(a.work) / 'raw' / DATASET / 'imagesTs'
        whole, parts = Path(a.work) / 'predict_whole', Path(a.work) / 'predict_parts'
""",
"""        images = Path(a.work) / 'raw' / DATASET / 'imagesTs'
        lock = predict_lock(a.deadline)  # noqa: F841 (held until the process ends)
        whole, parts = Path(a.work) / 'predict_whole', Path(a.work) / 'predict_parts'  # free again under the lock
"""),
("""                       '-tr', TRAINER, '-f', '0', '-chk', 'checkpoint_final.pth', '--continue_prediction', '-npp', '1',
                       '-nps', '1']
                print('$', ' '.join(cmd), flush=True)
                until([subprocess.Popen(cmd, env={**env(a.work, a.results), 'CUDA_VISIBLE_DEVICES': '0'},
""",
"""                       '-tr', a.trainer, '-f', '0', '-chk', 'checkpoint_final.pth', '--continue_prediction', '-npp', '1',
                       '-nps', '1']
                print('$', ' '.join(cmd), flush=True)
                gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]  # this run's GPU, or the first
                until([subprocess.Popen(cmd, env={**env(a.work, a.results), 'CUDA_VISIBLE_DEVICES': gpu},
"""),
]
for a, b in rep:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
p.write_text(s, encoding='utf-8')
print('ok')
