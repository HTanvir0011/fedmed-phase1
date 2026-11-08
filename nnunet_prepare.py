"""Our own nnU-Net reference (nnU-Net v2.8.1, ResEnc-M preset, 3d_fullres, 1,000 epochs) on exactly our training split.

    python nnunet_prepare.py plan --root <CT folder> --prepared data/prepared --out /kaggle/working/nnunet
    python nnunet_prepare.py preprocess --part 0 --parts 6 --root ... --prepared ... --out /kaggle/working/nnunet
    python nnunet_prepare.py assemble --inputs /kaggle/input --root ... --prepared ... --work /tmp/nnunet
    python nnunet_prepare.py train --work /tmp/nnunet --results <run>/nnunet_results --deadline <unix time>
    python nnunet_prepare.py predict --work /tmp/nnunet --results <run>/nnunet_results --out <run>/preds --deadline ...

`plan` (CPU kernel) builds the raw dataset (Dataset501_TotalSegV3: training + validation scans in imagesTr/labelsTr,
as links to the CTs and to our merged label maps), extracts nnU-Net's fingerprint, plans ResEnc-M and writes
splits_final.json so that fold 0 is exactly our training / validation split. The preprocessed data (~63 GB) exceed one
Kaggle output (20 GB), so `preprocess` (one CPU kernel per part) handles every `parts`-th scan. In a GPU session,
`assemble` links the parts back into one preprocessed folder, links the test CTs as imagesTs and installs the trainer
below; `train` runs nnU-Net on every GPU and stops at the deadline (exit code 3), resuming next time from
checkpoint_latest; `predict` writes <id>.nii.gz label maps (our class ids) for the test scans, skipping finished ones.
Every nnU-Net command runs with ITK's permissive NIfTI reader, which 209 TotalSegmentator scans need.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

DATASET = 'Dataset501_TotalSegV3'
PLANNER, PLANS, TRAINER = 'nnUNetPlannerResEncM', 'nnUNetResEncUNetMPlans', 'nnUNetTrainer_FedMed'
TRAINER_SRC = '''import os
import time
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_FedMed(nnUNetTrainer):
    """nnU-Net's standard training (1,000 epochs) that saves checkpoint_latest after every epoch, so a Kaggle session
    stopped at its deadline loses at most one epoch, and skips nnU-Net's own validation of fold 0 (the test split is
    scored with evaluate.py instead, like every other model). Each epoch also logs the time its training steps took:
    the rest of the epoch's training phase is spent waiting for augmented batches from the CPU workers."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.save_every = 1

    def save_checkpoint(self, filename: str) -> None:
        super().save_checkpoint(filename + '.tmp')  # then rename: a stop while writing never leaves a broken checkpoint
        if self.local_rank == 0 and os.path.isfile(filename + '.tmp'):
            os.replace(filename + '.tmp', filename)

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.step_s, self.epoch_t0 = 0.0, time.time()

    def train_step(self, batch: dict) -> dict:
        t = time.time()
        out = super().train_step(batch)  # returns the loss on the CPU, so the GPU work is finished here
        self.step_s += time.time() - t
        return out

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        self.print_to_log_file(f'train steps {self.step_s:.0f} s of {time.time() - self.epoch_t0:.0f} s')

    def perform_actual_validation(self, save_probabilities: bool = False):
        self.print_to_log_file('nnU-Net validation skipped: the test split is evaluated with evaluate.py')
'''


def link(src, dst):
    try:
        os.symlink(src, dst)
    except OSError:  # Windows without symlink rights (local tests): copy
        shutil.copy(src, dst)


def raw_dataset(raw, root, prepared, train_ids, test_ids):
    """nnU-Net raw folder: <id>_0000.nii.gz images and <id>.nii.gz labels (ids as in classes.json)."""
    d = Path(raw) / DATASET
    for sub in ('imagesTr', 'labelsTr', 'imagesTs'):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for sid in train_ids:
        link(Path(root) / sid / 'ct.nii.gz', d / 'imagesTr' / f'{sid}_0000.nii.gz')
        lab = Path(prepared) / 'labels' / f'{sid}.nii.gz'
        link(lab if lab.exists() else lab.with_suffix(''), d / 'labelsTr' / f'{sid}.nii.gz')  # Kaggle may unpack it to .nii
    for sid in test_ids:
        if not (d / 'imagesTs' / f'{sid}_0000.nii.gz').exists():
            link(Path(root) / sid / 'ct.nii.gz', d / 'imagesTs' / f'{sid}_0000.nii.gz')
    classes = json.loads((Path(prepared) / 'classes.json').read_text(encoding='utf-8'))
    (d / 'dataset.json').write_text(json.dumps(dict(channel_names={'0': 'CT'}, labels=classes, numTraining=len(train_ids),
                                                    file_ending='.nii.gz', name='TotalSegmentator v3.0.0 (117 classes)'),
                                               indent=1), encoding='utf-8')
    return d


def env(base, results=None):
    return {**os.environ, 'nnUNet_raw': str(Path(base) / 'raw'), 'nnUNet_preprocessed': str(Path(base) / 'preprocessed'),
            'nnUNet_results': str(results or Path(base) / 'results'), 'ITK_NIFTI_SFORM_PERMISSIVE': '1',
            'nnUNet_n_proc_DA': os.environ.get('nnUNet_n_proc_DA', str(max(1, (os.cpu_count() or 4) - 1)))}


def exe(name):
    # nnU-Net's console scripts: next to this Python (a Windows venv's Scripts\), else on PATH (Kaggle)
    here = Path(sys.executable).parent / (name + ('.exe' if os.name == 'nt' else ''))
    return str(here) if here.exists() else shutil.which(name) or name


def run(cmd, base):
    print('$', ' '.join(cmd), flush=True)
    subprocess.run([exe(cmd[0]), *cmd[1:]], env=env(base), check=True)


def until(procs, deadline):
    """Wait for the processes; at the deadline stop them (whole process groups) and exit with code 3."""
    while any(p.poll() is None for p in procs):
        if deadline and time.time() > deadline:
            for p in procs:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM) if os.name != 'nt' else p.terminate()
            print('deadline reached: stopped; run again to continue', flush=True)
            raise SystemExit(3)
        time.sleep(20)
    bad = [p.returncode for p in procs if p.returncode]
    if bad:
        raise SystemExit(f'nnU-Net exited with {bad}')


def fold_dir(results):
    return Path(results) / DATASET / f'{TRAINER}__{PLANS}__3d_fullres' / 'fold_0'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['plan', 'preprocess', 'assemble', 'train', 'predict'])
    ap.add_argument('--root', help='folder with <id>/ct.nii.gz')
    ap.add_argument('--prepared', help='prepare_data.py output (labels/, splits.json, classes.json)')
    ap.add_argument('--out', help='plan / preprocess: output folder; predict: folder for <id>.nii.gz label maps')
    ap.add_argument('--inputs', default='/kaggle/input', help='assemble: where the plan and part kernel outputs are')
    ap.add_argument('--work', default='/tmp/nnunet', help='assemble / train / predict: nnU-Net working folder')
    ap.add_argument('--results', help='train / predict: nnU-Net results folder (kept in the session output)')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--processes', type=int, default=4)
    ap.add_argument('--deadline', type=float, default=0, help='unix time: stop (exit code 3) and continue next session')
    ap.add_argument('--limit', type=int, default=0, help='local tests only: use the first N training and test scans')
    a = ap.parse_args()

    if a.stage in ('plan', 'preprocess', 'assemble'):
        splits = json.loads((Path(a.prepared) / 'splits.json').read_text(encoding='utf-8'))['splits']
        if a.limit:
            splits = dict(train=splits['train'][:a.limit], val=splits['val'][:max(1, a.limit // 5)], test=splits['test'][:2])
        train = splits['train'] + splits['val']
    if a.stage == 'plan':
        out = Path(a.out)
        pre = out / 'preprocessed' / DATASET
        raw_dataset(out / 'raw', a.root, a.prepared, train, [])
        run(['nnUNetv2_extract_fingerprint', '-d', '501', '-np', str(a.processes), '--verify_dataset_integrity'], out)
        run(['nnUNetv2_plan_experiment', '-d', '501', '-pl', PLANNER], out)
        (pre / 'splits_final.json').write_text(json.dumps([dict(train=splits['train'], val=splits['val'])], indent=1),
                                               encoding='utf-8')
        shutil.rmtree(out / 'raw')  # links only
        print('planned:', sorted(p.name for p in pre.iterdir()), flush=True)
    elif a.stage == 'preprocess':
        out = Path(a.out)
        pre = out / 'preprocessed' / DATASET
        plans = next(Path(a.inputs).rglob(f'preprocessed/{DATASET}/{PLANS}.json')).parent
        mine = train[a.part::a.parts]
        raw_dataset(out / 'raw', a.root, a.prepared, mine, [])
        pre.mkdir(parents=True, exist_ok=True)
        for f in plans.glob('*.json'):  # plans, fingerprint, dataset.json, splits
            shutil.copy(f, pre / f.name)
        run(['nnUNetv2_preprocess', '-d', '501', '-plans_name', PLANS, '-c', '3d_fullres', '-np', str(a.processes)], out)
        shutil.rmtree(out / 'raw')
        data = pre / json.loads((pre / f'{PLANS}.json').read_text(encoding='utf-8'))['configurations']['3d_fullres']['data_identifier']
        print(f'part {a.part}/{a.parts}: {len(mine)} scans, {sum(p.stat().st_size for p in data.iterdir()) / 1e9:.1f} GB', flush=True)
    elif a.stage == 'assemble':
        work = Path(a.work)
        pre = work / 'preprocessed' / DATASET
        found = sorted(Path(a.inputs).rglob(f'preprocessed/{DATASET}/{PLANS}.json'))
        plans_dir = found[0].parent
        pre.mkdir(parents=True, exist_ok=True)
        for f in plans_dir.glob('*.json'):
            shutil.copy(f, pre / f.name)
        ident = json.loads((pre / f'{PLANS}.json').read_text(encoding='utf-8'))['configurations']['3d_fullres']['data_identifier']
        n = 0
        for part in found:  # every part kernel holds the json files plus its share of the preprocessed scans
            for sub in (ident, 'gt_segmentations'):
                (pre / sub).mkdir(exist_ok=True)
                for f in (part.parent / sub).glob('*') if (part.parent / sub).exists() else []:
                    if not (pre / sub / f.name).exists():
                        link(f, pre / sub / f.name)
                        n += sub == ident
        cases = {f.name.split('.')[0].removesuffix('_seg') for f in (pre / ident).glob('*.pkl')}
        missing = sorted(set(train) - cases)
        print(f'assembled {len(cases)} preprocessed scans ({n} files) from {len(found)} inputs', flush=True)
        if missing:
            raise SystemExit(f'{len(missing)} training scans are not preprocessed, e.g. {missing[:5]}')
        raw_dataset(work / 'raw', a.root, a.prepared, [], splits['test'])
        import nnunetv2
        dst = Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer' / f'{TRAINER}.py'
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
        until([p], a.deadline)
        print('training finished' if (fold / 'checkpoint_final.pth').exists() else 'training stopped early', flush=True)
    else:  # predict
        import torch
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        gpus = max(1, torch.cuda.device_count())
        procs = []
        for k in range(gpus):  # one part of the test scans per GPU
            cmd = [exe('nnUNetv2_predict'), '-i', str(Path(a.work) / 'raw' / DATASET / 'imagesTs'), '-o', str(out),
                   '-d', '501', '-c', '3d_fullres', '-p', PLANS, '-tr', TRAINER, '-f', '0', '-chk', 'checkpoint_final.pth',
                   '--continue_prediction', '-num_parts', str(gpus), '-part_id', str(k), '-npp', '1', '-nps', '1']
            print('$', ' '.join(cmd), flush=True)
            procs.append(subprocess.Popen(cmd, env={**env(a.work, a.results), 'CUDA_VISIBLE_DEVICES': str(k)},
                                          start_new_session=os.name != 'nt'))
        until(procs, a.deadline)
        print(f'{len(list(out.glob("*.nii.gz")))} predictions in {out}', flush=True)


if __name__ == '__main__':
    main()
