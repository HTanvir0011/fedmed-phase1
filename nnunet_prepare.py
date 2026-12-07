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
nnU-Net holds a whole scan's 118-class logits in host RAM, which a T4 session cannot for the largest test CTs (up to
67M voxels), so a CT above MAX_VOXELS is predicted in parts along its longest axis that overlap by MARGIN voxels on
each side of a cut, and every part supplies only its own share (as TotalSegmentator splits large CTs, with a wider
margin: half nnU-Net's largest patch edge, so each kept voxel can sit in the middle of a tile).
Every nnU-Net command runs with ITK's permissive NIfTI reader, which 209 TotalSegmentator scans need.
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

DATASET = 'Dataset501_TotalSegV3'
PLANNER, PLANS, TRAINER = 'nnUNetPlannerResEncM', 'nnUNetResEncUNetMPlans', 'nnUNetTrainer_FedMed'
# predict: scans of 35.7M and 45.5M voxels were killed (out of RAM) while the scan before was still being exported;
# 20M keeps two in flight at 40M, below the 46-50M that passed
MAX_VOXELS = 20_000_000
MARGIN = 64  # half the largest edge of nnU-Net's patch (112, 112, 128)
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
FED_TRAINER = 'nnUNetTrainer_FedPartial'
FED_TRAINER_SRC = '''import json
import os
import time
from copy import deepcopy

import numpy as np
import torch
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from torch import autocast
from torch._dynamo import OptimizedModule
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_FedMed import nnUNetTrainer_FedMed
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context

from fedmed_lora.partial3d import Averager, condist_kl, lookup, marginal_logits  # PYTHONPATH: the project code


class SiteLoader(nnUNetDataLoader):
    """nnU-Net's loader; its foreground oversampling centres patches only on the classes the site annotates."""
    allowed = None

    def get_bbox(self, data_shape, force_fg, class_locations, overwrite_class=None, verbose=False):
        if force_fg and class_locations is not None:
            class_locations = {k: v for k, v in class_locations.items() if isinstance(k, tuple) or k in self.allowed}
        return super().get_bbox(data_shape, force_fg, class_locations, overwrite_class, verbose)


class nnUNetTrainer_FedPartial(nnUNetTrainer_FedMed):
    """Federated nnU-Net with partial labels (FedAvg simulated in one process): each round (one nnU-Net epoch), every
    site trains local_steps iterations from the global model on its own scans and only its own classes (marginal loss;
    ConDistFL's distillation with distill > 0), then the weights are averaged with the sites' sample weights. A fresh
    SGD (nnU-Net's: momentum 0.99, Nesterov) per site and round at the poly-schedule learning rate of the round.
    Segmentations are resampled nearest-neighbour in the augmentation (nnU-Net's DA5 choice), as one-hot linear
    interpolation of 118 classes made Kaggle's 4 CPUs the bottleneck. Settings: the JSON file in FEDMED_FED."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        with open(os.environ['FEDMED_FED'], encoding='utf-8') as fh:
            self.fed = json.load(fh)
        self.sites = sorted(self.fed['label_sets'])
        self.local_steps, self.distill = int(self.fed['local_steps']), float(self.fed.get('distill', 0))
        self.num_epochs = int(self.fed['rounds'])
        self.num_iterations_per_epoch = self.local_steps * len(self.sites)
        self.num_val_iterations_per_epoch = 10  # nnU-Net's 50 x 118-class pseudo Dice: only for the curves here
        np.random.seed(self.fed['seed'])
        torch.manual_seed(self.fed['seed'])

    def initialize(self):
        super().initialize()
        c, dev = self.label_manager.num_segmentation_heads, self.device
        keep = {s: sorted(self.fed['label_sets'][s]) for s in self.sites}
        self.keep = {s: torch.tensor(keep[s], device=dev) for s in self.sites}
        self.lut = {s: lookup(self.keep[s], c, dev) for s in self.sites}
        self.cond = {s: torch.tensor([0] + sorted(set(range(1, c)) - set(keep[s])), device=dev) for s in self.sites}
        self.dc_ce = DC_and_CE_loss({'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5, 'do_bg': False,
                                     'ddp': False}, {}, weight_ce=1, weight_dice=1, ignore_label=None,
                                    dice_class=MemoryEfficientSoftDiceLoss)
        w = np.array([1 / 2 ** i for i in range(len(self._get_deep_supervision_scales()))])
        w[-1] = 0  # nnU-Net's deep-supervision weights: the lowest output unused, normalised to sum 1
        self.ds_w = (w / w.sum()).tolist()
        self.site, self.teacher = self.sites[0], None

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch = self.configuration_manager.patch_size
        scales = self._get_deep_supervision_scales()
        rotation, dummy_2d, initial_patch, mirror = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        kw = dict(is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
                  regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
                  ignore_label=self.label_manager.ignore_label)
        tr = self.get_training_transforms(patch, rotation, scales, mirror, dummy_2d,
                                          use_mask_for_norm=self.configuration_manager.use_mask_for_norm, **kw)
        for t in tr.transforms:
            if isinstance(t, SpatialTransform):
                t.mode_seg = 'nearest'
        val = self.get_validation_transforms(scales, **kw)
        tr_keys, val_keys = self.do_split()
        n = get_allowed_n_proc_DA()
        wrap = lambda dl, procs, cached: (NonDetMultiThreadedAugmenter(
            data_loader=dl, transform=None, num_processes=procs, num_cached=cached, seeds=None,
            pin_memory=self.device.type == 'cuda', wait_time=0.002) if n else SingleThreadedAugmenter(dl, None))
        ds = lambda keys: self.dataset_class(self.preprocessed_dataset_folder, keys,
                                             folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
        self.loaders = {}
        for s in self.sites:  # one loader per site: only the training site's workers run, the others wait full
            dl = SiteLoader(ds([k for k in tr_keys if self.fed['site_of'][k] == s]), self.batch_size, initial_patch,
                            patch, self.label_manager, oversample_foreground_percent=self.oversample_foreground_percent,
                            sampling_probabilities=None, pad_sides=None, transforms=tr,
                            probabilistic_oversampling=self.probabilistic_oversampling)
            dl.allowed = set(self.fed['label_sets'][s])
            self.loaders[s] = wrap(dl, n, max(6, n // 2))
        dl_val = nnUNetDataLoader(ds(val_keys), self.batch_size, patch, patch, self.label_manager,
                                  oversample_foreground_percent=self.oversample_foreground_percent,
                                  sampling_probabilities=None, pad_sides=None, transforms=val,
                                  probabilistic_oversampling=self.probabilistic_oversampling)
        mt_val = wrap(dl_val, max(1, n // 2), max(3, n // 4))
        for g in [*self.loaders.values(), mt_val]:
            _ = next(g)
        return self.loaders[self.sites[0]], mt_val

    def module(self):
        return self.network._orig_mod if isinstance(self.network, OptimizedModule) else self.network

    def train_step(self, batch: dict) -> dict:
        s, t0 = self.site, time.time()
        data = batch['data'].to(self.device, non_blocking=True)
        target = [t.to(self.device, non_blocking=True) for t in batch['target']]
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            out = self.network(data)
            l = sum(w * self.dc_ce(marginal_logits(o, self.keep[s]), self.lut[s][t.long()])
                    for w, o, t in zip(self.ds_w, out, target) if w)
            if self.teacher is not None and len(self.cond[s]) > 1:
                with torch.no_grad():
                    tout = self.teacher(data)[0][:, self.cond[s]]  # only the classes it teaches: GPU memory
                l = l + self.distill * condist_kl(out[0], tout, self.lut[s][target[0].long()] == 0, self.cond[s])
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        out = {'loss': l.detach().cpu().numpy()}  # on the CPU: the GPU work is finished here
        self.step_s += time.time() - t0
        return out

    def run_training(self):
        self.on_train_start()
        for epoch in range(self.current_epoch, self.num_epochs):  # one epoch = one federated round
            self.on_epoch_start()
            self.on_train_epoch_start()  # the poly learning rate of this round, on self.optimizer
            lr, t0 = self.optimizer.param_groups[0]['lr'], time.time()
            g = {k: v.detach().to('cpu', copy=True) for k, v in self.module().state_dict().items()}  # CPU: GPU memory
            if self.distill > 0 and epoch >= 1:  # the global model teaches from round 2 (round 1's is untrained)
                if self.teacher is None:
                    self.teacher = deepcopy(self.module()).eval()
                self.teacher.load_state_dict(g)
            avg, outputs, main = Averager(), [], self.optimizer
            for s in self.sites:
                self.module().load_state_dict(g)
                self.site = s
                self.optimizer = torch.optim.SGD(self.network.parameters(), lr, weight_decay=self.weight_decay,
                                                 momentum=0.99, nesterov=True)
                outputs += [self.train_step(next(self.loaders[s])) for _ in range(self.local_steps)]
                avg.add(self.module().state_dict(), self.fed['weights'][s])
            self.optimizer = main
            self.module().load_state_dict(avg.result())
            del avg, g
            self.print_to_log_file(f'round {epoch}: {len(self.sites)} sites x {self.local_steps} steps in '
                                   f'{time.time() - t0:.0f} s')
            self.on_train_epoch_end(outputs)
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()  # 26 Nov speed test: the 118-class pseudo Dice ran out of memory after round 1
            with torch.no_grad():
                self.on_validation_epoch_start()
                val = [self.validation_step(next(self.dataloader_val)) for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(val)
            self.on_epoch_end()
        self.on_train_end()

    def on_train_end(self):
        super().on_train_end()  # finishes the first site's loader (dataloader_train) and the validation loader
        for g in self.loaders.values():
            if g is not self.dataloader_train and isinstance(g, NonDetMultiThreadedAugmenter):
                g._finish()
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
    here = str(Path(__file__).resolve().parent)  # nnUNetTrainer_FedPartial imports fedmed_lora from the project code
    return {**os.environ, 'nnUNet_raw': str(Path(base) / 'raw'), 'nnUNet_preprocessed': str(Path(base) / 'preprocessed'),
            'nnUNet_results': str(results or Path(base) / 'results'), 'ITK_NIFTI_SFORM_PERMISSIVE': '1',
            'nnUNet_n_proc_DA': os.environ.get('nnUNet_n_proc_DA', str(max(1, (os.cpu_count() or 4) - 1))),
            'PYTHONPATH': os.pathsep.join(x for x in (here, os.environ.get('PYTHONPATH')) if x)}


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


def until_retried(cmd, environ, deadline, tries=3):
    """until() for one nnU-Net command, started again when it fails other than at the deadline: the kernel's OOM killer
    took SA3D_fedavg_s0's prediction (exit -9) on 29 Nov while the other run trained on the same machine, and
    --continue_prediction resumes where it stopped."""
    for k in range(1, tries + 1):
        p = subprocess.Popen(cmd, env=environ, start_new_session=os.name != 'nt')
        try:
            return until([p], deadline)
        except SystemExit as e:
            if e.code == 3 or k == tries:  # 3: the deadline
                raise
            print(f'{e.code}; starting it again ({k + 1} of {tries})', flush=True)
        if os.name != 'nt':
            try:
                os.killpg(p.pid, signal.SIGKILL)  # its worker processes outlive a killed parent and hold host RAM
            except ProcessLookupError:
                pass


def fold_dir(results, trainer=TRAINER):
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


def pieces(n, other, max_voxels=MAX_VOXELS, margin=MARGIN):
    """Fewest overlapping parts of an axis of n voxels (`other` voxels per slice) with at most max_voxels each:
    [(start, stop, keep_from, keep_to)]; a part is predicted on [start, stop) and supplies [keep_from, keep_to)."""
    for k in range(1, n + 1):
        cuts = [i * n // k for i in range(k + 1)]
        parts = [(max(0, a - margin), min(n, b + margin), a, b) for a, b in zip(cuts, cuts[1:])]
        if max(b - a for a, b, _, _ in parts) * other <= max_voxels:
            return parts
    raise SystemExit(f'{n} x {other} voxels do not split into parts of {max_voxels}')


def split_inputs(images, whole, parts, out, max_voxels=MAX_VOXELS, margin=MARGIN):
    """Link the test CTs of `images` that fit into `whole` and write each larger one into `parts` as <id>_pKK_0000.nii.gz
    (see pieces), leaving out scans finished in `out` and parts finished in out/parts. Returns {id: (axis, pieces)} of
    the split scans (axis in ITK order x, y, z)."""
    import SimpleITK as sitk
    os.environ['ITK_NIFTI_SFORM_PERMISSIVE'] = '1'
    plan = {}
    for f in sorted(Path(images).glob('*_0000.nii.gz')):
        sid = f.name[:-len('_0000.nii.gz')]
        if (Path(out) / f'{sid}.nii.gz').exists():
            continue
        r = sitk.ImageFileReader()
        r.SetFileName(str(f))
        r.ReadImageInformation()
        size = r.GetSize()
        if math.prod(size) <= max_voxels:
            link(f.resolve(), Path(whole) / f.name)
            continue
        axis = size.index(max(size))
        plan[sid] = axis, pieces(size[axis], math.prod(size) // size[axis], max_voxels, margin)
        todo = [k for k in range(len(plan[sid][1])) if not (Path(out) / 'parts' / f'{sid}_p{k:02d}.nii.gz').exists()]
        img = sitk.ReadImage(str(f)) if todo else None
        for k in todo:
            box = [slice(None)] * 3
            box[axis] = slice(*plan[sid][1][k][:2])
            sitk.WriteImage(img[tuple(box)], str(Path(parts) / f'{sid}_p{k:02d}_0000.nii.gz'))
    return plan


def stitch(plan, images, out):
    """Join the part predictions (out/parts) of every split scan whose parts are all finished into out/<id>.nii.gz."""
    import numpy as np
    import SimpleITK as sitk
    os.environ['ITK_NIFTI_SFORM_PERMISSIVE'] = '1'
    for sid, (axis, parts) in plan.items():
        files = [Path(out) / 'parts' / f'{sid}_p{k:02d}.nii.gz' for k in range(len(parts))]
        if not all(f.exists() for f in files):
            continue
        r = sitk.ImageFileReader()
        r.SetFileName(str(Path(images) / f'{sid}_0000.nii.gz'))
        r.ReadImageInformation()
        seg, ax = np.zeros(r.GetSize()[::-1], np.uint8), 2 - axis  # numpy order z, y, x
        try:
            for f, (start, stop, a, b) in zip(files, parts):
                part = sitk.GetArrayFromImage(sitk.ReadImage(str(f)))
                want = list(seg.shape)
                want[ax] = stop - start
                if list(part.shape) != want:
                    raise SystemExit(f'{f.name}: shape {part.shape}, expected {want}')
                src, dst = [slice(None)] * 3, [slice(None)] * 3
                src[ax], dst[ax] = slice(a - start, b - start), slice(a, b)
                seg[tuple(dst)] = part[tuple(src)]
        except RuntimeError as e:  # a part cut off at a session deadline: predicted again on the next call
            print(f'{f.name} unreadable ({str(e).splitlines()[0][:100]}); removed', flush=True)
            f.unlink()
            continue
        img = sitk.GetImageFromArray(seg)
        img.SetOrigin(r.GetOrigin())
        img.SetSpacing(r.GetSpacing())
        img.SetDirection(r.GetDirection())
        sitk.WriteImage(img, str(Path(out) / f'{sid}.tmp.nii.gz'), True)
        os.replace(Path(out) / f'{sid}.tmp.nii.gz', Path(out) / f'{sid}.nii.gz')
        for f in files:
            f.unlink()
        print(f'{sid}: {len(parts)} parts joined', flush=True)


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
    ap.add_argument('--trainer', default=TRAINER, help='predict: the trainer whose fold_0 holds the model')
    ap.add_argument('--label-sets', help='train: federated partial labels (nnUNetTrainer_FedPartial) with this label-set '
                                         'file; --prepared gives the sites and their FedAvg weights')
    ap.add_argument('--distill', type=float, default=0.0, help='train: ConDistFL weight (0 = marginal loss only)')
    ap.add_argument('--rounds', type=int, default=250, help='train: federated rounds (nnU-Net epochs)')
    ap.add_argument('--local-steps', type=int, default=80, help='train: iterations per site and round')
    ap.add_argument('--seed', type=int, default=0)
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
        for name, src in ((TRAINER, TRAINER_SRC), (FED_TRAINER, FED_TRAINER_SRC)):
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
            extra = {'FEDMED_FED': str(cfg), 'nnUNet_n_proc_DA': os.environ.get('nnUNet_n_proc_DA', '2'),
                     'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}  # fragmentation: 4.6 GB reserved, unused
        import torch
        gpus = max(1, torch.cuda.device_count())
        cmd = [exe('nnUNetv2_train'), '501', '3d_fullres', '0', '-p', PLANS, '-tr', trainer, '-num_gpus', str(gpus)]
        if (fold / 'checkpoint_latest.pth').exists():
            cmd.append('--c')
        print('$', ' '.join(cmd), flush=True)
        p = subprocess.Popen(cmd, env={**env(a.work, a.results), **extra}, start_new_session=os.name != 'nt')
        until([p], a.deadline)
        print('training finished' if (fold / 'checkpoint_final.pth').exists() else 'training stopped early', flush=True)
    else:  # predict
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        images = Path(a.work) / 'raw' / DATASET / 'imagesTs'
        lock = predict_lock(a.deadline)  # noqa: F841 (held until the process ends)
        whole, parts = Path(a.work) / 'predict_whole', Path(a.work) / 'predict_parts'  # free again under the lock
        for d in (whole, parts):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        plan = split_inputs(images, whole, parts, out)
        print(f'{len(list(whole.iterdir()))} scans to predict whole, {len(plan)} in {len(list(parts.iterdir()))} parts',
              flush=True)
        # one process at a time: two (one per GPU) ran out of host RAM on 17 Nov; finished scans and parts are kept, so a
        # cut session continues (--continue_prediction)
        for src, dst in ((whole, out), (parts, out / 'parts')):
            if any(src.iterdir()):
                cmd = [exe('nnUNetv2_predict'), '-i', str(src), '-o', str(dst), '-d', '501', '-c', '3d_fullres', '-p', PLANS,
                       '-tr', a.trainer, '-f', '0', '-chk', 'checkpoint_final.pth', '--continue_prediction', '-npp', '1',
                       '-nps', '1']
                print('$', ' '.join(cmd), flush=True)
                gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]  # this run's GPU, or the first
                until_retried(cmd, {**env(a.work, a.results), 'CUDA_VISIBLE_DEVICES': gpu}, a.deadline)
        stitch(plan, images, out)
        print(f'{len(list(out.glob("*.nii.gz")))} predictions in {out}', flush=True)


if __name__ == '__main__':
    main()
