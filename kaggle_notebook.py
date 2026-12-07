"""Phase 1 on Kaggle, without compromises: every experiment trains to convergence (resuming across 12-hour sessions)
and is evaluated on every test scan; a scheduler spreads the experiments over several Kaggle accounts.

Each session is a notebook in which every section is one cell followed by its output: environment, data, restored
state, configuration, training and evaluation (two GPUs, one queue of experiments each), training curves, results,
figures (7.0 in wide, 300 dpi PNG + PDF) and saved files. Results land in /kaggle/working/results/<experiment>/
(run/, eval/, tables/, figures/, logs/, status.json); the scheduler copies them to results/phase1/<experiment>/.

Every session is sized to its account's GPU quota (the hours Kaggle's quota API reports left this week; if that call
fails, QUOTA_H in every 7-day window, counted from the scheduler's own sessions), so Kaggle never stops one for want of
quota. nnU-Net, the longest chain of sessions, may move between the
accounts that hold its preprocessed data: when its own account is busy or out of quota, the scheduler copies its last
state (through the machine it runs on) into the next account's private dataset `fedmed-state` (~0.8 GB). Kaggle cannot
attach the output of a session that ended in an error either, so such states are carried over the same way. The
scheduler runs on GitHub Actions (.github/workflows/scheduler.yml): one pass every hour, its state committed back.

    set FEDMED_ACCOUNTS_FILE=<file with one 'label: KGAT_...' token per line>   (or FEDMED_ACCOUNTS=user1=token1;...)
    python kaggle_notebook.py setup user2                 # copy data, CT kernels and code into a new account
    python kaggle_notebook.py nnunet-setup user2          # preprocess nnU-Net's data there too (CPU kernels, hours)
    python kaggle_notebook.py run                         # schedule all experiments until every one is done
    python kaggle_notebook.py tick                        # one scheduler pass (GitHub Actions runs this every hour)
    python kaggle_notebook.py build E3_dual_s0 E0_frozen  # write one session notebook (for inspection or a local test)
    python kaggle_notebook.py status                      # what is done, running and waiting
    python kaggle_notebook.py logs                        # the last lines of every running session

Only one scheduler runs per computer (results/phase1/scheduler.lock); `run` appends its output to scheduler.log.

A local test of a session notebook: set NB_INPUT to a folder laid out like /kaggle/input, NB_WORKING to an output
folder, NB_EXTRA to extra config overrides, NB_EVAL_VOLUMES and NB_SESSION_HOURS to small numbers, then execute it.
"""
import argparse
import hashlib
import json
import os
import pprint
import re
import shutil
import subprocess
import sys
import tarfile
import textwrap
import time
import traceback
from pathlib import Path

import yaml

CODE_KERNEL, CT_KERNELS, PREPARED = 'fedmed-code', [f'fedmed-ct-{k}' for k in range(4)], 'fedmed-prepared'
STATE = Path('results') / 'phase1' / 'scheduler.json'
RESULTS = Path('results') / 'phase1'
SEEDS = (0, 1, 2)
MEDSAM = ['model.checkpoint=flaviagiammarino/medsam-vit-base', 'model.revision=a3cb4c518fc3ae8beaf1af0cd3a43867cfa28335',
          'data.pixel_norm=unit', 'data.windows=[[-160,240],[-160,240],[-160,240]]']  # MedSAM's CT preprocessing
FT_LRS = ('1.0e-5', '3.0e-5')  # full fine-tuning: learning rate picked by a 6,000-step pilot on validation Dice

NNUNET_PARTS = 6  # own nnU-Net: preprocessed in parts (CPU kernels) in every account that may run it
NNUNET_KERNELS = ['fedmed-nnunet-plan', *[f'fedmed-nnunet-pre-{k}' for k in range(NNUNET_PARTS)]]
STATE_DATASET = 'fedmed-state'  # private dataset with copies of states a session cannot attach as a kernel output
NN_MIN_H = 3.0  # nnU-Net starts a session only if it can last this long
QUOTA_H = float(os.environ.get('FEDMED_QUOTA_H', '30'))  # Kaggle's GPU hours per account and week (at least 30)
EVAL_HOURS = {'train': 5.0, 'totalseg': 3.0, 'nnunet': 3.0}  # session hours left for an evaluation of every test scan
# A session output or carried state is < 1 GB; on 17 Nov one download stalled for the old 3-h limit (the retry took 8 min)
# while the scheduler, which handles one account at a time, waited. A stall now costs at most this, then a retry.
DOWNLOAD_TIMEOUT = 3600
EXPS = {}  # name -> title, short label, question, kind (train | totalseg | nnunet), mode, overrides, evaluate?, after


def _add(name, title, short, question, kind='train', mode='central', sets=(), evaluate=True, after=(), account=None,
         phase=1, eval_args=(), eval_hours=None, min_hours=0.0, data=None, hold=False, trainer=None):
    """phase 2: runs only on accounts whose code kernel holds the current code (see code_version); eval_args are added
    to its evaluate.py call (later options win), eval_hours replaces EVAL_HOURS for its evaluation. min_hours: start it
    only in a session at least this long (a pilot then trains and is evaluated in one session). account: the one
    account, or a list of accounts, that may run it. data='sb': scenario S-B, on the account's S-B dataset packages
    joined with TotalSegmentator (see fetch_sb.py); data='nnunet': only accounts holding nnU-Net's preprocessed data.
    hold: enters the scheduler state held, to start once reviewed. trainer: a kind='nnunet' run's nnU-Net trainer (sets
    = its nnunet_prepare.py train options; one GPU, unlike the Phase 1 nnU-Net, which takes both)."""
    EXPS[name] = dict(title=title, short=short, question=question, kind=kind, mode=mode, set=list(sets),
                      eval=evaluate, after=list(after), account=account, phase=phase, eval_args=list(eval_args),
                      eval_hours=eval_hours, min_hours=min_hours, data=data, hold=hold, trainer=trainer)


_add('E0_frozen', 'E0 Frozen SAM ViT-B (no adaptation)', 'E0 frozen', 'How well does SAM do without any adaptation?',
     sets=['model.lora=none'])
_add('MedSAM', 'MedSAM ViT-B (no adaptation)', 'MedSAM', 'How well does a medical SAM do without adaptation?',
     sets=['model.lora=none', *MEDSAM])
_add('TotalSeg', 'TotalSegmentator 2.18 (released nnU-Net, task total)', 'TotalSegmentator',
     'Automatic reference: the dataset authors\' nnU-Net, no prompts', kind='totalseg')
_add('nnUNet', 'nnU-Net v2 ResEnc-M (own training on our split)', 'nnU-Net (ours)',
     'Automatic reference trained on exactly our training split (1,000 epochs, both GPUs)', kind='nnunet')
for _s in SEEDS:
    _add(f'E3_dual_s{_s}', f'E3 Dual-LoRA r = 8 (paper method), seed {_s}', f'E3 dual s{_s}',
         'Reproduction: LoRA on attention Q/V and both MLP layers of the frozen SAM encoder', sets=[f'train.seed={_s}'])
    _add(f'E1_attn_s{_s}', f'E1 Attention-LoRA (Q/V) r = 8, seed {_s}', f'E1 attn s{_s}',
         'Is adapting attention (Q, V) alone enough?', sets=['model.lora=attn', f'train.seed={_s}'])
    _add(f'E2_mlp_s{_s}', f'E2 MLP-LoRA (lin1 + lin2) r = 8, seed {_s}', f'E2 MLP s{_s}',
         'Is adapting the MLP layers alone enough?', sets=['model.lora=mlp', f'train.seed={_s}'])
    _add(f'E4_dual_r4_s{_s}', f'E4 Dual-LoRA r = 4, seed {_s}', f'E4 r4 s{_s}', 'Rank sensitivity (4 / 8 / 16)',
         sets=['model.rank=4', 'model.alpha=4', f'train.seed={_s}'])
    _add(f'E4_dual_r16_s{_s}', f'E4 Dual-LoRA r = 16, seed {_s}', f'E4 r16 s{_s}', 'Rank sensitivity (4 / 8 / 16)',
         sets=['model.rank=16', 'model.alpha=16', f'train.seed={_s}'])
    _add(f'S1_fedavg_s{_s}', f'S1 FedAvg Dual-LoRA, seed {_s}', f'FedAvg s{_s}',
         'Federated Dual-LoRA over the 3 institute sites', mode='federated', sets=[f'train.seed={_s}'])
    _add(f'S1_local_s{_s}', f'S1 Local-only Dual-LoRA, seed {_s}', f'Local s{_s}',
         'Every site trains alone (the lower bound federation has to beat)', mode='local', sets=[f'train.seed={_s}'])
for _lr in FT_LRS:
    _add(f'FT_pilot_lr{_lr}', f'SAM full fine-tuning, learning-rate pilot {_lr}', f'FT pilot {_lr}',
         'Which learning rate for full fine-tuning (6,000 steps, validation only)?',
         sets=['model.lora=full', f'train.lr={_lr}', 'train.max_steps=6000'], evaluate=False)
for _s in SEEDS:
    _add(f'FT_full_s{_s}', f'SAM full fine-tuning (encoder + decoder), seed {_s}', f'Full FT s{_s}',
         'Reference: every encoder and decoder weight trained', sets=['model.lora=full', 'train.lr=PILOT', f'train.seed={_s}'],
         after=[f'FT_pilot_lr{_lr}' for _lr in FT_LRS])
PHASE2_RUNS = Path('configs') / 'phase2_sa_runs.yaml'  # Phase 2 (FedCLASP): its pilots, scored on validation scans only
_plan = yaml.safe_load(PHASE2_RUNS.read_text(encoding='utf-8')) if PHASE2_RUNS.exists() else {'pilots': {}}
for _name, _arm in _plan['pilots'].items():
    _add(_name, f'Phase 2 pilot: {_name}', _name.replace('_', ' '), 'FedCLASP pilot, scenario S-A, validation scans only',
         mode=_arm['mode'], sets=[*_plan['common'], *_arm['sets'], 'train.seed=0'], phase=2,
         eval_args=['--prompts', *_plan['eval_prompts'], '--split', 'val', '--max-volumes', '60'], eval_hours=4.0)
_steps = lambda arm: int(next((x.split('=')[1] for x in arm['sets'] if x.startswith('train.max_steps=')), 100000))
for _key, _fixes, _what in (('pilots2', ['common2'], 'negative token prompts'),
                             ('pilots3', ['common2', 'common3'], 'the IoU-token presence head'),
                             ('pilots4', ['common4'], 'the dense presence head'),
                             ('pilots5', ['common5'], 'the presence + coarse-mask head'),
                             ('pilots6', ['common6'], 'the head with its own class queries')):  # the fixed recipes
    for _name, _arm in _plan.get(_key, {}).items():
        # measured on pilots5 (T4): ~4,500 steps/h with or without distillation; 30 validation scans in < 1 h
        _add(_name, f'Phase 2 pilot (fixed recipe): {_name}', _name.replace('_', ' '),
             f'FedCLASP pilot with {_what}, scenario S-A, validation scans only', mode=_arm['mode'],
             sets=[*_plan['common'], *[x for k in _fixes for x in _plan[k]], *_arm['sets'], 'train.seed=0'], phase=2,
             eval_args=['--prompts', *_plan['eval_prompts'], '--split', 'val', '--max-volumes', '30', '--ckpt', 'last.pt'],
             eval_hours=1.5,  # last.pt: the model after its full step budget (see `budget` in the run matrix)
             min_hours=_steps(_arm) / 4500 + 2.0)
_main = [f'{a}_s{s}' for s in _plan.get('seeds', []) for a in _plan.get('arms', {})]  # seed 0 of every arm first
for _name in _main:
    _arm, _seed = _plan['arms'][_name.rsplit('_s', 1)[0]], _name.rsplit('_s', 1)[1]
    _add(_name, f'Phase 2 S-A main: {_name}', _name.replace('_', ' '), 'FedCLASP main comparison, scenario S-A, test scans',
         mode=_arm['mode'], sets=[*_plan['common'], *[x for k in _plan.get('main_fixes', []) for x in _plan[k]],
                                  *_arm['sets'], f'train.seed={_seed}'],
         phase=2, eval_args=['--prompts', *_plan['eval_prompts']], eval_hours=_plan['main_eval_hours'],
         after=_plan['main_after'])
_main3d = [f'{a}_s{s}' for s in _plan.get('seeds', []) for a in _plan.get('arms3d', {})]
for _name in _main3d:  # 3D federated baselines: nnU-Net under protocol P1, scored like the Phase 1 nnU-Net
    _arm, _seed = _plan['arms3d'][_name.rsplit('_s', 1)[0]], _name.rsplit('_s', 1)[1]
    _add(_name, f'Phase 2 S-A 3D baseline: {_name}', _name.replace('_', ' '),
         'Federated 3D baseline (nnU-Net, partial labels P1), scenario S-A, test scans', kind='nnunet',
         sets=[*_arm, '--rounds', str(_plan['rounds3d']), '--local-steps', str(_plan['local_steps3d']), '--seed', _seed],
         phase=2, data='nnunet', min_hours=3.0, trainer='nnUNetTrainer_FedPartial', hold=True)  # released by hand
SB_RUNS = Path('configs') / 'phase2_sb_runs.yaml'  # scenario S-B1: real federation of four CT datasets
_sb = yaml.safe_load(SB_RUNS.read_text(encoding='utf-8')) if SB_RUNS.exists() else {}
SB_KERNELS = ['fedmed-sb-kits23', 'fedmed-sb-amos', 'fedmed-sb-ped-0', 'fedmed-sb-ped-1']  # a host's packages (fetch_sb.py)
_sb_eval = ['--prompts', *_sb.get('eval_prompts', []), '--save-nifti', '0', '--overlays', '0']
for _name, _arm in _sb.get('pilots', {}).items():
    _add(_name, f'Phase 2 S-B pilot: {_name}', _name.replace('_', ' '), 'FedCLASP pilot, scenario S-B, validation scans only',
         mode=_arm['mode'], sets=[*_sb['common'], *_arm['sets'], 'train.seed=0'], phase=2,
         eval_args=[*_sb_eval, '--split', 'val', '--max-volumes', '40', '--ckpt', 'last.pt'], eval_hours=1.5,
         min_hours=_steps(_arm) / 4500 + 2.0, account=_sb['hosts'], data='sb')
_sb_main = [f'{a}_s{s}' for s in _sb.get('seeds', []) for a in _sb.get('arms', {})]  # seed 0 of every arm first
for _name in _sb_main:
    _arm, _seed = _sb['arms'][_name.rsplit('_s', 1)[0]], _name.rsplit('_s', 1)[1]
    _add(_name, f'Phase 2 S-B main: {_name}', _name.replace('_', ' '), 'FedCLASP main comparison, scenario S-B, test scans',
         mode=_arm['mode'], sets=[*_sb['common'], *_arm['sets'], f'train.seed={_seed}'], phase=2,
         eval_args=[*_sb_eval, '--max-volumes', str(_sb['main_eval_volumes'])], eval_hours=_sb['main_eval_hours'],
         after=list(_sb['pilots']), account=_sb['hosts'], data='sb', hold=True)
PRIORITY = ['E3_dual_s0', 'E3_dual_s1', 'E3_dual_s2', 'nnUNet', 'E0_frozen', 'MedSAM', 'TotalSeg', 'S1_fedavg_s0', 'S1_local_s0',
            'E1_attn_s0', 'E2_mlp_s0', 'E4_dual_r4_s0', 'E4_dual_r16_s0', *[f'FT_pilot_lr{x}' for x in FT_LRS],
            'S1_fedavg_s1', 'S1_local_s1', 'S1_fedavg_s2', 'S1_local_s2', 'E1_attn_s1', 'E2_mlp_s1', 'E4_dual_r4_s1',
            'E4_dual_r16_s1', 'E1_attn_s2', 'E2_mlp_s2', 'E4_dual_r4_s2', 'E4_dual_r16_s2', 'FT_full_s0', 'FT_full_s1',
            'FT_full_s2', *_plan['pilots'], *_plan.get('pilots2', {}), *_plan.get('pilots3', {}), *_plan.get('pilots4', {}),
            *_plan.get('pilots5', {}), *_plan.get('pilots6', {}),
            *_sb.get('pilots', {}), *_sb_main,  # only the S-B hosts can run these: there they come before S-A's main runs
            *_main, *_main3d]
assert sorted(PRIORITY) == sorted(EXPS)
EVAL_ONLY = {'E0_frozen', 'MedSAM', 'TotalSeg'}  # short sessions: up to two of these share a GPU

INTRO = """# FedMed-LoRA · Phase 1 · session {session}

| Experiment | GPU | State at the start | Question | Training |
|---|---|---|---|---|
{rows}

**Data.** TotalSegmentator v3.0.0 (Wasserthal et al., *Radiology: AI* 2023; CC BY 4.0): 1,939 CT scans, 117 structures.
Audited splits: 1,608 training, 178 validation and 109 test scans. Sites follow meta.csv `institute` (J, unknown, other).

**Protocol.** Every model trains until the validation Dice (all 178 validation scans) has not improved by 0.001 for 5
validations (every 2,000 steps), at most 100,000 steps; a run that reaches the end of a session saves its state and
continues in the next one. Evaluation uses every test scan (109) with five box-prompt modes derived from the reference
masks (`oracle`, the paper's setting; `shift10`, `shift20`, `shift40`; `box3d`), and reports Dice, IoU, precision,
recall, HD95 and NSD at 3 mm per 3D volume and per (slice, structure) pair. TotalSegmentator needs no prompts.

**Outputs.** `/kaggle/working/results/<experiment>/`: `run/` (configuration, training log, weights and resume state),
`eval/` (per-volume and per-slice metrics, overlays, NIfTI predictions), `tables/`, `figures/`, `logs/`,
`status.json`; zipped as `results_<experiment>.zip`.

**Sections.** 1 Environment · 2 Data · 3 Restored state · 4 Configuration · 5 Training and evaluation · 6 Training
curves · 7 Results · 8 Figures · 9 Saved files and status"""

CELLS = [
    ('md', """## 1. Environment
GPUs, library versions, the code version (SHA-256 of the `fedmed-code` kernel's Python files) and this session's time
budget: Kaggle stops a session after 12 hours, so training and evaluation stop at `STOP_AT` and the last cells use the
rest."""),
    ('code', r"""import os, sys, json, time, shlex, shutil, hashlib, tarfile, subprocess, platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SESSION_START = time.time()
SESSION = '__SESSION__'
EXPS = __EXPS__  # experiment -> GPU, titles, kind, train.py mode and config overrides
INPUT = Path(os.environ.get('NB_INPUT', '/kaggle/input'))
WORK = Path(os.environ.get('NB_WORKING', '/kaggle/working'))
EXTRA = shlex.split(os.environ.get('NB_EXTRA', ''))  # tiny budgets for local tests only; empty on Kaggle
EVAL_VOLUMES = int(os.environ.get('NB_EVAL_VOLUMES', '0'))  # 0 = every test scan
SESSION_HOURS = float(os.environ.get('NB_SESSION_HOURS', '__SESSION_HOURS__'))  # fits this account's GPU quota
STOP_AT = SESSION_START + 3600 * (SESSION_HOURS - 0.4)  # training and evaluation stop here; the last cells need the rest
EVAL_HOURS = __EVAL_HOURS__  # an evaluation of every test scan starts only if this much time is left
MIN_HOURS = float(os.environ.get('NB_MIN_HOURS', '0.5'))  # training / prediction start only with this much left


def find(name, max_depth=6):
    # paths called `name` at the shallowest depth below INPUT where any exist
    for d in range(1, max_depth + 1):
        hits = sorted(INPUT.glob('*/' * d + name))
        if hits:
            return hits
    return []


CODE = WORK / 'code'
code_dirs = find('fedmed_lora/__init__.py')  # earlier sessions' outputs hold older copies: take fedmed-code's
shutil.copytree(next((p for p in code_dirs if 'fedmed-code' in p.as_posix()), code_dirs[0]).parents[1], CODE, dirs_exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(CODE / 'requirements.txt')], check=True)
sys.path.insert(0, str(CODE))
import torch, transformers

RES = {e: WORK / 'results' / e for e in EXPS}
for e in EXPS:
    for sub in ('run', 'eval', 'tables', 'figures', 'logs'):
        (RES[e] / sub).mkdir(parents=True, exist_ok=True)
env = {'Session': SESSION, 'GPUs': ', '.join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) or 'none',
       'CUDA': torch.version.cuda, 'PyTorch': torch.__version__, 'Transformers': transformers.__version__,
       'Python': platform.python_version(), 'CPU cores': os.cpu_count(),
       'Code SHA-256': hashlib.sha256(b''.join(p.read_bytes() for p in sorted(CODE.rglob('*.py')))).hexdigest()[:16],
       'Started (UTC)': time.strftime('%Y-%m-%d %H:%M', time.gmtime(SESSION_START)),
       'Training and evaluation stop (UTC)': time.strftime('%Y-%m-%d %H:%M', time.gmtime(STOP_AT))}

plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 9, 'axes.titlesize': 9.5,
                     'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.constrained_layout.use': True})
FIG_W = 7.0  # inches: double-column journal width (single column is 3.5 in)


def save_fig(fig, name, exps):
    # every figure keeps its set size: 300 dpi PNG + vector PDF in each listed experiment's figures/ folder
    for e in exps:
        for ext in ('png', 'pdf'):
            fig.savefig(RES[e] / 'figures' / f'{name}.{ext}')
    plt.show()


pd.Series(env, name='value').to_frame()"""),
    ('md', """## 2. Data
CT volumes come from the four `fedmed-ct-*` kernel outputs (copied byte for byte from the TotalSegmentator v3.0.0
zip); merged label maps, splits and the audit come from the `fedmed-prepared` dataset. Institutes with fewer than 20
test scans are merged into the site "other". **Figure 1** shows one training scan with its reference labels."""),
    ('code', r"""from fedmed_lora import data
from fedmed_lora.utils import load_config
from train import assign_sites

cts = find('ct.nii.gz')
roots = sorted({p.parents[1] for p in cts})
ROOT = roots[0]
if len(roots) > 1:  # CTs from several kernel outputs: one folder of per-subject links, kept out of the outputs
    ROOT = Path('/tmp/ct_root')
    ROOT.mkdir(exist_ok=True)
    for p in cts:
        if not (ROOT / p.parent.name).exists():
            (ROOT / p.parent.name).symlink_to(p.parent)
PREP = find('splits.json')[0].parent
splits = json.loads((PREP / 'splits.json').read_text())['splits']
classes = json.loads((PREP / 'classes.json').read_text())
subjects = pd.read_csv(PREP / 'subjects.csv', dtype=str, keep_default_na=False).set_index('id')
fed = load_config([CODE / 'configs' / 'default.yaml'])['federated']
site_of, site_note = assign_sites(subjects.to_dict('index'), fed['client_key'], fed['num_clients'], fed['min_test'], 0)
SB_ROOT, SB_PREP = Path('/tmp/sb/root'), Path('/tmp/sb/prepared')
if any(x.get('sb') for x in EXPS.values()):  # scenario S-B: TotalSegmentator + this host's dataset packages, by links
    import fetch_sb
    fetch_sb.merge('/tmp/sb', ROOT, PREP, sorted({p.parents[1] for p in INPUT.glob('**/sb/prepared/subjects.csv')}))

display(pd.Series({'CT folder': ROOT, 'Prepared data': PREP, 'CT volumes found': len({p.parent.name for p in cts}),
                   'Merged label maps': len(list((PREP / 'labels').glob('*.nii*'))),
                   'Structures': len(classes) - 1, 'Sites': site_note}, name='').to_frame())
per_split = pd.DataFrame([(s, site_of[i]) for s in ('train', 'val', 'test') for i in splits[s]], columns=['split', 'site'])
display(pd.crosstab(per_split.site, per_split.split, margins=True, margins_name='total')[['train', 'val', 'test', 'total']])

PALETTE = np.random.default_rng(0).integers(40, 256, (len(classes), 3)) / 255  # same colours as the eval overlays
PALETTE[0] = 0


def show(ax, hu, lab=None, title='', **kw):
    ax.imshow(np.clip((hu + 160) / 400, 0, 1), cmap='gray', interpolation='none', **kw)  # soft-tissue window
    if lab is not None:
        ax.imshow(np.dstack([PALETTE[lab], (lab > 0) * 0.45]), interpolation='none', **kw)
    ax.set_title(title)
    ax.axis('off')


sid = splits['train'][0]
ct, img = data.read_lps(ROOT / sid / 'ct.nii.gz')
lab, _ = data.read_lps(data.label_path(PREP, sid))
sp = data.spacing_zyx(img)
z = int(np.argmax([np.unique(s).size for s in lab]))
y = int(np.argmax((lab > 0).sum((0, 2))))
fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.8))
show(axes[0], ct[z], title=f'(a) CT, axial slice {z}')
show(axes[1], ct[z], lab[z], title=f'(b) reference, {np.unique(lab[z]).size - 1} structures')
show(axes[2], ct[:, y], lab[:, y], title='(c) reference, coronal', origin='lower', aspect=sp[0] / sp[2])
fig.suptitle(f'Figure 1. Training scan {sid} (soft-tissue window)')
save_fig(fig, 'fig1_data_example', EXPS)"""),
    ('md', """## 3. Restored state
Experiments that ran before continue from the output of their last session (attached as an input): weights,
optimiser state, early-stopping counters, logs and any finished evaluation. A state that cannot be attached that way
(nnU-Net continuing in another Kaggle account, or a session that ended in an error) comes as a copy in the dataset
`fedmed-state` instead."""),
    ('code', r"""def previous(e):
    # the expected session's output first: an older attached session (another experiment's last one) may hold an
    # older state of the same experiment, and it sorts first
    want = (EXPS[e].get('expect') or '').split('/')[-1]
    for d in range(1, 6):
        hits = [h for h in sorted(INPUT.glob('*/' * d + f'results/{e}')) if h.is_dir()]
        if hits:
            return next((h for h in hits if want and want in h.parts), hits[0])


def state_of(e):
    rows = [json.loads(l) for l in open(RES[e] / 'run' / 'log.jsonl')] if (RES[e] / 'run' / 'log.jsonl').exists() else []
    val = [r for r in rows if 'val_dice_pairs' in r]
    preds = [p for p in (RES[e] / 'run' / 'preds').glob('s*.nii.gz') if '.tmp.' not in p.name]
    kind, predicted = EXPS[e]['kind'], len(preds) == len(splits['test'])
    fold = (RES[e] / 'run' / 'nnunet_results' / 'Dataset501_TotalSegV3' /
            f"{EXPS[e].get('trainer') or 'nnUNetTrainer_FedMed'}__nnUNetResEncUNetMPlans__3d_fullres" / 'fold_0')
    epochs = [l for l in open(RES[e] / 'logs' / 'train.log', errors='replace') if l.startswith('Epoch ')] if (RES[e] / 'logs' / 'train.log').exists() else []
    trained = {'train': (RES[e] / 'run' / 'summary.json').exists(), 'totalseg': predicted,
               'nnunet': (fold / 'checkpoint_final.pth').exists()}[kind]
    return {'steps': max([r['step'] for r in rows if 'step' in r], default=0) or (epochs[-1].split()[1] if epochs else 0),
            'best validation Dice': round(max([r['val_dice_pairs'] for r in val], default=float('nan')), 4),
            'trained': trained, 'predicted': predicted, 'evaluated': (RES[e] / 'eval' / 'summary.json').exists(),
            'predictions': len(preds) or ''}


rows = {}
for e in EXPS:
    prev, moved = previous(e), find(f'{e}.state')  # moved: a tar of results/<e>/ carried over from another account
    if not any((RES[e] / 'run').iterdir()):
        if moved:
            with tarfile.open(moved[0]) as tar:
                tar.extractall(WORK, filter='data')
        elif prev is not None:
            shutil.copytree(prev, RES[e], dirs_exist_ok=True)
    old = json.loads((RES[e] / 'status.json').read_text()) if (RES[e] / 'status.json').exists() else {}
    SESSIONS = old.get('sessions', [])
    # the state must come from the session the scheduler expects (Kaggle attaches a dataset's newest processed version)
    got = (RES[e] / 'carried_from.txt').read_text().strip() if moved else (SESSIONS or [None])[-1]
    assert EXPS[e]['expect'] in (None, got), f"{e}: the restored state is from {got}, not {EXPS[e]['expect']}"
    assert not (EXPS[e]['expect'] and EXPS[e]['kind'] == 'nnunet' and not any((RES[e] / 'run').rglob('checkpoint_*.pth'))), \
        f'{e}: no nnU-Net checkpoint to continue from'
    src = moved[0].parent if moved else prev.parents[1] if prev is not None else None
    rows[e] = {'restored from': str(src.relative_to(INPUT)) if src is not None else 'new',
               'earlier sessions': ', '.join(SESSIONS) or '-', **state_of(e)}
pd.DataFrame(rows).T"""),
    ('md', """## 4. Configuration
Defaults are `configs/default.yaml`; each experiment changes only its own settings. Settings marked [paper] in the YAML
come from the FedMed-LoRA article; the rest are implementation choices made before any test result was seen."""),
    ('code', r"""COMMON = [f'data.root={ROOT}', f'data.prepared={PREP}', 'model.checkpoint=facebook/sam-vit-base', __COMMON__]
cfgs = {e: load_config([CODE / 'configs' / 'default.yaml'], COMMON + x['set'] + EXTRA) for e, x in EXPS.items()
        if x['kind'] == 'train'}
keys = ['model.checkpoint', 'model.lora', 'model.rank', 'model.alpha', 'model.grad_checkpointing', 'data.pixel_norm',
        'train.lr', 'train.max_steps', 'train.val_every', 'train.patience', 'train.min_delta', 'train.seed',
        'train.amp', 'prompt.expand_px', 'prompt.max_prompts', 'federated.local_steps', 'federated.mu']
table = pd.DataFrame({e: [EXPS[e]['mode']] + [cfgs[e][k.split('.')[0]][k.split('.')[1]] for k in keys] for e in cfgs},
                     index=['mode'] + keys).astype(str)
for e, x in EXPS.items():
    if x['kind'] == 'totalseg':
        table[e] = 'TotalSegmentator==2.18.0, task total, full resolution'
    if x['kind'] == 'nnunet':
        table[e] = ('nnunetv2==2.8.1, ResEnc-M preset, 3d_fullres, fold 0 = our train / val split, ' +
                    (f"{x['trainer']}: {' '.join(x['set'])}" if x.get('trainer') else '1,000 epochs'))
table"""),
    ('md', """## 5. Training and evaluation
Each GPU works through its experiments in turn: training (resumed if it ran before), then evaluation on every test
scan if enough session time is left; otherwise the evaluation waits for the next session. Validation lines are printed
as they happen, evaluation progress every 10 scans, and a progress line every 15 minutes. Full logs are in `logs/`."""),
    ('code', r"""TS_PY = []


def totalseg_python():
    # TotalSegmentator in its own environment, so its dependencies cannot change the other experiments' packages
    if not TS_PY:
        venv = Path('/tmp/ts_venv')
        if subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(venv)]).returncode == 0:
            py = str(venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
        else:
            py = sys.executable
        subprocess.run([py, '-m', 'pip', 'install', '-q', 'TotalSegmentator==2.18.0'], check=True)
        TS_PY.append(py)
    return TS_PY[0]


NN_READY = []


def nnunet_ready():
    # nnU-Net in this session: install it, link the preprocessed parts and the test CTs, install the trainer
    if not NN_READY:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nnunetv2==2.8.1'], check=True)
        subprocess.run([sys.executable, 'nnunet_prepare.py', 'assemble', '--inputs', str(INPUT), '--root', str(ROOT),
                        '--prepared', str(PREP), '--work', '/tmp/nnunet'], cwd=CODE, check=True)
        NN_READY.append(True)


def stage_of(e):
    x, st = EXPS[e], state_of(e)
    if x['kind'] == 'totalseg' and not st['trained']:
        return 'predict'
    if not st['trained']:
        return 'train'
    if x['kind'] == 'nnunet' and not st['predicted']:
        return 'predict'
    if x['eval'] and not st['evaluated']:
        return 'eval'


def argv(e, stage):
    x, dl = EXPS[e], f'{STOP_AT:.0f}'
    nn = ['--work', '/tmp/nnunet', '--results', str(RES[e] / 'run' / 'nnunet_results'), '--deadline', dl]
    if stage == 'train' and x['kind'] == 'nnunet':
        nnunet_ready()
        return [sys.executable, 'nnunet_prepare.py', 'train', *nn, *x['set'], '--prepared', str(PREP)]
    if stage == 'train':
        return [sys.executable, 'train.py', '--mode', x['mode'], '--out', str(RES[e] / 'run'), '--set', *COMMON, *x['set'],
                *([f'data.root={SB_ROOT}', f'data.prepared={SB_PREP}'] if x.get('sb') else []), f'train.deadline={dl}', *EXTRA]
    if stage == 'predict' and x['kind'] == 'nnunet':
        nnunet_ready()
        return [sys.executable, 'nnunet_prepare.py', 'predict', *nn, '--out', str(RES[e] / 'run' / 'preds'),
                '--trainer', x.get('trainer') or 'nnUNetTrainer_FedMed']
    if stage == 'predict':
        return [totalseg_python(), 'totalseg_predict.py', '--root', str(ROOT), '--prepared', str(PREP),
                '--out', str(RES[e] / 'run' / 'preds'), '--deadline', dl]
    what = (['--pred-dir', str(RES[e] / 'run' / 'preds'), '--pred-name', {'totalseg': 'totalseg', 'nnunet': 'nnunet'}[x['kind']]]
            if x['kind'] != 'train' else ['--run', str(RES[e] / 'run')])
    return [sys.executable, 'evaluate.py', *what, '--out', str(RES[e] / 'eval'), '--split', 'test', '--deadline', dl,
            '--results', str(RES[e] / 'tables' / 'results.csv'), *(['--max-volumes', str(EVAL_VOLUMES)] if EVAL_VOLUMES else []),
            *x.get('eval_args', []), '--set', f'data.root={SB_ROOT if x.get("sb") else ROOT}',
            f'data.prepared={SB_PREP if x.get("sb") else PREP}']


def keep(stage, line):
    head = line.split(' ')[0]
    if head.count('/') == 1 and head.replace('/', '').isdigit():  # progress "k/n"
        k, n = map(int, head.split('/'))
        return k % 10 == 0 or k == n
    if line.startswith('Epoch ') and line.split()[1].isdigit():  # nnU-Net: every 25th epoch
        return int(line.split()[1]) % 25 == 0
    return (line.startswith(('step ', 'round ', 'site ', 'resumed', 'paused', 'deadline', 'self-check', 'skipping',
                             'assembled', 'training ', 'trainer installed', '$ ',
                             'Traceback', '{')) or 'parameters' in line or ' subjects' in line or 'sites (' in line
            or 'do not' in line or 'Error' in line)


def beat():
    out = []
    for e in EXPS:
        log = RES[e] / 'run' / 'log.jsonl'
        rows = [json.loads(l) for l in open(log)] if log.exists() else []
        r = next((r for r in reversed(rows) if 'loss' in r), None)
        if r:
            out.append(f'{e} step {r["step"]:,} loss {r["loss"]:.3f}' + (f' ({r["site"]})' if 'site' in r else ''))
        elif EXPS[e]['kind'] == 'nnunet' and state_of(e)['steps']:
            out.append(f'{e} epoch {state_of(e)["steps"]}')
    return ' | '.join(out)


running, finished, FAILED, pos = {}, set(), {}, {}
gpus = sorted({x['gpu'] for x in EXPS.values()})
n_gpu = max(1, torch.cuda.device_count())
t0 = last = time.time()
while True:
    for g in gpus:
        if g in running:
            continue
        for e, x in EXPS.items():
            if x['gpu'] != g or e in finished:
                continue
            stage = stage_of(e)
            if stage is None:
                finished.add(e)
                continue
            left = (STOP_AT - time.time()) / 3600
            need = (x.get('eval_hours') or EVAL_HOURS[x['kind']]) if stage == 'eval' else MIN_HOURS
            if left < need:
                print(f'[{e}] {stage} waits for the next session: {left:.1f} h left, {need} h needed', flush=True)
                finished.add(e)
                continue
            log = RES[e] / 'logs' / f'{stage}.log'
            cmd = argv(e, stage)
            # the Phase 1 nnU-Net takes every GPU; the federated ones (a trainer named) one each
            gpu_list = ','.join(map(str, range(n_gpu))) if x['kind'] == 'nnunet' and not x.get('trainer') else str(g % n_gpu)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_list, PYTHONUNBUFFERED='1')
            print(f'[{e}] GPU {g % n_gpu}, {stage}: ' + ' '.join(Path(cmd[0]).name if i == 0 else c for i, c in enumerate(cmd)), flush=True)
            running[g] = (e, stage, subprocess.Popen(cmd, cwd=CODE, env=env, stdout=open(log, 'ab'), stderr=subprocess.STDOUT), log)
            pos[(e, stage)] = log.stat().st_size if log.exists() else 0
            break
    if not running:
        break
    time.sleep(15)
    for g, (e, stage, p, log) in list(running.items()):
        done = p.poll() is not None
        with open(log, 'rb') as fh:
            fh.seek(pos[(e, stage)])
            chunk = fh.read()
        chunk = chunk if done else chunk[:chunk.rfind(b'\n') + 1]
        pos[(e, stage)] += len(chunk)
        for line in chunk.decode('utf-8', 'replace').splitlines():
            if keep(stage, line):
                print(f'[{e}] {line}', flush=True)
        if not done and time.time() > STOP_AT + 900:  # safety net: every stage should have stopped by itself
            p.kill()
            print(f'[{e}] {stage} killed 15 minutes after the deadline', flush=True)
        if not done:
            continue
        del running[g]
        if p.returncode == 3 or (p.returncode == 0 and stage == 'train' and not state_of(e)['trained']):
            print(f'[{e}] {stage} reached the session deadline; it continues in the next session', flush=True)
            finished.add(e)
        elif p.returncode:
            FAILED[e] = f'{stage} exited with {p.returncode}'
            print(f'[{e}] FAILED ({stage}); last lines of {log}:\n' + ''.join(open(log, errors='replace').readlines()[-30:]), flush=True)
            finished.add(e)
    if time.time() - last > 900:
        last = time.time()
        print(f'--- {(last - t0) / 60:.0f} min: {beat()}', flush=True)
print(f'finished after {(time.time() - t0) / 3600:.2f} h' + (f'; failed: {FAILED}' if FAILED else ''))
pd.DataFrame({e: state_of(e) for e in EXPS}).T"""),
    ('md', """## 6. Training curves
**Figure 2.** (a) Training loss (BCE + Dice, exponential moving average). (b) Validation Dice over (slice, structure)
pairs with oracle boxes, every 2,000 steps; the star marks the checkpoint kept as `best.pt`. Local-only runs show one
line per site."""),
    ('figs', r"""curves = [e for e in EXPS if (RES[e] / 'run' / 'log.jsonl').exists()]
if curves:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    for k, e in enumerate(curves):
        rows = pd.DataFrame([json.loads(l) for l in open(RES[e] / 'run' / 'log.jsonl')])
        if 'site' not in rows:
            rows['site'] = ''
        for (site, grp), ls in zip(rows.groupby('site'), ['-', '--', ':', '-.']):
            name = EXPS[e]['short'] + (f' ({site})' if site else '')
            tr = grp[grp['loss'].notna()] if 'loss' in grp else grp.iloc[:0]
            va = grp[grp['val_dice_pairs'].notna()] if 'val_dice_pairs' in grp else grp.iloc[:0]
            if len(tr):
                a1.plot(tr.step, tr.loss.ewm(alpha=0.02).mean(), lw=1, ls=ls, color=f'C{k}', label=name)
            if len(va):
                a2.plot(va.step, va.val_dice_pairs, marker='o', ms=2.5, lw=1, ls=ls, color=f'C{k}', label=name)
                b = va.val_dice_pairs.idxmax()
                a2.plot(va.step[b], va.val_dice_pairs[b], marker='*', ms=9, color=f'C{k}', ls='none')
    a1.set(xlabel='Training step', ylabel='Loss (EMA)', title='(a) Training loss')
    a2.set(xlabel='Training step', ylabel='Validation Dice', title='(b) Validation Dice (oracle boxes)')
    for a in (a1, a2):
        a.grid(alpha=0.3)
        if a.lines:
            a.legend(fontsize=7)
    fig.suptitle('Figure 2. Training curves')
    save_fig(fig, 'fig2_training_curves', curves)
else:
    print('no LoRA / fine-tuning curves in this session')
from IPython.display import Image
for e in EXPS:  # nnU-Net draws its own curves (loss, pseudo Dice, epoch time, learning rate)
    png = sorted((RES[e] / 'run' / 'nnunet_results').rglob('progress.png')) if EXPS[e]['kind'] == 'nnunet' else []
    if png:
        shutil.copy(png[0], RES[e] / 'figures' / 'fig2_nnunet_progress.png')
        print(f'{e}: nnU-Net progress (its own figure)')
        display(Image(filename=str(png[0]), width=700))"""),
    ('md', """## 7. Results
For every experiment evaluated so far. **Table 1.** Metrics per prompt mode on 3D volumes: Dice and NSD (3 mm) as the
macro mean over structures and as the mean over patients (Dice ± SD and bootstrap 95% CI), the paper's slice-pair Dice,
and HD95. **Table 2.** Patient-mean Dice per site (first prompt mode). **Table 3.** The 10 best and 10 worst
structures (first prompt mode). Every table is also saved as CSV in `tables/`."""),
    ('figs', r"""done_eval = [e for e in EXPS if (RES[e] / 'eval' / 'summary.json').exists()]
rows, sites_t, struct, vols, MODES = [], {}, {}, {}, {}
for e in done_eval:
    modes = json.loads((RES[e] / 'eval' / 'summary.json').read_text())['modes']
    MODES[e] = list(modes)  # evaluation order: oracle, shift10, shift20, shift40, box3d (or the automatic method)
    run = json.loads((RES[e] / 'run' / 'summary.json').read_text()) if (RES[e] / 'run' / 'summary.json').exists() else {}
    for m, v in modes.items():
        lo, hi = v['dice_subject_ci95']
        rows.append({'experiment': e, 'prompts': m, 'scans': v['volumes'], 'Dice macro': round(v['dice_volume_macro'], 4),
                     'NSD macro': round(v['nsd_volume_macro'], 4),
                     'Dice per patient': f"{v['dice_subject_mean']:.4f} ± {v['dice_subject_std']:.4f}",
                     '95% CI': f'{lo:.4f}–{hi:.4f}', 'Dice slice pairs': round(v['dice_pairs'], 4),
                     'NSD slice pairs': round(v['nsd_pairs'], 4), 'HD95 mm': round(v['hd95_volume_macro_mm'], 2),
                     'missed': v['missed_volumes'], 'false positives': v['false_positive_volumes'],
                     'trainable params': run.get('trainable_params', ''), 'train h': run.get('hours', ''),
                     'steps': run.get('steps', '')})
    first = next(iter(modes))
    struct[e] = pd.Series(modes[first]['per_structure_dice'])
    mv = pd.read_csv(RES[e] / 'eval' / 'metrics_volume.csv', keep_default_na=False, na_values=['', 'nan'])  # csv writes NaN as 'nan'
    mv = mv[mv.gt_voxels > 0].assign(site=lambda d: d.site.fillna('unknown').astype(str))
    vols[e] = mv.groupby(['mode', 'site', 'subject'])[['dice', 'nsd']].mean().reset_index()
    s = vols[e][vols[e]['mode'] == first].groupby('site').dice.agg(['mean', 'std', 'count'])
    sites_t[e] = s.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f} (n={int(r['count'])})", axis=1)
if done_eval:
    t1, t2 = pd.DataFrame(rows), pd.DataFrame(sites_t)
    S = pd.DataFrame(struct)
    S = S.sort_values(S.columns[0], ascending=False)
    t3 = pd.concat({'best 10': S.head(10), 'worst 10': S.tail(10)}).round(4)
    for e in done_eval:
        t1[t1.experiment == e].to_csv(RES[e] / 'tables' / 'table1_main.csv', index=False)
        t2[[e]].to_csv(RES[e] / 'tables' / 'table2_dice_by_site.csv')
        S[[e]].to_csv(RES[e] / 'tables' / 'table3_dice_per_structure.csv')
        vols[e].to_csv(RES[e] / 'tables' / 'dice_nsd_per_patient.csv', index=False)
    print('Table 1. Main results'); display(t1)
    print('Table 2. Patient-mean Dice by site'); display(t2)
    print('Table 3. Best and worst structures (Dice)'); display(t3)
else:
    print('no evaluation finished yet')"""),
    ('md', """## 8. Figures
**Figure 3.** Dice per structure (first prompt mode), sorted. **Figure 4.** Patient-mean Dice by site and prompt mode.
**Figure 5.** Example test slices: CT, reference and prediction, with the mean Dice over the structures on each
slice. Each figure is 7.0 in wide."""),
    ('figs', r"""if done_eval:
    order = S.index[::-1]
    fig, ax = plt.subplots(figsize=(FIG_W, 9.0))
    yy = np.arange(len(order))
    for e in S:
        ax.scatter(S.loc[order, e], yy, s=10, label=EXPS[e]['short'])
    ax.set_yticks(yy, [n.replace('_', ' ') for n in order], fontsize=5)
    ax.set(xlabel='Dice (3D)', xlim=(0, 1), ylim=(-1, len(order)))
    ax.grid(axis='x', alpha=0.3)
    ax.legend(loc='lower right')
    ax.set_title(f'Figure 3. Dice per structure, sorted by {EXPS[S.columns[0]]["short"]}')
    save_fig(fig, 'fig3_dice_per_structure', done_eval)

    fig, axes = plt.subplots(1, len(done_eval), figsize=(FIG_W, 2.9), sharey=True, squeeze=False)
    for ax, e in zip(axes[0], done_eval):
        v = vols[e]
        names, modes = sorted(v.site.unique()), MODES[e]
        w = 0.8 / len(modes)
        for k, m in enumerate(modes):
            groups = [v[(v['mode'] == m) & (v.site == s)].dice.to_numpy() for s in names]
            c = list(dict.fromkeys(mm for ee in done_eval for mm in MODES[ee])).index(m)
            bp = ax.boxplot([g if len(g) else [np.nan] for g in groups], positions=np.arange(len(names)) + (k - (len(modes) - 1) / 2) * w,
                            widths=w * 0.85, patch_artist=True, showfliers=False, medianprops=dict(color='black', lw=0.8))
            for b in bp['boxes']:
                b.set(facecolor=f'C{c}', alpha=0.6)
        ax.set_xticks(np.arange(len(names)), names)
        ax.set_title(EXPS[e]['short'])
        ax.grid(axis='y', alpha=0.3)
    axes[0][0].set_ylabel('Dice per patient')
    all_modes = list(dict.fromkeys(m for e in done_eval for m in MODES[e]))
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=f'C{k}', alpha=0.6) for k in range(len(all_modes))], all_modes,
               loc='outside lower center', ncol=len(all_modes))
    fig.suptitle('Figure 4. Patient-mean Dice by site and prompt mode')
    save_fig(fig, 'fig4_dice_by_site', done_eval)

    for e in done_eval:
        first = MODES[e][0]
        preds = sorted((RES[e] / 'eval' / 'nifti').glob(f'*_{first}.nii.gz'))
        if not preds:
            continue
        sid = preds[0].name[:-len(f'_{first}.nii.gz')]  # S-B ids hold underscores themselves
        root, prep = (SB_ROOT, SB_PREP) if EXPS[e].get('sb') else (ROOT, PREP)
        ct, _ = data.read_lps(root / sid / 'ct.nii.gz')
        lab, _ = data.read_lps(data.label_path(prep, sid))
        pr, _ = data.read_lps(preds[0])
        zs = data.labelled_slices(lab)
        fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 4.9))
        for row, z in zip(axes, zs[[len(zs) // 3, 2 * len(zs) // 3]]):
            cs = [c for c in np.unique(lab[z]) if c]
            d = np.mean([2 * ((pr[z] == c) & (lab[z] == c)).sum() / ((pr[z] == c).sum() + (lab[z] == c).sum()) for c in cs])
            show(row[0], ct[z], title=f'CT, slice {z}')
            show(row[1], ct[z], lab[z], title=f'reference ({len(cs)} structures)')
            show(row[2], ct[z], pr[z], title=f'prediction (Dice {d:.3f})')
        fig.suptitle(f'Figure 5. {EXPS[e]["title"]}: test scan {sid}, {first}')
        save_fig(fig, 'fig5_examples', [e])
else:
    print('no evaluation finished yet')"""),
    ('md', """## 9. Saved files and status
`status.json` tells the scheduler what is finished; everything below is in this notebook's Output tab and zipped per
experiment as `results_<experiment>.zip`."""),
    ('code', r"""for e in EXPS:
    old = json.loads((RES[e] / 'status.json').read_text()) if (RES[e] / 'status.json').exists() else {}
    st = state_of(e)
    status = dict(experiment=e, **st, done=st['trained'] and (st['evaluated'] or not EXPS[e]['eval']),
                  sessions=old.get('sessions', []) + [SESSION], error=FAILED.get(e))
    (RES[e] / 'status.json').write_text(json.dumps(status, indent=1, default=str))
    files = sorted(p for p in RES[e].rglob('*') if p.is_file())
    tree = pd.DataFrame({'file': [p.relative_to(WORK).as_posix() for p in files],
                         'MB': [round(p.stat().st_size / 1e6, 3) for p in files]})
    shutil.make_archive(str(WORK / f'results_{e}'), 'zip', RES[e].parent, e)
    print(f"{e}: {'done' if status['done'] else 'continues next session'}; {len(files)} files, {tree.MB.sum():.1f} MB")
    display(tree)
if FAILED:  # recorded in status.json: the session still completes, so later sessions can attach its output
    print('FAILED:', FAILED)"""),
]


def notebook(session, exps, common, hours=12.0):
    """Session notebook JSON for a session of `hours`. exps: name -> dict(gpu=..., state='...', expect=the session its
    restored state must come from: '<slug>' of this account, '<user>/<slug>' if carried over, None if new) in GPU order."""
    payload = {e: dict(gpu=x['gpu'], title=EXPS[e]['title'], short=EXPS[e]['short'], kind=EXPS[e]['kind'],
                       mode=EXPS[e]['mode'], set=x['set'], eval=EXPS[e]['eval'], expect=x.get('expect'),
                       **({'eval_args': EXPS[e]['eval_args'], 'eval_hours': EXPS[e]['eval_hours']}
                          if EXPS[e]['phase'] == 2 else {}), **({'sb': True} if EXPS[e]['data'] == 'sb' else {}),
                       **({'trainer': EXPS[e]['trainer']} if EXPS[e]['trainer'] else {}))
               for e, x in exps.items()}
    rows = '\n'.join(f"| {EXPS[e]['title']} | {x['gpu']} | {x['state']} | {EXPS[e]['question']} | "
                     + (f"`train.py --mode {EXPS[e]['mode']}" + (f" --set {' '.join(x['set'])}" if x['set'] else '') + '`'
                        if EXPS[e]['kind'] == 'train' else f"`nnunet_prepare.py train {' '.join(x['set'])}`"
                        if EXPS[e]['trainer'] else {'totalseg': 'TotalSegmentator 2.18.0',
                                                    'nnunet': 'nnU-Net v2.8.1 ResEnc-M, 1,000 epochs'}[EXPS[e]['kind']])
                     + ' |' for e, x in exps.items())
    src = [('md', INTRO.format(session=session, rows=rows))] + CELLS
    fill = lambda t: (t.replace('__EXPS__', pprint.pformat(payload, width=110, sort_dicts=False)).replace('__SESSION__', session)
                       .replace('__COMMON__', ', '.join(repr(c) for c in common))
                       .replace('__SESSION_HOURS__', f'{hours - 0.7:.2f}')  # the last 0.7 h: saving the outputs
                       .replace('__EVAL_HOURS__', repr(EVAL_HOURS)))
    # a failing figure or table must not fail the session: Kaggle cannot attach the output of a session that failed
    guard = lambda t: f"try:\n{textwrap.indent(t, '    ')}\nexcept Exception:\n    import traceback\n    traceback.print_exc()"
    return {'cells': [dict(id=f'c{k}', cell_type='markdown', metadata={}, source=t) if kind == 'md' else
                      dict(id=f'c{k}', cell_type='code', execution_count=None, metadata={}, outputs=[],
                           source=fill(guard(t) if kind == 'figs' else t))
                      for k, (kind, t) in enumerate(src)], 'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}}}


COMMON_SETS = ['model.grad_checkpointing=false']  # T4 benchmark: 21% faster, 4.4-5.8 GiB of 15; results unaffected


def write_job(user, slug, exps, inputs, hours=12.0, datasets=()):
    if any(EXPS[e]['kind'] == 'nnunet' for e in exps):
        inputs = [*NNUNET_KERNELS, *inputs]
    if any(EXPS[e]['data'] == 'sb' for e in exps):  # this host's S-B dataset packages
        inputs = [*SB_KERNELS, *inputs]
    job = Path('kaggle_jobs') / user / slug
    job.mkdir(parents=True, exist_ok=True)
    (job / 'notebook.ipynb').write_text(json.dumps(notebook(slug, exps, COMMON_SETS, hours), indent=1), encoding='utf-8')
    meta = dict(id=f'{user}/{slug}', title=slug, code_file='notebook.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                dataset_sources=[f'{user}/{PREPARED}', *datasets],
                kernel_sources=[f'{user}/{k}' for k in [CODE_KERNEL, *CT_KERNELS, *inputs]],
                competition_sources=[], model_sources=[], machine_shape='NvidiaTeslaT4')
    (job / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return job


# ---------------------------------------------------------------- Kaggle accounts

def whoami(token):
    probe = ('from kaggle.api.kaggle_api_extended import KaggleApi; a = KaggleApi(); a.authenticate(); '
             'print(a.config_values["username"])')
    r = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True,
                       env={**os.environ, 'KAGGLE_API_TOKEN': token}, timeout=300)
    if r.returncode:
        raise SystemExit('a Kaggle token does not authenticate')
    return r.stdout.strip().splitlines()[-1]


def accounts():
    """{user: token}: from FEDMED_ACCOUNTS_FILE (one token per line, e.g. 'ac_2: KGAT_...'; usernames are looked up
    from the tokens), or FEDMED_ACCOUNTS holding that file's text (a GitHub secret) or "user1=token1;user2=token2".
    Tokens are never printed or written."""
    if os.environ.get('FEDMED_ACCOUNTS_FILE'):
        raw = Path(os.environ['FEDMED_ACCOUNTS_FILE']).read_text(encoding='utf-8-sig')
    else:
        raw = os.environ.get('FEDMED_ACCOUNTS', '')
        if '=' in raw:
            return dict(x.split('=', 1) for x in raw.replace(',', ';').split(';') if '=' in x)
    return {whoami(t): t for t in re.findall(r'KGAT_[0-9A-Za-z]+', raw)}


def kg(token, *args, check=True, env=None, timeout=900):
    """Kaggle CLI as the account that owns `token`; returns stdout + stderr. The CLI has no timeout of its own: one hung
    `kernels status` call stopped the whole scheduler for 4.5 hours (15 Nov)."""
    try:
        r = subprocess.run(['kaggle', '-W', *args], capture_output=True, text=True, encoding='utf-8', errors='replace',
                           env={**os.environ, 'KAGGLE_API_TOKEN': token, 'PYTHONUTF8': '1', **(env or {})}, timeout=timeout)
    except subprocess.TimeoutExpired:
        if check:
            raise RuntimeError(f'kaggle {" ".join(args)} timed out after {timeout} s')
        return f'kaggle timed out after {timeout} s'
    if check and r.returncode:
        raise RuntimeError(f'kaggle {" ".join(args)} failed:\n{r.stdout}{r.stderr}')
    return r.stdout + r.stderr


QUOTA_PROBE = '''
import datetime
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as c:
    g = c.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest()).gpu_quota
print((g.total_time_allowed - (g.time_used or datetime.timedelta())).total_seconds() / 3600)
'''


def kaggle_hours_left(token):
    """GPU hours Kaggle reports this account has left in its quota week (fixed: it resets on Saturday 00:00 UTC; the
    time of a running session, also one of another project, already counts), or None if the quota API cannot answer."""
    try:
        r = subprocess.run([sys.executable, '-c', QUOTA_PROBE], capture_output=True, text=True, timeout=120,
                           env={**os.environ, 'KAGGLE_API_TOKEN': token, 'PYTHONUTF8': '1'})
        return float(r.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, IndexError, ValueError):
        return None


def status(token, user, slug):
    out = kg(token, 'kernels', 'status', f'{user}/{slug}', check=False, timeout=300)  # a hang reads as UNKNOWN: ask again
    m = re.search(r'KernelWorkerStatus\.([A-Z_]+)', out)
    return m.group(1) if m else 'UNKNOWN'


def setup(user, token):
    """Start giving a new account what the session notebooks attach: the prepared data, the CT kernels and the code
    kernel (wait_ready waits for them). Datasets upload one account after another: they share one metadata file."""
    env = {**os.environ, 'KAGGLE_API_TOKEN': token, 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
    if dataset_version(token, user, PREPARED) is None:  # not `datasets list --mine`: it shows only the first page
        src = Path('data') / 'kaggle_prepared'
        meta = json.loads((src / 'dataset-metadata.json').read_text(encoding='utf-8'))
        (src / 'dataset-metadata.json').write_text(json.dumps(dict(meta, id=f'{user}/{PREPARED}'), indent=1), encoding='utf-8')
        # the CLI's resumable-upload state (a Windows path quirk needs it here), one per account: resuming another
        # account's upload makes CreateDataset answer 400 Bad Request
        tmp = Path('data') / '.kaggle_prep_tmp' / user
        (tmp / '.kaggle' / 'uploads').mkdir(parents=True, exist_ok=True)
        r = subprocess.run(['kaggle', '-W', 'datasets', 'create', '-p', str(src.resolve()), '-r', 'zip'], capture_output=True,
                           text=True, encoding='utf-8', errors='replace', env={**env, 'TEMP': str(tmp.resolve()),
                                                                                'TMP': str(tmp.resolve())})
        print(r.stdout[-300:], *[line for line in r.stderr.splitlines() if 'Error' in line][-1:])  # stderr: progress bars
    for k in range(4):
        if status(token, user, f'fedmed-ct-{k}') not in ('COMPLETE', 'RUNNING', 'QUEUED'):
            subprocess.run([sys.executable, 'kaggle_run.py', 'push', f'fedmed-ct-{k}', '--cpu', '--no-data', '--', 'python',
                            'fetch_ct.py', '--part', str(k), '--parts', '4', '--out', '/kaggle/working/ct'], env=env, check=True)
    push_code(user, token)


def wait_ready(user, token):
    while True:  # wait until everything a session attaches is ready
        ready = [status(token, user, k) for k in [CODE_KERNEL, *CT_KERNELS]]
        listed = (dataset_version(token, user, PREPARED) or ('',))[0] == 'ready'
        print(time.strftime('%H:%M'), user, dict(zip([CODE_KERNEL, *CT_KERNELS], ready)), 'prepared listed' if listed else '', flush=True)
        if any(s in ('ERROR', 'CANCEL_ACKNOWLEDGED') for s in ready):
            raise SystemExit(f'{user}: a setup kernel failed: {ready}')
        if listed and all(s == 'COMPLETE' for s in ready):
            return
        time.sleep(120)


def nnunet_setup(user, token):
    """CPU kernels for our nnU-Net: the plan (fingerprint, ResEnc-M plans, our split), then the preprocessed parts."""
    env = {**os.environ, 'KAGGLE_API_TOKEN': token, 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
    pip = 'pip install -q nnunetv2==2.8.1 && python nnunet_prepare.py'
    push = lambda name, cmd, after=(): subprocess.run([sys.executable, 'kaggle_run.py', 'push', name, '--cpu',
                                                       *(['--after', *after] if after else []), '--', 'bash', '-c', cmd],
                                                      env=env, check=True)
    def wait(names):
        while not all(status(token, user, k) in ('COMPLETE', 'ERROR') for k in names):
            time.sleep(120)

    if status(token, user, NNUNET_KERNELS[0]) != 'COMPLETE':
        push(NNUNET_KERNELS[0], f'{pip} plan --root {{ROOT}} --prepared {{PREPARED}} --out /kaggle/working/nnunet')
        wait(NNUNET_KERNELS[:1])
        if status(token, user, NNUNET_KERNELS[0]) != 'COMPLETE':
            raise SystemExit(f'{user}/{NNUNET_KERNELS[0]} failed; see its log on Kaggle')
    todo = [(k, n) for k, n in enumerate(NNUNET_KERNELS[1:]) if status(token, user, n) != 'COMPLETE']
    for i in range(0, len(todo), 4):  # Kaggle runs at most 5 CPU sessions per account at once
        for k, name in todo[i:i + 4]:
            push(name, f'{pip} preprocess --part {k} --parts {NNUNET_PARTS} --root {{ROOT}} --prepared {{PREPARED}} '
                       f'--out /kaggle/working/nnunet', after=[NNUNET_KERNELS[0]])
        wait([name for _, name in todo[i:i + 4]])
    failed = [k for k in NNUNET_KERNELS if status(token, user, k) != 'COMPLETE']
    if failed:
        raise SystemExit(f'{user}: failed nnU-Net kernels {failed}; see their logs on Kaggle')
    print(user, {k: status(token, user, k) for k in NNUNET_KERNELS}, flush=True)


def push_code(user, token):
    env = {**os.environ, 'KAGGLE_API_TOKEN': token, 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
    subprocess.run([sys.executable, 'kaggle_run.py', 'push', CODE_KERNEL, '--cpu', '--no-data', '--', 'cp', '-r', '.',
                    '/kaggle/working/code'], env=env, check=True, timeout=1800)


def code_version():
    """Hash of the files a code push uploads (kaggle_run.CODE), so the scheduler knows which accounts hold today's code."""
    from kaggle_run import CODE
    h = hashlib.sha256()
    for name in CODE:
        for f in sorted([Path(name)] if Path(name).is_file() else Path(name).rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                h.update(f.as_posix().encode() + b'\0' + f.read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:12]


CODE_VERSION = code_version()


def needs_code(st, user, now=None):
    """Whether this account should get today's code before its next session: Phase 2 work waits (so a free GPU can take
    it) and its quota is not kept for nnU-Net. Waiting work is a pending Phase 2 run or an active one between sessions,
    which may have to move here (22 Nov: with nothing pending, an evaluation stranded on an account short of quota found
    no host with today's code). Phase 1 runs may continue on it: with the default config the new code computes exactly
    what the old one did (checked by the tests)."""
    now = now or time.time()
    acc = st['accounts'].get(user, {})
    running = {e for a in st['accounts'].values() if a.get('running') for e in a['running']['exps']}
    waiting = lambda x, e: x['status'] == 'pending' or (x['status'] == 'active' and e not in running)
    return (acc.get('code') != CODE_VERSION and now >= acc.get('nnunet_only_until', 0)
            and any(EXPS[e]['phase'] == 2 and waiting(st['exps'][e], e) for e in PRIORITY))


def update_code(st, user, token, timeout=3600):
    """Push today's code to this account's code kernel and wait until the kernel has run, so sessions attach it."""
    push_code(user, token)
    time.sleep(90)  # the new version must be the one whose status we read, not the previous, already complete run
    deadline = time.time() + timeout
    while (s := status(token, user, CODE_KERNEL)) != 'COMPLETE':
        if s in ('ERROR', 'CANCEL_ACKNOWLEDGED') or time.time() > deadline:
            raise RuntimeError(f'{user}/{CODE_KERNEL}: {s} after the code push')
        time.sleep(30)
    st['accounts'][user]['code'] = CODE_VERSION
    print(time.strftime('%m-%d %H:%M'), user, f'code {CODE_VERSION} pushed', flush=True)


# ---------------------------------------------------------------- scheduler

def load_state():
    st = json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else {}
    st.setdefault('accounts', {})
    st.setdefault('exps', {})
    for e in EXPS:
        st['exps'].setdefault(e, dict(account=None, kernel=None, status='pending', errors=0, sessions=0,
                                      **({'hold': True} if EXPS[e]['hold'] else {})))
    return st


def save_state(st):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(st, indent=1), encoding='utf-8')
    tmp.replace(STATE)


def resolve_sets(e):
    """Overrides for one experiment; full fine-tuning takes the learning rate whose pilot validated best."""
    sets = list(EXPS[e]['set'])
    if 'train.lr=PILOT' in sets:
        best = {lr: json.loads((RESULTS / f'FT_pilot_lr{lr}' / 'status.json').read_text())['best validation Dice']
                for lr in FT_LRS}
        sets[sets.index('train.lr=PILOT')] = f'train.lr={max(best, key=best.get)}'
    return sets


def gpu_hours(acc, now, ahead=0.0):
    """GPU hours of this account's sessions (push to finish: an upper bound) in the 7 days that end `ahead` hours from
    now. Whether Kaggle's quota week is fixed or rolling, staying under the quota in every 7-day window is safe."""
    start = now + ahead * 3600 - 7 * 86400
    return sum(max(0.0, min(b, now) - max(a, start)) for a, b in acc.get('gpu_log', [])) / 3600


def session_hours(acc, now):
    """The longest session (up to 12 h, in 5-minute steps; 0 if under 2 h) the quota allows: the hours Kaggle reports
    left (acc['kaggle_left'], fetched by schedule), else what keeps every 7-day window of our sessions under QUOTA_H."""
    if acc.get('kaggle_left') is not None:
        k = min(144, int((acc['kaggle_left'] - 0.5) * 12))  # 0.5 h: start-up, saving the output
    else:
        k = 0
        while k < 144 and gpu_hours(acc, now, (k + 1) / 12) + (k + 1) / 12 <= QUOTA_H - 0.5:  # 0.5 h: start-up, polling
            k += 1
    return k / 12 if k >= 24 else 0.0


def quota_recheck(now):
    """When to ask Kaggle again about an account whose quota is used up: in 30 min, but at the latest at the weekly reset
    (Saturday 00:00 UTC), and every 5 min in the hour after it, in case Kaggle applies the reset a little late."""
    reset = now - now % 86400 + ((5 - time.gmtime(now).tm_wday) % 7 or 7) * 86400  # the next one; tm_wday: Saturday is 5
    return min(now + (300 if now - (reset - 7 * 86400) < 3600 else 1800), reset)


def session_need(e):
    """Session hours e's next stage needs (from its last pulled status.json): an evaluation of every test scan starts
    only with EVAL_HOURS left, training and prediction with little; plus 1.1 h for the last cells and saving outputs."""
    p = RESULTS / e / 'status.json'
    s = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    kind = EXPS[e]['kind']
    evaluating = EXPS[e]['eval'] and (s.get('trained') or e in EVAL_ONLY) and (kind != 'nnunet' or s.get('predicted'))
    return ((EXPS[e]['eval_hours'] or EVAL_HOURS[kind]) if evaluating else 0.5) + 1.1


def nnunet_home(st):
    """The account whose session output holds nnU-Net's latest state (None before its first session)."""
    x = st['exps']['nnUNet']
    return x.get('kernel_user') or (x['account'] if x['kernel'] else None)


def nn_ready(st, user, token):
    """Whether this account holds nnU-Net's preprocessed data (all its preprocessing kernels finished); kept once true."""
    acc = st['accounts'][user]
    if not acc.get('nnunet_ready') and token:
        acc['nnunet_ready'] = all(status(token, user, k) == 'COMPLETE' for k in NNUNET_KERNELS)
    return bool(acc.get('nnunet_ready'))


def sb_ready(st, user, token):
    """Whether this account holds the S-B dataset packages (its fedmed-sb-* kernels finished); kept once true."""
    acc = st['accounts'][user]
    if not acc.get('sb_ready') and token:
        acc['sb_ready'] = all(status(token, user, k) == 'COMPLETE' for k in SB_KERNELS)
    return bool(acc.get('sb_ready'))


def may_run(e, user):
    """Whether this account may run e: no account named, that one, or one of a list (S-B: the hosts of its data)."""
    a = EXPS[e]['account']
    return a is None or a == user or (isinstance(a, list) and user in a)


def pick(st, user, token=None, hours=12.0, now=None, users=None):
    """Experiments for this account's next session of `hours`. nnU-Net, the longest chain of sessions, comes first and
    takes a whole session: it continues in the account that holds its state whenever that account can run it, and
    otherwise moves to this account if this one holds its preprocessed data. Then this account's unfinished experiments
    (their state lives here), then unfinished ones whose own account cannot continue them now (too little quota left
    for their next stage, or busy with another session: start_session carries their state here; on 16 Nov twelve main
    runs paused in short sessions would otherwise have waited days for the weekly reset), then waiting ones by
    priority; two per GPU for evaluation-only experiments, one otherwise.
    users: the accounts the scheduler runs (an account outside them cannot run nnU-Net)."""
    now = now or time.time()
    nn, home = st['exps']['nnUNet'], nnunet_home(st)
    running = {e for a in st['accounts'].values() if a.get('running') for e in a['running']['exps']}
    nn_need, a = max(NN_MIN_H, session_need('nnUNet')), st['accounts'].get(home)
    home_can = (a is not None and (users is None or home in users) and not a.get('running')
                and now > a.get('cooldown', 0) and session_hours(a, now) >= nn_need)
    waits = lambda e: now - st['exps'][e].get('carry_failed', 0) < 2 * 3600  # its state could not be carried over
    if (nn['status'] in ('pending', 'active') and 'nnUNet' not in running and hours >= nn_need and not waits('nnUNet')
            and (home in (None, user) or not home_can) and nn_ready(st, user, token)):
        return {'nnUNet': 0}
    if now < st['accounts'].get(user, {}).get('nnunet_only_until', 0):  # this account's quota is kept for nnU-Net
        return {}
    fits = lambda e: e != 'nnUNet' and session_need(e) <= hours and not waits(e)  # else nothing to do in the session
    mine = [e for e in PRIORITY if fits(e) and st['exps'][e]['account'] == user and st['exps'][e]['status'] == 'active']
    ready = lambda e: all(st['exps'][a]['status'] == 'done' for a in EXPS[e]['after']) and may_run(e, user)
    current = st['accounts'].get(user, {}).get('code') == CODE_VERSION  # Phase 2 needs this account to hold today's code
    has_data = lambda e: {'sb': sb_ready, 'nnunet': nn_ready}.get(EXPS[e]['data'], lambda *_: True)(st, user, token)

    def stranded(e):
        x = st['exps'][e]
        home = st['accounts'].get(x.get('kernel_user') or x['account'])
        return (x['status'] == 'active' and x['account'] != user and e not in running and may_run(e, user)
                and (EXPS[e]['phase'] == 1 or current)
                and (home is None or bool(home.get('running')) or session_hours(home, now) < session_need(e)))
    moved = [e for e in PRIORITY if fits(e) and stranded(e) and has_data(e)]
    free = [e for e in PRIORITY if fits(e) and st['exps'][e]['status'] == 'pending' and ready(e)
            and (EXPS[e]['phase'] == 1 or current) and not st['exps'][e].get('hold')  # hold: set by hand, waits for a review
            and hours >= EXPS[e].get('min_hours', 0) and has_data(e)]
    chosen, gpus = [], [[], []]
    for e in mine + moved + free:
        for g in gpus:
            if not g or (len(g) == 1 and g[0] in EVAL_ONLY and e in EVAL_ONLY):
                g.append(e)
                chosen.append(e)
                break
        if all(g and not (len(g) == 1 and g[0] in EVAL_ONLY) for g in gpus):
            break
    return {e: k for k, g in enumerate(gpus) for e in g}


def dataset_version(token, user, slug=STATE_DATASET):
    """(status, version number) of this account's dataset `slug`, or None if it does not exist yet."""
    m = re.search(r'\{.*\}', kg(token, 'datasets', 'status', f'{user}/{slug}', '--format', 'json', check=False))
    return (json.loads(m.group(0))['status'], json.loads(m.group(0))['current_version_number']) if m else None


def carry_state(items, toks, user, token, work=RESULTS / '_carry'):
    """Copy the states [(experiment, account, session)] from those sessions' outputs into one new version of this
    account's private STATE_DATASET (a <experiment>.state tar each: an extension Kaggle stores as it is), and wait until
    Kaggle has processed it. work: a short path, as the CLI names its upload state after it (Windows: 260 characters)."""
    shutil.rmtree(work, ignore_errors=True)
    up, tmp = work / 'up', work / 'tmp'
    (tmp / '.kaggle' / 'uploads').mkdir(parents=True)
    up.mkdir()
    for e, src_user, kernel in items:
        kg(toks[src_user], 'kernels', 'output', f'{src_user}/{kernel}', '-p', str(work / 'out'), '--file-pattern',
           rf'^results/{e}/(?!.*(checkpoint_best\.pth|\.tmp)$)', check=False, timeout=DOWNLOAD_TIMEOUT)  # nnU-Net's best: unused
        src = work / 'out' / 'results' / e
        info = json.loads((src / 'status.json').read_text(encoding='utf-8')) if (src / 'status.json').exists() else {}
        if kernel not in info.get('sessions', []) or (EXPS[e]['kind'] == 'nnunet' and not any(src.rglob('checkpoint_*.pth'))):
            raise RuntimeError(f'{src_user}/{kernel} holds no complete state of {e}')
        (src / 'carried_from.txt').write_text(f'{src_user}/{kernel}', encoding='utf-8')
        with tarfile.open(up / f'{e}.state', 'w') as tar:
            tar.add(src, arcname=f'results/{e}')
    (up / 'dataset-metadata.json').write_text(json.dumps(dict(title=STATE_DATASET, id=f'{user}/{STATE_DATASET}',
                                                              licenses=[dict(name='CC-BY-4.0')])), encoding='utf-8')
    old = dataset_version(token, user)
    note = ', '.join(f'{e} from {u}/{k}' for e, u, k in items)
    args = ['datasets', 'version', '-p', str(up), '-m', note, '-d'] if old else ['datasets', 'create', '-p', str(up)]
    out = kg(token, *args, check=False, env=dict(TEMP=str(tmp.resolve()), TMP=str(tmp.resolve())), timeout=4 * 3600)
    if 'is being created' not in out:  # the CLI exits 0 even when an upload fails
        raise RuntimeError(f'upload failed: {out.strip()[-300:]}')
    deadline = time.time() + 3600
    while (got := dataset_version(token, user)) is None or got[0] != 'ready' or (old and got[1] <= old[1]):
        if time.time() > deadline:
            raise RuntimeError(f'{user}/{STATE_DATASET} is not ready an hour after the upload: {got}')
        time.sleep(30)
    size = sum(p.stat().st_size for p in up.glob('*.state'))
    shutil.rmtree(work, ignore_errors=True)
    print(time.strftime('%m-%d %H:%M'), user, f'carried over: {note} ({size / 1e9:.2f} GB, version {got[1]})', flush=True)


def account_ready(user, token):
    """Whether this account holds what a session attaches: the code and CT kernels' outputs and the prepared dataset."""
    return (all(status(token, user, k) == 'COMPLETE' for k in [CODE_KERNEL, *CT_KERNELS])
            and (dataset_version(token, user, PREPARED) or ('',))[0] == 'ready')


def start_session(st, user, token, toks=None):
    acc = st['accounts'].setdefault(user, dict(next=1, running=None, cooldown=0))
    if not acc.get('ready'):  # a new account: only once `setup` has finished there (kept once true)
        acc['ready'] = account_ready(user, token)
        if not acc['ready']:
            print(time.strftime('%m-%d %H:%M'), user, 'not set up yet (kaggle_notebook.py setup); next look in 30 min', flush=True)
            acc['cooldown'] = time.time() + 1800
            return False
    hours = session_hours(acc, time.time())
    if not hours:
        acc['cooldown'] = quota_recheck(time.time())  # quota used up: look again soon, and right at the weekly reset
        return False
    if needs_code(st, user):  # Phase 2 waits: today's code first, so either GPU of this session can take it
        try:
            update_code(st, user, token)
        except Exception as err:  # never block this account's Phase 1 work: Phase 2 just waits for the next try
            print(time.strftime('%m-%d %H:%M'), user, f'code update failed, Phase 2 waits: {err}', flush=True)
    gpu_of = pick(st, user, token, hours, users=toks)
    if not gpu_of:
        return False
    slug = f"fedmed-s{acc['next']:03d}"
    exps, inputs, carry = {}, [], []
    for e, g in gpu_of.items():
        x = st['exps'][e]
        home = x.get('kernel_user') or x['account']
        if x['kernel'] and (home != user or x.get('carry')):  # nnU-Net moving here, or a session that ended in an error
            carry.append((e, home, x['kernel']))
            exps[e] = dict(gpu=g, set=resolve_sets(e), state=f"continues from {home}/{x['kernel']} (carried over)",
                           expect=f"{home}/{x['kernel']}")
            continue
        exps[e] = dict(gpu=g, set=resolve_sets(e), state=f"continues from {x['kernel']}" if x['kernel'] else 'new',
                       expect=x['kernel'])
        if x['kernel'] and x['kernel'] not in inputs:
            inputs.append(x['kernel'])
    if carry:
        try:
            carry_state(carry, toks, user, token)
        except Exception as err:  # keep scheduling: these experiments wait 2 hours, this account runs others
            print(time.strftime('%m-%d %H:%M'), user, f'could not carry {[c[0] for c in carry]} over: {err}', flush=True)
            for e, _, _ in carry:
                st['exps'][e]['carry_failed'] = time.time()
            return start_session(st, user, token, toks)
    datasets = [f'{user}/{STATE_DATASET}'] if carry else []
    out = kg(token, 'kernels', 'push', '-p', str(write_job(user, slug, exps, inputs, hours, datasets)), check=False)
    print(time.strftime('%m-%d %H:%M'), user, slug, list(exps), f'{hours:.1f} h',
          out.strip().splitlines()[-1] if out.strip() else '', flush=True)
    if 'successfully pushed' not in out:
        acc['cooldown'] = time.time() + 3600
        return False
    acc['next'] += 1
    acc['running'] = dict(kernel=slug, exps=list(exps), pushed=time.time(), hours=hours)
    for e in exps:
        st['exps'][e].update(account=user, status='active')
    return True


def finish_session(st, user, token):
    acc = st['accounts'][user]
    run = acc['running']
    s = status(token, user, run['kernel'])
    if s in ('QUEUED', 'RUNNING', 'UNKNOWN', 'NEW'):
        return
    tmp = RESULTS / '_download' / run['kernel']
    if tmp.exists():
        shutil.rmtree(tmp)
    kg(token, 'kernels', 'output', f"{user}/{run['kernel']}", '-p', str(tmp), '--file-pattern', r'^results/(?!.*(state\.pt|\.pth)$)',
       check=False, timeout=DOWNLOAD_TIMEOUT)
    log = ''.join(p.read_text(encoding='utf-8', errors='replace') for p in tmp.glob('*.log')) if tmp.exists() else ''
    if not log:  # the CLI fetches the session log last: without it the download broke off and must not read as lost work
        raise RuntimeError(f"{user}/{run['kernel']}: the output download is incomplete")
    end = min(time.time(), run['pushed'] + (run.get('hours', 12.0) + 0.5) * 3600)  # a late finish (scheduler down) is not GPU time
    acc['gpu_log'] = [span for span in acc.get('gpu_log', []) if span[1] > time.time() - 8 * 86400] + [[run['pushed'], end]]
    if s != 'COMPLETE' and 'quota' in log.lower() and time.time() - run['pushed'] < 3600:
        print(time.strftime('%m-%d %H:%M'), user, 'GPU quota used up; next try in 6 h', flush=True)
        acc['cooldown'] = time.time() + 6 * 3600
        for e in run['exps']:
            x = st['exps'][e]
            x['status'] = 'active' if x['kernel'] else 'pending'
            x['account'] = x['account'] if x['kernel'] else None
        acc['running'] = None
        return
    for e in run['exps']:
        x = st['exps'][e]
        src = tmp / 'results' / e
        info = json.loads((src / 'status.json').read_text(encoding='utf-8')) if (src / 'status.json').exists() else None
        if info and run['kernel'] in info.get('sessions', []):  # this session wrote it: its output carries the state
            dst = RESULTS / e
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            # Kaggle cannot attach the output of a session that ended in an error: such a state is carried over instead
            x.update(kernel=run['kernel'], kernel_user=user, carry=s != 'COMPLETE', sessions=x['sessions'] + 1)
            if info.get('error'):
                x['errors'] += 1
            x['status'] = 'done' if info['done'] else ('failed' if x['errors'] >= 2 else 'active')
        else:  # the session died before saving: retry from the previous state
            x['errors'] += 1
            x['status'] = 'failed' if x['errors'] >= 2 else ('active' if x['kernel'] else 'pending')
            x['account'] = x['account'] if x['kernel'] else None
        print(time.strftime('%m-%d %H:%M'), user, run['kernel'], s, e, x['status'], flush=True)
    acc['running'] = None


def guarded(st, step, *args):
    """One scheduler step; an unexpected error is logged and undoes the step's changes, so it is tried again next round
    while the other accounts go on."""
    before = json.loads(json.dumps(st))
    try:
        step(st, *args)
        return True
    except Exception:
        print(time.strftime('%m-%d %H:%M'), f'{step.__name__}{args[:1]} failed; trying again next round', flush=True)
        traceback.print_exc()
        st.clear()
        st.update(before)
        return False


def single_scheduler():
    """An exclusive lock on results/phase1/scheduler.lock for as long as this process runs: a second scheduler (from
    VS Code, a terminal or another session) would start duplicate Kaggle sessions. The OS frees it when the process ends."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = open(RESULTS / 'scheduler.lock', 'a+')
    try:
        if os.name == 'nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit('another scheduler is already running on this computer (results/phase1/scheduler.lock)')
    return f


def schedule(once=False):
    """Finish ended sessions and start new ones, every 5 minutes until all experiments are done (once: one pass)."""
    lock = single_scheduler()  # held until the process ends
    toks = accounts()
    if not toks:
        raise SystemExit('set FEDMED_ACCOUNTS=user1=token1;user2=token2')
    if not once:
        print(time.strftime('%F %T'), 'scheduler started:', ', '.join(toks), flush=True)
    while True:
        st, ok = load_state(), True
        for user, token in toks.items():  # first every finished session, so that nnU-Net sees which accounts are free
            acc = st['accounts'].setdefault(user, dict(next=1, running=None, cooldown=0))
            if acc['running']:
                ok &= guarded(st, finish_session, user, token)
        save_state(st)
        idle = [u for u in toks if not st['accounts'][u]['running'] and time.time() > st['accounts'][u]['cooldown']]
        for user in idle:  # before any start: pick() weighs the quota of nnU-Net's own account too
            st['accounts'][user]['kaggle_left'] = kaggle_hours_left(toks[user])
        for user in idle:
            ok &= guarded(st, start_session, user, toks[user], toks)
            save_state(st)
        left = [e for e, x in st['exps'].items() if x['status'] not in ('done', 'failed')]
        if not left and not any(a['running'] for a in st['accounts'].values()):
            print('all experiments finished:', {e: x['status'] for e, x in st['exps'].items()}, flush=True)
            return
        if once:  # a heartbeat in scheduler.log: the pass ran and saw every account
            print(time.strftime('%m-%d %H:%M'), 'pass:', '; '.join(
                f"{u} {(st['accounts'][u]['running'] or {}).get('kernel', 'idle')}" for u in toks), flush=True)
            if not ok:  # the GitHub Actions run fails, and GitHub emails the repository owner
                raise SystemExit('a scheduler step failed (see above); the next pass tries it again')
            return
        time.sleep(300)


def show_logs(lines=25):
    """The last lines of every account's running session (Kaggle streams a running session's log only with -f)."""
    st = load_state()
    for user, token in accounts().items():
        run = (st['accounts'].get(user) or {}).get('running')
        if not run:
            print(f'== {user}: no session')
            continue
        try:  # -f streams from the start of the session, then follows: keep what arrives in 60 s
            out = subprocess.run(['kaggle', '-W', 'kernels', 'logs', '-f', f"{user}/{run['kernel']}"], capture_output=True,
                                 text=True, encoding='utf-8', errors='replace', timeout=60,
                                 env={**os.environ, 'KAGGLE_API_TOKEN': token, 'PYTHONUTF8': '1'}).stdout
        except subprocess.TimeoutExpired as ex:
            out = ex.stdout.decode('utf-8', 'replace') if isinstance(ex.stdout, bytes) else (ex.stdout or '')
        text = []
        for line in out.splitlines():
            try:
                text += json.loads(line.rstrip(',')).get('data', '').splitlines()
            except (ValueError, AttributeError):
                text.append(line)
        text = [t for t in text if t.strip() and 'Warning: Looks like' not in t]
        print(f"== {user}/{run['kernel']} {status(token, user, run['kernel'])}")
        print('\n'.join(text[-lines:]), flush=True)


class Tee:
    """Writes to several streams: `run` keeps its record in scheduler.log whatever terminal it runs in."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for x in self.streams:
            x.write(s)
            x.flush()

    def flush(self):
        for x in self.streams:
            x.flush()


def show_status():
    st = load_state()
    for e in PRIORITY:
        x = st['exps'][e]
        print(f"{e:22s} {x['status']:8s} account={x['account']} last={x['kernel']} sessions={x['sessions']} errors={x['errors']}")
    now = time.time()
    for user, acc in st['accounts'].items():
        used = gpu_hours(acc, now) + ((now - acc['running']['pushed']) / 3600 if acc['running'] else 0)
        print(user, 'running', acc['running'], 'cooldown until', time.strftime('%m-%d %H:%M', time.localtime(acc['cooldown'])),
              f'| GPU hours in the last 7 days {used:.1f} of {QUOTA_H:.0f}', '| nnU-Net data' if acc.get('nnunet_ready') else '',
              f"| Kaggle: {acc['kaggle_left']:.1f} h left at the last start" if acc.get('kaggle_left') is not None else '')
    print('nnU-Net state lives in', nnunet_home(st))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['setup', 'run', 'tick', 'build', 'status', 'logs', 'push-code', 'nnunet-setup'])
    ap.add_argument('names', nargs='*', help='setup / push-code: account; build: experiments (GPU 0, then GPU 1)')
    a = ap.parse_args()
    if a.action == 'run':
        RESULTS.mkdir(parents=True, exist_ok=True)
        log = open(RESULTS / 'scheduler.log', 'a', encoding='utf-8')
        sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    if a.action in ('run', 'tick'):
        return schedule(once=a.action == 'tick')
    if a.action == 'status':
        return show_status()
    if a.action == 'logs':
        return show_logs()
    if a.action == 'build':
        exps = {e: dict(gpu=k % 2, set=resolve_sets(e), state='new') for k, e in enumerate(a.names)}
        return print(write_job('local', 'fedmed-test', exps, []) / 'notebook.ipynb')
    toks = accounts()
    missing = [u for u in a.names if u not in toks]
    if missing:
        raise SystemExit(f'no token for {missing}; accounts with tokens: {sorted(toks)}')
    for user in a.names:
        {'setup': setup, 'push-code': push_code, 'nnunet-setup': nnunet_setup}[a.action](user, toks[user])
    for user in a.names if a.action != 'nnunet-setup' else []:
        wait_ready(user, toks[user])


if __name__ == '__main__':
    main()
