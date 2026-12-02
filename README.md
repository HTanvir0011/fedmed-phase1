# FedMed-LoRA and FedCLASP: federated SAM for whole-body CT

Phase 1 reproduces **FedMed-LoRA** (Zhou et al., *Complex & Intelligent Systems*, 2026,
[doi:10.1007/s40747-026-02548-1](https://doi.org/10.1007/s40747-026-02548-1)), a frozen SAM image encoder with LoRA
on the attention Q/V projections and both MLP linears, on **TotalSegmentator v3.0.0** (1,939 CTs, all **117
structures**). Phase 2 builds **FedCLASP**, a federated self-prompting SAM for partially labelled CT, and benchmarks it
against 11 baselines and two federated 3D nnU-Nets in a simulated and a real federation.

**Start with [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)**: status, rules, data, methods, results and infrastructure.

## Status (2026-12-02)

| Item | State |
|---|---|
| Experiments | All finished (Phase 1, Phase 2, revision diagnostics and controls, 3D baselines), three seeds each |
| Paper | Springer Nature package in `paper_springer/` (manuscript, supplement, LaTeX zip, cover letter); author details still to fill |
| Tests | 94 pytest tests (`python -m pytest tests --basetemp <writable dir>`) |

## Repository layout

| Path | Contents |
|---|---|
| `*.py` (root), `fedmed_lora/` | Training, evaluation, data preparation, Kaggle scheduler, nnU-Net, analysis scripts (kept at the root: imports and the Kaggle code bundle use these paths) |
| `configs/` | Hyperparameters, run matrices, label sets |
| `tests/` | pytest suite |
| `results/phase1/<run>/` | Every run's config, training summary, evaluation tables and figures (all phases; weights and NIfTI excluded) |
| `results/phase2_*/` | Analysis outputs: summary tables, decomposition, error categories, gradients, S-B evaluations |
| `paper_springer/` | Paper sources, figure and table scripts, notes, submission package |
| `docs/` | Proposals and summaries (PDF); `docs/archive/` older drafts |
| `tools/scratchpad_archive/` | Helper scripts used during the runs (Kaggle side kernels, watchers, extra analyses) |

Not in git: `data/`, `checkpoints/`, model weights (`*.pt`), NIfTI volumes and the Kaggle token file.

## Architecture

```mermaid
flowchart LR
  ct["Axial CT slice (HU)"] --> win["3 CT windows -> 3 channels<br/>resize longest physical side to 1024, pad"]
  win --> enc
  subgraph enc["SAM ViT-B image encoder: weights frozen, 12 blocks"]
    direction TB
    qkv["qkv Linear: Q + s·A_Q·B_Q·x, K frozen, V + s·A_V·B_V·x"] --> attn["windowed / global attention, rel-pos"]
    attn --> mlp["lin1 + s·A1·B1 -> GELU -> lin2 + s·A2·B2"]
  end
  enc --> emb["image embedding 256x64x64"]
  box["one box per structure<br/>(oracle / shifted / 3D / user)"] --> pe["prompt encoder (frozen)"]
  emb --> dec["mask decoder (frozen)"]
  pe --> dec
  dec --> up["1 logit map per box -> upsample, crop, resize to slice"]
  up --> lab["argmax over boxes where logit > 0 -> label map"]
```

Pre-norm blocks, residuals, GELU, LayerNorm and every pretrained weight are untouched. Only the LoRA factors train:
**1,032,192 of 94.8M parameters (1.09 %)** at rank 8. That count equals r·(d_in + d_out) summed over the 36
adapted projections, and it is checked in the tests.

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | Phase 1: audit, merge the 117 binary masks into one label map per CT, subject-level splits |
| `train.py` | Centralised training (E0–E4), the federated simulation (FedAvg / FedProx) and the local-only baseline |
| `evaluate.py` | Held-out evaluation with oracle, shifted and 3D-box prompts: 3D and slice-pair metrics, NIfTI, overlays |
| `predict.py` | Inference on a new CT from user-drawn 3D boxes in world (mm) coordinates |
| `benchmark.py` | Speed and peak memory of the configured model on the current GPU (no data needed) |
| `kaggle_run.py` | Runs any of the above as a private Kaggle script kernel and pulls the outputs |
| `kaggle_notebook.py` | Builds and runs the Phase 1 experiments as Kaggle notebooks (cell by cell, figures, results folder) |
| `fetch_ct.py` | Copies the CT volumes from the remote zip into Kaggle kernel outputs |
| `fetch_sb.py` | Scenario S-B data (KiTS23, Pediatric-CT-SEG) fetched inside Kaggle CPU kernels and kept resampled to 1.5 mm, so a dataset fits a kernel's 20 GB output |
| `totalseg_predict.py` | TotalSegmentator 2.18 (released nnU-Net) label maps for the test scans, in our class ids |
| `nnunet_prepare.py` | Our own nnU-Net (ResEnc-M) on our split: plan, preprocess in parts, assemble, train, predict (test CTs above 20M voxels in overlapping parts, joined) |
| `phase1_summary.py` | Executed summary notebook over every finished Phase 1 experiment (tables, figures, tests) |
| `fedmed_lora/` | `data.py` (I/O, preprocessing, prompts), `model.py` (LoRA injection), `metrics.py`, `utils.py` |
| `configs/default.yaml` | Every hyperparameter, with `[paper]` marking values the article reports |

## Workflow

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

### 1. Data (Phase 1, run once)

```bash
python -c "import zipfile; zipfile.ZipFile('data/totalseg_v3/Totalsegmentator_dataset_v300.zip').extractall('data/TotalSegmentator_v3')"
```

```bash
python prepare_data.py --root data/TotalSegmentator_v3 --out data/prepared --workers 8
```

Read `data/prepared/audit.md` before training. It covers formats, grids, orientation, HU range, class frequencies,
missing or misaligned masks, overlaps, split sizes, and whether a patient ID exists to rule out leakage.

### 2. Training and evaluation

```bash
python train.py --out runs/E3_dual
```

```bash
python evaluate.py --run runs/E3_dual --split test --prompts oracle shift10 shift20 shift40 box3d
```

### 3. On Kaggle (2x T4, 16 GB each, 30 GPU-h/week)

Set the token in the shell for the current session only, and never commit it: `$env:KAGGLE_API_TOKEN="..."` in
PowerShell, or `export KAGGLE_API_TOKEN=...` in bash. From Git Bash also set `MSYS_NO_PATHCONV=1`, or `/kaggle/...`
paths get rewritten into Windows paths.

Kaggle never finished processing the 37 GB zip as a dataset, so the data reach Kaggle in two pieces:

- `fedmed-prepared`, a private dataset with the output of `prepare_data.py` (merged label maps, splits, audit; 583 MB),
  uploaded from `data/prepared`.
- the CT volumes, copied straight from the Dropbox mirror of the Zenodo zip by four CPU kernels (`fetch_ct.py` reads
  only the CT members with HTTP range requests and checks each member's CRC). Run once:

```bash
for k in 0 1 2 3; do python kaggle_run.py push fedmed-ct-$k --cpu --no-data -- python fetch_ct.py --part $k --parts 4 --out /kaggle/working/ct; done
```

`kaggle_run.py` attaches both to every kernel it pushes and merges the four CT parts into one folder. Push the code that
the notebooks import (again after every code change):

```bash
python kaggle_run.py push fedmed-code --cpu --no-data -- cp -r . /kaggle/working/code
```

Phase 1 runs as Kaggle session notebooks that `kaggle_notebook.py` builds and schedules over one or more Kaggle
accounts (each account must belong to a different person; Kaggle bans duplicate accounts). Tokens stay in the
environment:

```bash
export FEDMED_ACCOUNTS="user1=token1;user2=token2"
```

```bash
python kaggle_notebook.py setup user2
```

```bash
python kaggle_notebook.py run
```

`setup` gives a new account the prepared data, the four CT kernels and the code kernel. `run` keeps one session per
account going (Kaggle runs one GPU session per account at a time) until every experiment is done; `status` shows where
each experiment is, and restarting `run` is safe (state in `results/phase1/scheduler.json`).

Each session notebook takes one experiment per T4 (two evaluation-only experiments may share one), restores any earlier
state from the session that last ran it, trains until early stopping (resuming across 12-hour sessions from
`run/state.pt`), evaluates every test scan with all five prompt modes when enough session time is left, and saves
tables, figures (7.0 in wide, 300 dpi PNG + PDF) and `status.json`. Every section is a cell followed by its output.
Results are copied to `results/phase1/<experiment>/`.

Our nnU-Net needs its preprocessed data on Kaggle first (about 63 GB, more than one kernel output holds, so six CPU
kernels each preprocess a sixth after a plan kernel has fingerprinted the data and planned ResEnc-M):

```bash
python kaggle_notebook.py nnunet-setup jahidhashan10
```

When every experiment is in, the summary notebook (reproduction with seeds and paired tests, prompt robustness,
federated baselines by site, TotalSegmentator on the 65 test scans it never trained on, efficiency) is built with:

```bash
python phase1_summary.py
```

| Experiments | Runs |
|---|---|
| E0 frozen SAM, MedSAM (boxes), TotalSegmentator 2.18 (automatic) | evaluation only |
| E1 attention-LoRA, E2 MLP-LoRA, E3 Dual-LoRA, E4 Dual-LoRA r4 and r16 | 3 seeds each |
| SAM full fine-tuning (encoder + decoder) | learning-rate pilot (1e-5, 3e-5), then 3 seeds |
| Our nnU-Net v2 (ResEnc-M, 3d_fullres, 1,000 epochs, fold 0 = our train / val split) | one run, both T4s |
| S1 FedAvg and local-only Dual-LoRA over the 3 institute sites | 3 seeds each |

### Measured speed (`benchmark.py`, Dual-LoRA r = 8, 16 box prompts, 1024 x 1024, gradient checkpointing)

| GPU | Train step | Inference / slice | Peak memory | AMP |
|---|---|---|---|---|
| RTX 3050 Laptop 4 GB (power-limited) | 2.78 s | 0.83 s | 1.37 GiB | bf16 |
| Kaggle Tesla T4 (notebook `fedmed-benchmark`, 2026-11-03) | 0.63 s | 0.19 s | 1.37 GiB of 14.6 | fp16 |

In real training on a T4 (pilot run `fedmed-p1-a`, 2026-11-07) a step takes about 0.85 s including data loading,
and a validation over all 178 validation scans (712 slices) about 2.5 minutes. Early stopping, not a fixed budget,
decides how long each run trains; runs longer than a session resume in the next one.

## Experiments

Every run uses the same split, preprocessing, prompt policy, stopping rule and evaluation. Only the named factor changes.

| ID | Question | Command (`train.py --out runs/<ID>` plus) |
|---|---|---|
| E0 | Frozen SAM baseline | `--set model.lora=none` (no training; validation + evaluation only) |
| E1 | Attention-LoRA (Q/V) | `--set model.lora=attn` |
| E2 | MLP-LoRA (lin1 + lin2) | `--set model.lora=mlp` |
| E3 | Dual-LoRA (paper method) | *(defaults)* |
| E4 | Rank sensitivity | `--set model.rank=4 model.alpha=4`, and `model.rank=16 model.alpha=16` |
| E5 | Prompt robustness | evaluation only: the default `--prompts oracle shift10 shift20 shift40 box3d` |
| E6 | Cross-domain | evaluation only: compare `metrics_volume.csv` by `meta_institute` (from `subjects.csv`) |
| E7 | Federated over sites | `--mode federated` (FedAvg, `federated.local_steps` per site per round; add `federated.mu=0.01` for FedProx) and `--mode local` (local-only: every site trains its own model to early stopping). Sites come from meta.csv `institute` |
| Ref | Other models | `--set model.lora=full` (SAM full fine-tuning); MedSAM: see `MEDSAM` in `kaggle_notebook.py`; TotalSegmentator: `totalseg_predict.py`, then `evaluate.py --pred-dir` |

Each evaluation appends a row to `runs/results.csv` with trainable parameters, training hours, peak GPU memory,
volume-level macro Dice and NSD (3 mm), per-patient mean Dice, slice-pair Dice and NSD, and HD95. Every trained model
runs with seeds 0, 1 and 2 (`train.seed`); report mean ± SD.

## Phase 2: FedCLASP (federated, partial labels, automatic)

Design and rationale: `docs/FedCLASP_Proposal.pdf`. Every option is off by default, so Phase 1 runs are unchanged.

| Option | Effect |
|---|---|
| `model.class_tokens=117`, `model.decoder_lora_rank=4` | one learnable token per structure, appended to its prompt; LoRA on Q/V of the 7 decoder attentions |
| `prompt.mix={tight: .4, shift: .2, loose: .2, none: .2}`, `prompt.shift_px=20` | training prompts of mixed quality: tight, shifted, the structure's 3D box, or none (token alone) |
| `federated.label_sets=configs/label_sets/sa_p1.yaml` | partial labels: each site trains and validates only on the structures it annotates (any `--mode`) |
| `federated.aggregate=label_aware` | each class token averaged over the sites that annotate that class only |
| `federated.reweight=true` | each class's loss scaled by 1 / its annotated share (unbiased shared update) |
| `model.presence=true`, `train.lambda_presence=1` | a presence head: each class token (detached: the head never moves the tokens) attends over the slice's image embedding and gives one logit per structure, trained on every structure the site annotates (unannotated: unknown, no loss); mask losses only on prompts with a target |
| `model.locate=true`, `train.lambda_locate=1` | with the presence head: also a coarse 64 x 64 mask per structure (query x pixel features, MaskFormer-style), trained on every annotated structure's share of each grid cell; automatic mode prompts SAM with the box of this coarse mask |
| `model.presence_queries=true`, `train.head_lr_mult=3` | the presence head's own learnable per-class queries, added to the detached class tokens (averaged per class over the sites that annotate it, like the tokens); the head's learning rate times `head_lr_mult` |
| `federated.distill=0.5`, `federated.distill_conf=0.9` | the round's global model distils the structures a site does not annotate (with a presence head: only those it finds with presence > 0.9, never "absent") |
| `federated.local=["*.A"]`, `model.freeze=["*.B"]` | factors kept at each site (personalised models: FedSA-LoRA, IAT) or frozen at a seeded value (FFA-LoRA) |
| `prompt.absent_per_slice=4` | naive baseline: unannotated structures trained as absent |
| `evaluate.py --prompts auto`, `--set prompt.presence_threshold=0.5` | automatic segmentation (self-prompting); needs class tokens; with a presence head only structures above the threshold are decoded, from the box of their coarse mask (model.locate) or of their class token's mask alone |
| `--set prompt.coarse_floor=0.05`, `prompt.auto_3d=true` | automatic mode skips a structure whose coarse mask peaks under the floor (its box would land on noise); auto_3d boxes each structure from its coarse masks stacked over the slices (needs model.locate) |
| `federated.score_site_labels=true` | evaluation (scenario S-B, `configs/phase2_sb_runs.yaml`): a scan is scored only on the structures its own dataset labels (`federated.label_sets`); predictions of the others have no reference there |
| `train.keep=last` | train exactly `train.max_steps` with no early stopping and keep the final model as best.pt (the per-site models too), so every arm is scored after the same budget |

The S-A run matrix (every arm, seed and evaluation) is `configs/phase2_sa_runs.yaml`; label protocols and anatomical
groups are in `configs/label_sets/`. For example, FedCLASP on S-A, seed 0:

    python train.py --out runs/SA_fedclasp_s0 --mode federated --set model.class_tokens=117 model.decoder_lora_rank=4 \
        "prompt.mix={tight: 0.4, shift: 0.2, loose: 0.2, none: 0.2}" prompt.shift_px=20 \
        federated.label_sets=configs/label_sets/sa_p1.yaml federated.aggregate=label_aware federated.reweight=true \
        federated.distill=0.5 train.seed=0
    python evaluate.py --run runs/SA_fedclasp_s0 --prompts auto oracle box3d

## What the paper states vs. what this implementation chose

| Item | Paper | Here (implementation choice unless marked) |
|---|---|---|
| Data | FLARE22, Synapse (abdominal CT) | TotalSegmentator v3, 117 structures, whole body |
| Input | 2D axial CT, 1024 x 1024 | 2D axial, 1024 canvas; volumes reoriented to LPS; in-plane resize by **physical** extent |
| Channels | not described | 3 CT windows as SAM's RGB: soft tissue [-160, 240], lung [-1350, 150], bone [-500, 1300] HU. A single abdominal window would erase lung and bone contrast for 117 structures |
| Backbone | frozen SAM encoder | SAM **ViT-B**; larger SAM sizes do not fit training on a 16 GB T4 at 1024 |
| LoRA placement | Q/V + both MLP linears | same, all 12 blocks (36 modules, names logged in `model_info.json`) |
| Rank / scale / init | not in main text | r = 8, alpha = 8 (s = 1); B Kaiming-uniform, A zeros (ΔW = 0 at start); E4 tests r = 4, 16 |
| Multi-class output | class-specific logits | SAM's decoder returns one mask per prompt, so each structure gets its own box. Label = argmax over the per-box logits wherever the max > 0. A structure without a box cannot be predicted |
| Loss | weighted CE + Dice, weights not given | BCE + soft Dice per box, lambda_CE = lambda_Dice = 1 (untuned; tune on validation) |
| Optimiser | AdamW, lr 1e-4, batch 1, 100 epochs | AdamW 1e-4 constant, weight decay 0.01, batch 1, grad clip 1. A step budget (20k steps or 11 h) with early stopping replaces epochs, which are infeasible for 1939 CTs |
| Precision | INT4 frozen backbone, BF16 LoRA | bf16 (Ampere+) or fp16 + loss scaling (T4/P100) autocast, fp32 master LoRA weights. **INT4 not implemented** |
| Prompts | GT boxes with perturbation, up to 20 px expansion | training: tight GT box per structure + U(0, 20) px per side, at most 16 boxes per slice, specks under 10 px skipped |
| Selection | not stated | best validation mean Dice over (slice, structure) pairs, the paper's aggregation; test split untouched |
| Federated | factor-wise FedAvg; FedProx (mu = 0.01), SCAFFOLD compared | clients = meta.csv `institute`, weights = labelled slices per client, FedAvg on each A and B tensor separately, FedProx via `mu`. **SCAFFOLD not implemented.** Local work in steps, fresh AdamW each round |
| Metrics | DSC, HD95 (slice-organ sample-weighted) | Dice, IoU, precision, recall, HD95 (MedPy convention, mm). Reported both per 3D volume (macro over structures, per-patient mean with bootstrap CI) and per slice-structure pair. Specificity omitted: background dominates it |

## Prompt provenance and empty masks

All evaluation prompts come from the reference masks. `oracle` (per-slice tight box + up to 20 px) is an upper
bound. `shiftN` moves each box coordinate by up to N px. `box3d` is one box per structure for the whole volume, as a
clinician might draw it. None of these is automatic segmentation. `predict.py` accepts real user or localiser boxes.

A pair is evaluated only when the reference structure is non-empty. An empty prediction then scores Dice 0, and
precision and HD95 become NaN (counted as "missed"). Predictions on structures that are absent are counted as
false-positive volumes.

## Limitations

- No independent localiser is trained, so every reported number is prompt-conditioned on reference-derived boxes.
- The TotalSegmentator meta.csv may have no patient ID. If so, scans of one patient could fall into different splits;
  the audit reports this.
- The compute budget is far below the paper's 100 epochs (see `benchmark.py` for speed on your GPU).
- Federated training here is a simulation. Exchanging LoRA factors reduces data movement but is **not a privacy
  guarantee**: there is no differential privacy, secure aggregation or threat model.
- Supplementary material S1–S6 was unavailable, so every value it might fix is a documented choice above.

## Reproducibility checklist

| | |
|---|---|
| Dataset source, licence, version, split manifest | Zenodo 10.5281/zenodo.22688904, CC BY 4.0, v3.0.0; `data/prepared/splits.json` (pending data) |
| Image/mask pairing and class map verified in code | `prepare_data.py` (grid check, binary check); `classes.json`; tests |
| No patient leakage | subject-level split; leakage check in `splits.json` / `audit.md` |
| Checkpoint, channel strategy recorded | config + `model_info.json` |
| Backbone frozen, LoRA receives gradients; Q/V + both MLP layers adapted | tests `test_injection_*`, `test_forward_backward_*` |
| Prompt provenance labelled | `evaluate.py` modes; `summary.json` keeps the provenance text |
| Loss weights, rank, scale, init, optimiser, seeds logged | `config.json` per run |
| Selection on validation only | `train.py` never loads the test split |
| Metrics in mm | HD95 uses voxel spacing |
| FL exchanges only LoRA factors, tensor-aligned | `fedavg()` asserts name/shape alignment; tested |

## Citation

Wasserthal J. et al. *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images.* Radiology: AI,
2023. Data: Zenodo record 22688904, CC BY 4.0. Method: Zhou et al., FedMed-LoRA, Complex & Intelligent Systems, 2026.
