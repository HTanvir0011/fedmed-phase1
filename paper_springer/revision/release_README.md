# FedCLASP: code, splits and per-patient results (anonymised copy for review)

Code and data behind the manuscript under review: a self-prompting federated SAM (ViT-B with LoRA) for whole-body CT
with partial labels, evaluated in two federations. S-A splits TotalSegmentator v3.0.0 into sites by institute; S-B
treats four public CT datasets as four sites. Account names and local paths are removed (last section); the code is
otherwise the code that produced the results.

## Contents

| Path | Contents |
|---|---|
| `fedmed_lora/`, `train.py`, `evaluate.py`, `predict.py` | The model (SAM ViT-B with LoRA, class tokens, presence and localisation head), centralised, local and federated training (FedAvg, FedProx, label-aware aggregation, loss reweighting, distillation, the personalised and partial-label baselines), and evaluation (Dice, NSD at 3 mm, HD95) with automatic, true-box and 3D-box prompts |
| `prepare_data.py`, `fetch_sb.py`, `fetch_ct.py` | Data preparation: the TotalSegmentator audit, merged label maps and split (S-A); the AMOS, KiTS23 and Pediatric-CT-SEG packages, their label mapping and the S-B merge |
| `totalseg_predict.py`, `nnunet_prepare.py` | Reference models: the public TotalSegmentator (v2.18) and an nnU-Net (ResEnc-M) trained centrally on our split |
| `phase1_summary.py`, `phase2_*.py`, `paper_springer/analysis_scripts/` | Statistics and failure analysis behind the tables (below) |
| `paper_springer/figures_src/` | The scripts that write the table bodies and data figures of the manuscript and the supplement |
| `configs/` | `default.yaml` (every hyperparameter), the run matrices of both federations, `label_sets/` (label protocols, the label mapping of the S-B datasets, anatomical groups) |
| `data/` | Site assignment, splits, scan metadata |
| `results/` | Per-scan, per-structure metrics of every run and evaluation, per-patient means, and the result tables |
| `kaggle_notebook.py`, `kaggle_run.py`, `run_scheduler.ps1` | How the runs were executed: Kaggle notebooks (2 x T4 GPUs) built and scheduled from the run matrices |
| `tests/` | pytest suite |

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

## Data

The four datasets are public and are not redistributed here:
TotalSegmentator v3.0.0 (https://doi.org/10.5281/zenodo.22688904, CC BY 4.0),
AMOS (https://doi.org/10.5281/zenodo.7155725),
KiTS23 (https://github.com/neheller/kits23) and
Pediatric-CT-SEG (https://doi.org/10.7937/TCIA.X0H0-1706).

S-A: unzip TotalSegmentator into `data/TotalSegmentator_v3`, then

```bash
python prepare_data.py --root data/TotalSegmentator_v3 --out data/prepared --workers 8
```

writes the merged label maps and the `splits.json`, `subjects.csv`, `class_stats.csv` and audit (`audit.md`) included
here. S-B: `python fetch_sb.py kits23|amos|pediatric --classes data/prepared/classes.json --out <dir>` downloads one
dataset, maps its labels onto the TotalSegmentator classes (`configs/label_sets/sb_maps.yaml`) and packages it the way
`prepare_data.py` packages TotalSegmentator; `fetch_sb.merge` joins the packages with TotalSegmentator (docstring of
`fetch_sb.py`). On Kaggle, `fetch_ct.py` read the CT volumes straight from the TotalSegmentator zip; set
`TOTALSEG_ZIP_URL` to the zip's download URL to use it.

## Sites, label protocols and splits

- `data/sites_SA.json`, `data/sites_SB.json`: the site of every scan (`site_of`) and the structures each site annotates
  (`label_sets`), as `train.py` wrote them for the main FedCLASP runs (protocol P1 in S-A; each dataset's own labels in
  S-B). S-A has one site per TotalSegmentator institute, with institutes of fewer than 20 test patients merged into
  `other`; S-B has one site per dataset.
- `configs/label_sets/`: the label protocols (`sa_p1` to `sa_p4`, `sb`, `sb_p2`), the label mapping of the S-B datasets
  (`sb_maps.yaml`) and the anatomical groups (`groups.yaml`).
- `data/prepared/splits.json`, `data/prepared/subjects.csv`: the S-A split (seed 0) and the metadata of every scan.
- `data/sb_split.csv`: the S-B split. TotalSegmentator scans keep their S-A split; the other datasets are split 70/10/20
  by the seeded permutation of `fetch_sb.write_index`. The file is rebuilt from that rule and checked against the 339
  test scans that the S-B evaluations scored.
- `data/totalseg_v201_meta.csv`: the TotalSegmentator v2.0.1 split. Our test scans in its test split (65) are the
  scans the public TotalSegmentator model was not trained on.
- `results/revision/duplicates/`: the candidate duplicate patients (`pairs.csv`, `test_scans_with_twin.txt`).

## Training and evaluation

Every run is one entry of a run matrix, `configs/phase2_sa_runs.yaml` (S-A) or `configs/phase2_sb_runs.yaml` (S-B):
the matrix's `common` overrides (in S-A also `main_fixes`), the arm's `sets` and the seed. FedCLASP on S-A, seed 0:

```bash
python train.py --mode federated --out runs/SA_fedclasp_s0 --set model.checkpoint=facebook/sam-vit-base \
    model.class_tokens=117 model.decoder_lora_rank=4 "prompt.mix={tight: 0.4, shift: 0.2, loose: 0.2, none: 0.2}" \
    prompt.shift_px=20 federated.label_sets=configs/label_sets/sa_p1.yaml \
    model.presence=true model.locate=true model.presence_queries=true train.head_lr_mult=3 \
    train.max_steps=20000 train.keep=last prompt.presence_threshold=0.3 \
    federated.aggregate=label_aware federated.reweight=true federated.distill=0.5 train.seed=0
python evaluate.py --run runs/SA_fedclasp_s0 --split test --prompts auto oracle box3d
```

`kaggle_notebook.py` (function `argv`) builds these commands for every run of the matrices.

## Analysis

| Script | What it computes |
|---|---|
| `phase2_summary.py` | S-A: every arm's automatic, true-box and 3D-box Dice and NSD, annotated against not annotated structures, paired tests with Holm correction |
| `phase2_sb_stats.py` | S-B: main table, per-site table and paired contrasts |
| `phase2_dx_stats.py` | Where automatic mode loses Dice: presence and boxes replaced by the truth |
| `phase2_confusion.py` | Where automatic mode's masks land: the right structure, a neighbouring level, the twin, another structure, background |
| `phase2_grad.py` | Gradient alignment between the sites that annotate the same structure |
| `phase1_summary.py` | The LoRA placement, rank and full fine-tuning runs of the supplement |
| `paper_springer/analysis_scripts/` | Later analyses: SAM with boxes from 3D models (`b3d_*`, `crit3`), the compute-matched, P2 and P4 arms (`new_arms`, `p4_cm_arms`, `sb_p2_arms`), the tables added in revision (`rv_tables`), the duplicate-patient check (`rv_duplicates`), GPU hours (`gpu_used`) |

The scripts read the results tree that `train.py` and `evaluate.py` write (`results/<folder>/<run>/...`); this copy holds
its metrics in compact form.

## Results

- `results/<folder>/metrics_volume.csv.gz`: one row per run, prompt mode, test scan (validation scan for the pilots)
  and structure, with `run`, `mode`, `subject`, `site`, `class_id`, `gt_voxels`, `pred_voxels`, `dice` and `nsd`
  (3 mm), rounded to 4 decimals. `phase1` holds every
  trained model evaluated with its run matrix's prompts; the `phase2_*` folders and `revision` hold the later
  evaluations of the same models (other prompt modes, the 3D baselines' boxes, all 339 S-B test scans). Class names:
  `data/prepared/classes.json`.
- `results/per_patient.csv.gz`: the per-patient values that the paired tests use: for each run, mode and scan, the
  mean Dice and NSD over the structures present in the scan (`gt_voxels` > 0), as `phase2_summary.patient` computes them.
- `results/phase2_*/`, `results/revision/`: the tables (CSV, Markdown) the analysis scripts wrote.

## Removed for anonymity, or for size

- Kaggle account names: `hosts` in `configs/phase2_sb_runs.yaml` (now `account1` to `account9`) and the default user of
  `kaggle_run.py` (set `KAGGLE_USER`).
- The download URL of the dataset mirror in `fetch_ct.py` (set `TOTALSEG_ZIP_URL`).
- Run logs and per-run configuration files, which record the accounts' dataset paths. Every run's settings follow from
  the run matrices and `configs/default.yaml`.
- Model weights, predicted label maps and the prepared label maps (`prepare_data.py` and `fetch_sb.py` rebuild these).
