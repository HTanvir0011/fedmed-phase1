# Project context for handover: FedMed-LoRA / FedCLASP (as of 2 December 2026)

This file lets another agent or person take over the project without the earlier conversations. It summarises what was
built, run, found and decided, where everything is, and the rules that must be followed. The code, `results/` and the
files named here are the sources of truth; this file points to them.

**Read first:** sections 1 (status), 2 (rules), 3 (where things are). Everything else is reference.

---

## 1. Status in one page

**Goal.** A Q1 journal paper on federated adaptation of the Segment Anything Model (SAM) for whole-body CT
segmentation (117 structures) when hospitals annotate different structures (partial labels). Target submission:
7 March 2027.

**Stages.**

| Stage | Dates (2026) | What | State |
|---|---|---|---|
| Phase 1 | 3-22 Nov | Reproduction of FedMed-LoRA (SAM ViT-B + dual LoRA; Zhou et al., *Complex & Intelligent Systems* 2026, doi:10.1007/s40747-026-02548-1) on TotalSegmentator v3, box-prompted; plus central nnU-Net and TotalSegmentator references | Done |
| Redesign | 14 Nov | Supervisor found the first Phase 2 idea (BranchFed-LoRA) weak; replaced by **FedCLASP** (Federated Class-token, Label-Aware Self-Prompting) | Done |
| Phase 2 | 14-22 Nov | FedCLASP vs 11 baselines in two federations (S-A simulated, S-B real), automatic (self-prompting) mode | Done |
| Revision | 22 Nov-1 Dec | Supervisor rejected FedCLASP as a method paper (22 Nov). Revision plan + a **decision rule** with 4 criteria; diagnostics, controls, 3D federated baselines | Done: **only criterion C1 met** |
| Paper | 2 Dec | Springer Nature submission package, framed as **benchmark + failure analysis** (the user said "take the best decision") | Built; author TODOs open |

**Right now.**
- Every Kaggle experiment is finished (last one 1 Dec 01:35). Nothing runs on Kaggle.
- The Windows task `FedMed-scheduler` is still enabled but idle ("all experiments finished" every 15 min). The user
  chose "Keep it running". Do not stop or unregister it without asking.
- The paper package is in `paper_springer/` (section 9). The user chose to keep its length (23 pages in the template).
- **Nothing has been committed since `67b98b3` (17 Nov).** About 330 paths are modified or untracked. Commit only when
  the user asks.

**The main scientific finding (what the paper says).** Federated SAM learns *prompted* segmentation well under partial
labels (Dice 0.83 with oracle boxes for every non-personalised federated method), but *automatic* whole-body
segmentation fails at **localisation**: 0.16-0.31 Dice for federated methods (centralised 0.42). Localisation causes
69% of the automatic gap; ribs/vertebrae land on the neighbouring level (also under centralised training). Better
localisers help but do not close the gap with federated components; federated 3D nnU-Nets beat automatic federated SAM
by ~0.25 Dice. FedCLASP's gain over FedAvg (+0.034) disappears at matched compute and reverses in the real federation
(-0.053). Numbers: section 6.

---

## 2. Rules that must be followed

**Security (the user insisted on these; do not relax them).**
- Kaggle tokens live only in `C:\RR AA\kaggle token.txt` (lines `ac_N: KGAT_...`). Never print, copy, commit or quote
  its contents; only account counts and usernames may be shown. Pass it to programs only through the environment:
  `FEDMED_ACCOUNTS_FILE="C:/RR AA/kaggle token.txt"` (scheduler, scripts) or `KAGGLE_API_TOKEN` for a single call.
  Never write tokens to `~/.kaggle`.
- Never read `C:\Thesis new\Kaggle_Token.txt`, `HF_Token.txt` or any other token file. `C:\Thesis new` is the user's
  other project (swintrust4), not part of this one.
- Each Kaggle account belongs to a different person. When listing an account's kernels, show only `fedmed-*` ones.
- The user's e-mail address is private: never put it in files, requests or outputs.

**Permissions.**
- Dataset or file downloads need the user's explicit OK (state file, source, size).
- Deleting Kaggle kernels or datasets needs the user's OK for each action.
- Commit or push only when the user asks; then push in small commits (the PC's uplink drops large pushes).
- Ask before long GPU runs.

**How the user likes to work.**
- "Do not compromise": no shortcuts that weaken the science; use the Kaggle quota fully when experiments are running.
- Status reports as a table: `Account | GPU h left | Running now | Expected end`.
- Local time is Bangladesh, UTC+6. Kaggle's weekly quota resets Saturday 00:00 UTC = 06:00 local.
- Plain, honest reporting: say what failed and what was not checked.
- When the project ends: remind the user to change the Kaggle account passwords and expire the API tokens.

---

## 3. Where things are (repository `C:\RR AA`, branch `phase2-fedclasp`)

| Path | What |
|---|---|
| `train.py` | Centralised, federated (FedAvg + variants) and local training; label-set resolution (`resolve_label_sets`), sites (`assign_sites`) |
| `evaluate.py` | Held-out evaluation: prompt modes oracle, shiftN, box3d, auto, auto_P, auto_B, auto_PB, pred3d; NIfTI, overlays, metrics |
| `fedmed_lora/` | `model.py` (LoRA, class tokens, presence/coarse head, decode), `data.py` (I/O, windows, prompts, targets), `metrics.py`, `utils.py`, `partial3d.py` (3D marginal loss, ConDistFL KL; untracked) |
| `prepare_data.py` | Audit, merged label maps, splits (`data/prepared/`) |
| `kaggle_notebook.py` | The scheduler and the Kaggle session notebooks (`run`, `tick`, `setup <user>`, `nnunet-setup <user>`, `push-code`) |
| `kaggle_run.py` | Runs a script as a private Kaggle kernel; holds `CODE` (files shipped to Kaggle) and `CODE_VERSION` |
| `fetch_ct.py`, `fetch_sb.py` | CT copies into Kaggle kernel outputs; S-B dataset packages (KiTS23, AMOS, Pediatric-CT-SEG) built inside Kaggle |
| `nnunet_prepare.py` | nnU-Net ResEnc-M: plan, preprocess in parts, train (central, or federated `nnUNetTrainer_FedPartial`), predict in parts |
| `totalseg_predict.py`, `predict.py`, `benchmark.py` | TotalSegmentator reference; inference from user boxes; speed test |
| `phase1_summary.py`, `phase2_summary.py`, `phase2_sb_stats.py`, `phase2_dx_stats.py`, `phase2_confusion.py`, `phase2_grad.py` | Analysis: tables and figures (the last four are untracked) |
| `configs/` | `default.yaml`; `phase2_sa_runs.yaml`, `phase2_sb_runs.yaml` (run matrices read by the scheduler); `label_sets/` (groups, sa_p1/p2/p3/p4, sb, sb_maps, sb_p2) |
| `tests/` | pytest suite (94 tests; needs the torch environment). Run with `--basetemp` in a writable folder (the default temp folder is access-denied here) |
| `results/phase1/<run>/` | **Every run of every phase** (historic folder name): `run/` (config.json, best.pt/last.pt, summary.json, sites.json, model_info.json, log.jsonl), `eval/` (metrics_volume.csv, summary.json, nifti/, overlays/), `logs/`, `figures/`, `tables/`; plus `scheduler.json`, `scheduler.log` |
| `results/phase2_*` | Analysis outputs: `phase2_summary` (S-A tables), `phase2_summary_sb(_full, _p2)` (S-B), `phase2_dx` (decomposition, 3D self-prompting, nnU-Net boxes), `phase2_b3f`/`phase2_b3c` (SAM + federated 3D boxes), `phase2_conf` (error categories), `phase2_grad`, `phase2_sbfull*`, `phase2_sbrest`, `phase2_a3d`, `phase2_p3d` |
| `data/` | `TotalSegmentator_v3/Totalsegmentator_dataset_v300/` (local CTs and masks), `prepared/` (labels, splits.json, subjects.csv, classes.json, audit.md) |
| `checkpoints/sam-vit-base` | SAM ViT-B weights (`facebook/sam-vit-base` @ `70c1a07f...`) |
| `docs/` | PDFs: FedCLASP proposal, BranchFed-LoRA proposal (superseded), progress updates, `FedCLASP_Status_Summary.pdf` (2 pages), `FedCLASP_Project_Summary.pdf` (5 pages) |
| `paper/` | Old Word paper draft of 22 Nov (superseded by `paper_springer/`) |
| `paper_springer/` | **Current submission package** (section 9) |
| `tools/scratchpad_archive/` | 62 helper scripts copied from the session's temporary scratchpad (Kaggle side-kernel push/fetch, watchers, status, analysis for P2/P4/compute/criterion 3/3D boxes, PDF builders). Their docstrings say what each does |
| `run_scheduler.ps1` | Starts the scheduler for the Windows task |

Untracked code that produced reported results (commit before publishing a code link): `fedmed_lora/partial3d.py`,
`phase2_confusion.py`, `phase2_dx_stats.py`, `phase2_grad.py`, `phase2_sb_stats.py`, `configs/label_sets/sa_p4.yaml`,
`configs/label_sets/sb_p2.yaml`, and the analysis scripts in `tools/scratchpad_archive/` (`crit3.py`, `new_arms.py`,
`p4_cm_arms.py`, `sb_p2_arms.py`, `b3d_stats.py`, `b3d_miss.py`, `gpu_used.py`).

---

## 4. Data

**TotalSegmentator v3.0.0** (scenario S-A, and the TotalSegmentator site of S-B).
- 1,939 CT scans, 117 structures, natively 1.5 mm isotropic. 44 scans without labelled voxels excluded -> 1,895.
- Split 1,608 train / 178 validation / 109 test. Test = the official test split; validation = a seeded 10% of each
  institution's training scans. No patient ID in the dataset, so each scan counts as one patient.
- Local copy in `data/`; on Kaggle: dataset `<account>/fedmed-prepared` plus CT copies as outputs of kernels
  `fedmed-ct-0..3` on each account (fetch_ct.py reads the dataset zip from its Dropbox URL by HTTP range requests).

**S-A sites** (institution metadata; institutions with < 20 test scans merged):

| Site | Train/val/test | Median age (IQR) | Main vendor | Structures annotated under P1 |
|---|---|---|---|---|
| J (institution J) | 1,050 / 117 / 55 | 64 (53-75) | Siemens 82% | 95: musculoskeletal, brain/cord, thorax, thoracic vessels |
| O (`other`, institutions A-I, K) | 311 / 34 / 29 | 65 (54-73) | Siemens 59% | 42: abdomen, abdominal vessels, thorax, thoracic vessels |
| U (`unknown`, no institution) | 247 / 27 / 25 | 6 (4-9), mostly children | GE 60% | 22: abdomen, abdominal vessels |

Label protocols (`configs/label_sets/`): P1 main (above); P2 disjoint (J 75, O 20, U 22; every structure at one site);
P4 = S-B label structure on S-A sites (J all 117, O the 14 AMOS structures, U the 16 Pediatric-CT-SEG structures).
Six anatomical groups (`groups.yaml`): musculoskeletal 73 (24 ribs, 25 vertebrae), neuro 2, thorax 10, thoracic
vessels 10, abdomen 16, abdominal vessels 6. S-A test scans are always scored on all 117 structures.

**S-B, a real federation of four CT datasets** (mapped to TotalSegmentator class ids; `sb_maps.yaml`, `sb.yaml`):

| Site | Source and licence | Train/val/test | Structures |
|---|---|---|---|
| TotalSegmentator | as above, its own split | 1,608 / 178 / 109 | 117 |
| AMOS (CT, ids <= 500) | Zenodo 7155725, CC BY 4.0 | 210 / 30 / 60 | 14 (prostate/uterus label not mapped) |
| KiTS23 | github.com/neheller/kits23 | 342 / 49 / 98 | 4 (kidney+tumour -> kidney side; cyst -> kidney cyst side) |
| Pediatric-CT-SEG | TCIA, doi:10.7937/TCIA.X0H0-1706, CC BY 4.0 | 251 / 36 / 72 | 16 (RTSTRUCT contours; whole lungs, bones etc. not mapped) |

- External datasets resampled to 1.5 mm (linear CT, nearest labels), split 70/10/20 with a fixed seed per dataset.
- Built on Kaggle as packages by `fetch_sb.py` (kernels `fedmed-sb-kits23`, `fedmed-sb-amos`, `fedmed-sb-ped-0`,
  `fedmed-sb-ped-1`) on the S-B hosts: redoyahmmed, mdfuadurrahmansojib, rafidasharminlubna, tipusultanprince12,
  rashidhasina, figemini, atikahamed55, jahidhashan10, tanvirhossin24231e14. Older, wrong kernels with the same names
  exist on shadmanshahriarmahi, sabikunnaharshorna, tanvirmdmh and parveztohin: never use those as S-B hosts.
- Each S-B test scan is scored only on its own dataset's structures. Main evaluation: 160 scans (40 per site), then the
  remaining 179; final tables use all 339 (338 patients: one paediatric scan has no scored structure).
- S-B P2 (`sb_p2.yaml`): disjoint label sets (TotalSegmentator 97, AMOS 9, Pediatric 7, KiTS 4).

---

## 5. Methods (exact settings: `paper_springer/notes/methods_spec.md`, with code line references)

**Phase 1.** Box-prompted SAM ViT-B; E0 frozen, E1 LoRA attention Q/V, E2 LoRA MLP, E3 dual LoRA (Q/V + both MLP,
rank 8, 1,032,192 parameters), E4 rank 4/16, full fine-tuning, MedSAM; FedAvg and local training of E3 over the three
sites with full labels; references: TotalSegmentator 2.18 and our own central nnU-Net ResEnc-M (1,000 epochs).

**FedCLASP (Phase 2).**
- Backbone: SAM ViT-B, all base weights frozen; encoder LoRA rank 8 on Q, V, MLP lin1/lin2 of all 12 blocks; decoder
  LoRA rank 4 on q, v of the 7 attention modules.
- Class tokens: one 256-d token per structure appended to the decoder's box-corner tokens (token-only prompt = SAM's
  not-a-point embedding).
- Presence and coarse localisation head: class queries (stop-gradient tokens + own offsets) attend over the image
  embedding (1 MHA layer, 8 heads); outputs one presence logit and one 64x64 coarse map per structure.
- Trainable 2,233,345 of 95,969,073 parameters (FFA-LoRA 1,702,913).
- Training: one slice per step, up to 16 prompts; prompt mix tight 0.4 / shifted 0.2 / 3D-extent 0.2 / no box 0.2;
  losses: mask BCE + Dice (non-empty targets), presence BCE on known classes only, coarse 10xBCE + Dice.
- Federated: rounds of 100 local steps per site; AdamW lr 1e-4 (head 3e-4), wd 0.01, clip 1, fp16; weights by labelled
  slices (S-A J 0.709, O 0.195, U 0.096); 20,100 steps = 67 rounds (S-A), 20,000 = 50 rounds (S-B); final model kept.
- FedCLASP adds: label-aware averaging of class tokens (only annotating sites), 1/pi_c loss reweighting
  (P1: w = 2.28 for structures annotated only at O and U), positive-only prompt-space distillation from the round's
  global model (teacher presence > 0.9, weight 0.5, from round 2).
- Automatic inference: presence > 0.3 -> coarse map region (> min(0.5, half peak), peak >= 0.05, >= 10 px) -> box
  +10% -> decode token + box -> argmax -> largest 3D component per structure.

**Compared methods.** Centralised, local, FedAvg, FedProx (mu 0.01), naive (unannotated = absent in presence and
coarse targets), MENU-style (label-aware averaging only), ConDist-style (distillation only), FedSA-LoRA, FFA-LoRA,
IAT (Zhao et al., ICML 2026), FedCLASP without reweighting, compute-matched FedAvg (26,100 steps; FedCLASP trains
1.3x slower: 4.59 vs 3.52 h). **3D baselines:** nnU-Net v2.8.1 ResEnc-M 3d_fullres (patch 112x112x128), federated
over the S-A sites under P1: FedAvg-3D (marginal loss) and ConDistFL-3D; 500 rounds x 80 iterations per site; about
34 h and 48 h per run.

**Analyses.** Diagnostic modes (true presence / true boxes / both) and a Shapley split of the gap; error categories
(right structure, neighbouring rib/vertebra level, left-right twin, another structure, background, missed); localiser
swaps (3D self-prompting; boxes from FedAvg-3D, ConDistFL-3D and the central nnU-Net, prompt mode `pred3d`);
noise-corrected cross-site gradient alignment.

**Statistics.** Dice per patient = mean over structures present in the reference (missed = 0); NSD at 3 mm; tables
show mean +- SD over 3 seeds; paired tests average each patient over seeds, then 1,000-resample percentile bootstrap
95% CI and Wilcoxon signed-rank, Holm within each table. Controls (compute, P2, P4, S-B P2) and 3D-box analyses are
separate Holm families.

**Decision rule** (fixed before the diagnostics and controls): a new-method claim needs all of C1 one error source
>= 60% of the automatic gap; C2 a federated fix closes >= 50%; C3 FedCLASP beats both federated 3D models on structures
not annotated at the scan's site (CI > 0) and is non-inferior overall (CI low > -0.02); C4 FedCLASP non-inferior to
FedAvg on S-B. **Result: C1 met, C2-C4 failed.**

---

## 6. Results (final, 3 seeds; Dice per patient)

**Phase 1** (S-A test, full labels; oracle / shifted 20 px / one 3D box): frozen SAM .732/.695/.426; MedSAM
.699/.602/.389; E1 .879/.694/.553; E2 .889/.712/.576; **E3 .891/.716/.589**; E4 r4 .888/.706/.571, r16
.894/.716/.585; full fine-tuning .902/.728/.597; FedAvg .885/.699/.567; local .891/.713/.579. Automatic references:
central nnU-Net .865; TotalSegmentator .885 (trained on data overlapping this test set; on its 65 unseen scans .928).

**S-A main** (`results/phase2_summary/tables/table2_main.md`): automatic Dice central .418, FedCLASP .305, FedCLASP
w/o reweighting .298, MENU-style .296, ConDist-style .294, local .276, FedAvg .271, FedProx .235, FFA-LoRA .210, IAT
.195, FedSA-LoRA .180, naive .161. Oracle boxes: .831-.835 for every non-personalised federated arm; central .847;
local .750. FedCLASP - FedAvg +0.034 [0.028, 0.040] (Holm p < 1e-14).

**Controls.** Compute-matched FedAvg .323 > FedCLASP by +0.018 [0.013, 0.023]. P2 (disjoint): FedCLASP .247 vs
FedAvg .195, +0.052 [0.047, 0.057]. P4: FedCLASP - FedAvg -0.003 [-0.007, 0.001] (p 0.10); w/o reweighting +0.017.

**Where it fails** (`results/phase2_dx`, `phase2_conf`): FedCLASP auto .305 -> true presence .393 -> true boxes .593
-> both .822 -> oracle .835. Gap .518 = localisation .359 (69%) + presence .159 (31%); FedAvg 67%, central 63%.
Masks: right structure 50.2%, missed 16.3%, neighbouring rib/vertebra 16.6% (41.6% of ribs and vertebrae; 79-84% off
by exactly one level; central 39.6%), another structure 12.3%, background 4.5%.

**Better localisers** (`phase2_dx`, `phase2_b3f`, `phase2_b3c`): 3D self-prompting .341 (7% of the gap); SAM with
FedAvg-3D boxes .514 (40%), with ConDistFL-3D boxes .522 (42%); both below the 3D models alone (.560 +- .002,
.566 +- .005); SAM with central nnU-Net boxes .789 (94%). Criterion 3: FedCLASP auto vs FedAvg-3D -0.255
[-0.278, -0.232], not-annotated -0.228; vs ConDistFL-3D -0.261, -0.229.

**S-B** (339 scans, `results/phase2_summary_sb_full`): local .577, central .557, ConDist-style .420, FedAvg .417,
MENU-style .412, FedCLASP w/o reweighting .399, FedCLASP .364, IAT .351, FedSA-LoRA .325. FedCLASP - FedAvg -0.053
[-0.057, -0.048], negative at every site (KiTS -0.087, Pediatric -0.068, AMOS -0.053, TotalSeg -0.013). S-B P2
(disjoint): FedCLASP +0.084 [0.074, 0.095] over FedAvg (hidden structures +0.106).

**Gradient alignment** (`results/phase2_grad`): median S-A 0.887 (FedAvg) / 0.866 (FedCLASP) vs S-B 0.705 / 0.646;
Mann-Whitney p 0.006 / 0.014.

**Compute.** About 1,575 Kaggle GPU-hours (Phase 1 ~462, Phase 2 training ~745, evaluations and controls ~192, 3D
baselines ~176).

---

## 7. Kaggle infrastructure

**Accounts (16, each a different person):** shadmanshahriarmahi, sabikunnaharshorna, jahidhashan10, parveztohin,
tanvirmdmh, tipusultanprince12, asirintisarsami, atikahamed55, figemini, rashidhasina, ishtiaqueahmed354,
tanvirhossin24231e14, redoyahmmed, mdfuadurrahmansojib, rafidasharminlubna, fazlasaimtanoor.

**Kaggle facts learned the hard way.**
- 30 GPU-h per account per week; the window resets Saturday 00:00 UTC (not rolling). Only running time counts, not time
  in Kaggle's queue. Live quota: `GET /api/v1/kernels/quota` (kagglesdk `get_accelerator_quota_statistics`).
- Sessions: at most 12 h, 2 x T4; at most 2 batch GPU kernels per account at once (a third push is refused).
- Queues can be account-level or Kaggle-wide: before moving a queued job, check whether a fresh push on another account
  starts.
- Kaggle CLI 2.2.4: `kernels logs` shows nothing while a kernel runs; uploads exit 0 even when they fail; set
  `PYTHONUTF8=1` on Windows; the CLI has no timeout (the scheduler wraps it).
- A kernel version that ends in ERROR cannot be attached as an input; CANCEL_ACKNOWLEDGED ones cannot either.
- Kernel output limit 20 GB (`/kaggle/working`); `/tmp` ~970 GB.
- From Git Bash, absolute `/kaggle/...` arguments get rewritten by MSYS: use `MSYS_NO_PATHCONV=1` or keep Kaggle paths
  inside one quoted `bash -c` string.
- "a Kaggle token does not authenticate" happens transiently: retry once.

**The scheduler** (`kaggle_notebook.py run`; Windows task `FedMed-scheduler` -> `run_scheduler.ps1`, headless conhost,
starts at logon and every 15 min if not running).
- State `results/phase1/scheduler.json`, log `results/phase1/scheduler.log`, lock `results/phase1/scheduler.lock`.
- Code reaches Kaggle through each account's `fedmed-code` kernel; `CODE_VERSION` is computed at import, so a code edit
  needs a scheduler restart.
- Safe edit of scheduler.json: `Disable-ScheduledTask FedMed-scheduler`, stop the `python.exe` processes whose command
  line is like `*kaggle_notebook.py run*`, wait until none remain, edit (back up first), then `Enable-` and
  `Start-ScheduledTask`. `python kaggle_notebook.py tick` runs one pass in the foreground.
- To retire it after the project (ask first): `Unregister-ScheduledTask FedMed-scheduler -Confirm:$false`.
- The PC must not sleep while the scheduler works (sleep set to never; on battery the laptop has slept before).
- A GitHub Actions version (private repo `HTanvir0011/fedmed-phase1`) exists but is disabled since 8 Nov.

**Side kernels** (evaluation-only jobs outside the scheduler): scripts in `tools/scratchpad_archive/` (`dx_push.py`,
`dx_fetch.py`, `sb_push.py`, `sb_fetch.py`, `slot_push.py`, `watch3d.py`, `acct_status.py`, `status_now.py`). Their
checkpoint datasets are named `<account>/fedmed-*-ckpt`.

---

## 8. Local environment

- Windows 11 laptop, RTX 3050 4 GB (fine for single-scan inference: about 3 min per scan for FedCLASP).
- Shells: Git Bash (Bash tool) and PowerShell. System Python 3.14 has matplotlib, pandas, python-pptx, python-docx,
  pypdfium2 but **no torch**.
- The torch environment used this session (`nnv` venv: torch 2.14 + CUDA, nibabel, transformers, nnU-Net) lived in the
  session's temporary scratchpad and may be gone. Recreate from `requirements.txt` if needed.
- LaTeX: MiKTeX `pdflatex`/`bibtex` work from Git Bash but **not from a Python subprocess** (it reports an unfinished
  setup there).
- PowerPoint 16 is installed; figures drawn with python-pptx are exported to PDF/PNG through PowerPoint COM.
- pytest needs `--basetemp` pointing to a writable folder.
- Stopping a background Git Bash task may leave its processes running: check `Get-CimInstance Win32_Process` by
  command line and stop leftovers.

---

## 9. The paper (`paper_springer/`)

- **Template:** official Springer Nature `sn-jnl` v3.1 (Dec 2024, downloaded with the user's OK into `_template/`),
  two-column `iicol` option, numbered references (`sn-mathphys-num`).
- **Title:** "Federated adaptation of the Segment Anything Model for whole-body CT: prompted segmentation transfers,
  automatic localisation does not". Framing: benchmark + failure analysis; FedCLASP reported as the strongest 2D
  partial-label variant, with the decision rule shown openly (Table 5).
- **Size:** 23 pages (about 15 IEEE-style pages), ~7,000 words, 9 figures, 5 tables, 63 cited references (73 verified
  entries in `notes/references.bib`). Abstract 248 words. The user decided to keep this length.
- **Submission folder** `paper_springer/submission/`: `FedCLASP_Manuscript.pdf`, `FedCLASP_LaTeX_source.zip` (flat;
  tested in empty folders with the bundled .bbl and with bibtex: 0 errors), `FedCLASP_Supplementary_Information.pdf`
  (5 pages, Tables S1-S7), `FedCLASP_Cover_Letter.docx`, `Figures/` (vector PDF + 600-dpi PNG).
- **Sources:** `manuscript/main.tex` (single source), `supplementary/supplementary.tex`, `figures_src/` (all figure
  and table scripts; Fig. 1 workflow and Fig. 3 architecture drawn with python-pptx, editable `.pptx` next to them;
  Fig. 7 from local inference on test scan s0038 with the FedCLASP seed-0 checkpoint), `notes/` (methods spec,
  reference check report, re-run analysis outputs), `README_SUBMISSION.md` (checklist).
- **Rebuild everything:** `bash paper_springer/figures_src/package.sh`.
- **Still open (authors only):** choose the Springer journal and apply its guidelines; fill all `[TODO]` (authors,
  affiliations, institutional e-mails, ORCIDs, acknowledgements, funding, competing interests, CRediT, code link);
  write the ethics and AI-use statements; commit the code listed in section 3.
- Earlier documents: `docs/FedCLASP_Project_Summary.pdf` (5-page summary), `docs/FedCLASP_Status_Summary.pdf`,
  `paper/` (old Word draft).

---

## 10. Open items and likely next steps

1. User and supervisor confirm the framing and pick the target journal; then apply its format (abstract style,
   reference style, single/double column, declarations headings, blind review).
2. Fill the paper's TODOs; proofread against `PAPER_WRITING_GUIDE_SPRINGER.md` (the user's guide) final checklist.
3. Commit code and results when the user asks (small commits); make the code repository public or anonymised for review.
4. Possible reviewer requests: a natively 3D promptable model (e.g. SAM-Med3D), a larger encoder, more seeds, a
   prospective multi-hospital federation; note that the 3D nnU-Net baselines used default left-right mirroring.
5. Housekeeping when the project ends (ask first): retire the scheduler task, clean up leftover Kaggle kernels/datasets,
   and remind the user to change the Kaggle passwords and expire all API tokens.

---

## 11. More detail

- Claude's project memory (day-by-day logs and decisions): `C:\Users\Asus\.claude\projects\C--RR-AA\memory\`
  (`fedmed-kaggle-setup.md`, `fedclasp-phase2-redesign.md`, `fedclasp-springer-paper.md`,
  `windows-background-task-orphans.md`).
- Full conversation transcripts (very large): `C:\Users\Asus\.claude\projects\C--RR-AA\*.jsonl`.
- Exact method settings with code line numbers: `paper_springer/notes/methods_spec.md`.
- Every number in the paper traces to `results/` files through the scripts in `paper_springer/figures_src/`.
