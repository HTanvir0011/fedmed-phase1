# FedCLASP study: Methods specification (what was run)

**Purpose.** A source-checked record of the settings, losses, protocols and analyses that the code actually ran, for
writing the Methods section. Every statement cites a source: `file:Lnn` (line in the working copy) or a saved run file
and key. Where code and an older document disagree, the code and the saved run configs are used; disagreements are
listed in Section 12. UNKNOWN = not determinable from code, configs or saved run files.

**Provenance.**
- Code: working copy of `C:\RR AA` on 2 Dec 2026, branch `phase2-fedclasp`, HEAD `67b98b3` plus uncommitted edits.
  The uncommitted edits that matter: `train.py` (`!pattern` exclusion in label-set files, `train.py:L436-438`, needed by
  `sb_p2.yaml`), and `evaluate.py` (diagnostic modes `auto_P/auto_B/auto_PB`, `pred3d`, `--skip-volumes`,
  `federated.score_label_sets`). `git diff HEAD -- evaluate.py` shows that the `auto`, `oracle` and `box3d` paths only
  had their mode lists refactored.
- Settings used: `results/phase1/<run>/run/config.json` (written at `train.py:L573` before training starts), plus
  `model_info.json`, `sites.json`, `summary.json` and `log.jsonl` in the same folder. A key missing from config.json
  takes the code default, cited where used.
- Seeds: every arm ran seeds 0, 1 and 2. For every `S*_s1` and `S*_s2` run, config.json differs from its `_s0` twin only
  in `train.seed`, the data paths and `train.deadline` (checked for all of them).
- Phase 2 arms are named `SA_*` (scenario S-A), `SB_*` (S-B) and `SA3D_*` (3D nnU-Net baselines). Phase 1 runs are
  `E*`, `FT_*`, `S1_*`, `MedSAM`, `TotalSeg` and `nnUNet`.

---

## 0. Run inventory

### 0.1 Settings shared by every Phase 2 2D run (`SA_fedclasp_s0/run/config.json`)
- **data:** `windows [[-160,240],[-1350,150],[-500,1300]]`, `pixel_norm imagenet`, `slices_per_volume 8`, `augment true`.
- **model:** `checkpoint facebook/sam-vit-base`, `revision 70c1a07f894ebb5b307fd9eaaee97b9dfc16068f`, `lora dual`,
  `rank 8`, `alpha 8`, `train_decoder false`, `grad_checkpointing false` (from `kaggle_notebook.py:L737`),
  `class_tokens 117`, `decoder_lora_rank 4`, `presence true`, `locate true`, `presence_queries true`.
- **prompt:** `expand_px 20`, `max_prompts 16`, `min_pixels_train 10`,
  `mix {tight 0.4, shift 0.2, loose 0.2, none 0.2}`, `shift_px 20`, `presence_threshold 0.3`.
- **train:** `max_steps 20000`, `keep last`, `lr 1e-4`, `weight_decay 0.01`, `lambda_ce 1`, `lambda_dice 1`,
  `grad_clip 1.0`, `amp auto`, `num_workers 2`, `val_every 2000`, `val_slices 0`, `val_slices_per_volume 4`,
  `select_metric dice_pairs`, `patience 5`, `min_delta 0.001`, `head_lr_mult 3`.
- **federated:** `client_key institute` (S-A) or `dataset` (S-B), `min_test 20`, `local_steps 100`, `mu 0.0`.
  `num_clients 4` is set but only used when the metadata column cannot define sites, which did not happen.
- **Defaults in force because the key is absent from config.json:** `train.lambda_presence` 1.0 (`train.py:L295`),
  `train.lambda_locate` 1.0 (`L298`), `federated.distill_conf` 0.9 (`L243`), `distill_max` 4 (`L252`),
  `distill_min_px` 16 (`L256`), `distill_after` 1 (`L492`), `sor_rho` 0.9 and `sor_eps` 1e-8 (`L500`);
  `model.decoder_lora_alpha` = rank = 4 (`fedmed_lora/model.py:L104`), `model.freeze_seed` 0 (`model.py:L121`);
  `prompt.negatives_per_slice` 0 (`fedmed_lora/data.py:L256`); `prompt.coarse_floor` 0.05 (`evaluate.py:L183`);
  `prompt.auto_3d` and `prompt.presence_smooth_mm` off (`evaluate.py:L184`, `L187`).

### 0.2 Config keys that differ from `SA_fedclasp_s0`
FedCLASP itself is `federated.aggregate=label_aware`, `federated.reweight=true` and `federated.distill=0.5` on
`configs/label_sets/sa_p1.yaml`. Data paths and `train.deadline` are ignored in this table. "FedAvg" in the right-hand
column means that `aggregate`, `reweight` and `distill` are all absent.

| Run (seed 0) | mode | Keys that differ from SA_fedclasp_s0 |
|---|---|---|
| SA_fedavg | federated | FedAvg |
| SA_central | central | FedAvg; `mode=central` |
| SA_local | local | FedAvg; `mode=local` |
| SA_fedprox | federated | FedAvg; `federated.mu=0.01` |
| SA_naive | federated | FedAvg; `prompt.absent_per_slice=4` |
| SA_menu | federated | `reweight` and `distill` absent; `aggregate=label_aware` kept |
| SA_condist | federated | `aggregate` and `reweight` absent; `distill=0.5` kept |
| SA_fedsa | federated | FedAvg; `federated.local=["*.A"]` |
| SA_ffa | federated | FedAvg; `model.freeze=["*.B"]` |
| SA_iat | federated | FedAvg; `federated.local=["vision_encoder.*.B","mask_decoder.*.A"]`, `federated.sor=1e-4` |
| SA_fedclasp_norw | federated | `reweight` absent |
| SA_fedavg_cm | federated | FedAvg; `train.max_steps=26000` |
| SA_fedclasp_p2 | federated | `label_sets=configs/label_sets/sa_p2.yaml` |
| SA_fedavg_p2 | federated | FedAvg; `sa_p2.yaml` |
| SA_fedclasp_p4 | federated | `sa_p4.yaml` |
| SA_fedclasp_norw_p4 | federated | `sa_p4.yaml`; `reweight` absent |
| SA_fedavg_p4 | federated | FedAvg; `sa_p4.yaml` |
| SA_central_p4 | central | FedAvg; `sa_p4.yaml`; `mode=central` |
| SB_fedclasp | federated | `client_key=dataset`, `label_sets=sb.yaml`, `score_site_labels=true` |
| SB_fedavg, SB_central, SB_local, SB_menu, SB_condist, SB_fedclasp_norw, SB_fedsa, SB_iat | as the S-A arm | plus the three S-B keys |
| SB_fedavg_p2, SB_fedclasp_p2, SB_fedclasp_norw_p2, SB_central_p2 | as the S-B arm | `label_sets=sb_p2.yaml`, `score_label_sets=sb.yaml` |

Data paths (all S-A runs): `data.root=/tmp/ct_root`, `data.prepared=/kaggle/input/datasets/<account>/fedmed-prepared`.
Data paths (all S-B runs): `/tmp/sb/root` and `/tmp/sb/prepared`, built in the session by `fetch_sb.py merge`
(`fetch_sb.py:L311-344`).

### 0.3 Budget, measured compute and payload
Sources: `summary.json` keys `steps`, `hours` and `peak_gpu_gb`; `model_info.json` key `trainable_params`; the
`log.jsonl` key `comm_mb_round`. Hours are mean ± SD over 3 seeds of training wall-clock, which includes validation and
excludes test evaluation.

| Arm | Total steps | Rounds | Train h | Peak GPU GB | Trainable params | MB/round |
|---|---|---|---|---|---|---|
| SA_central | 20,000 | – | 3.73 ± 0.36 | 4.60 | 2,233,345 | – |
| SA_local | 3 × 20,000 | – | 9.36 ± 0.69 (sum of sites) | 4.61 | 2,233,345 per site | – |
| SA_fedavg | 20,100 | 67 | 3.52 ± 0.20 | 4.62 | 2,233,345 | 53.6 |
| SA_fedavg_cm | 26,100 | 87 | 4.18 ± 0.14 | 4.62 | 2,233,345 | 53.6 |
| SA_fedprox | 20,100 | 67 | 3.51 ± 0.02 | 4.63 | 2,233,345 | 53.6 |
| SA_naive | 20,100 | 67 | 3.55 ± 0.28 | 4.85 | 2,233,345 | 53.6 |
| SA_menu | 20,100 | 67 | 3.26 ± 0.06 | 4.62 | 2,233,345 | 53.6 |
| SA_condist | 20,100 | 67 | 4.70 ± 0.24 | 5.70 | 2,233,345 | 53.6 |
| SA_fedsa | 20,100 | 67 | 3.37 ± 0.12 | 4.63 | 2,233,345 | 40.99 |
| SA_ffa | 20,100 | 67 | 3.29 ± 0.20 | 3.94 | **1,702,913** | 40.87 |
| SA_iat | 20,100 | 67 | 3.54 ± 0.02 | 4.63 | 2,233,345 | 40.99 |
| SA_fedclasp | 20,100 | 67 | 4.59 ± 0.16 | 5.70 | 2,233,345 | 53.6 |
| SA_fedclasp_norw | 20,100 | 67 | 4.50 ± 0.25 | 5.70 | 2,233,345 | 53.6 |
| SA_fedavg_p2 | 20,100 | 67 | 3.31 ± 0.04 | 4.62 | 2,233,345 | 53.6 |
| SA_fedclasp_p2 | 20,100 | 67 | 4.50 ± 0.21 | 5.70 | 2,233,345 | 53.6 |
| SA_fedavg_p4 | 20,100 | 67 | 3.27 ± 0.07 | 4.62 | 2,233,345 | 53.6 |
| SA_fedclasp_p4 | 20,100 | 67 | 4.01 ± 0.16 | 5.49 | 2,233,345 | 53.6 |
| SA_fedclasp_norw_p4 | 20,100 | 67 | 4.03 ± 0.06 | 5.49 | 2,233,345 | 53.6 |
| SA_central_p4 | 20,000 | – | 3.45 ± 0.07 | 4.60 | 2,233,345 | – |
| SB_central | 20,000 | – | 3.82 ± 0.17 | 4.61 | 2,233,345 | – |
| SB_local | 4 × 20,000 | – | 11.67 ± 0.14 (sum of sites) | 4.61 | 2,233,345 per site | – |
| SB_fedavg | 20,000 | 50 | 3.39 ± 0.03 | 4.65 | 2,233,345 | 71.47 |
| SB_menu | 20,000 | 50 | 3.42 ± 0.07 | 4.65 | 2,233,345 | 71.47 |
| SB_condist | 20,000 | 50 | 4.53 ± 0.09 | 5.53 | 2,233,345 | 71.47 |
| SB_fedclasp | 20,000 | 50 | 4.38 ± 0.27 | 5.53 | 2,233,345 | 71.47 |
| SB_fedclasp_norw | 20,000 | 50 | 4.39 ± 0.17 | 5.53 | 2,233,345 | 71.47 |
| SB_fedsa | 20,000 | 50 | 3.47 ± 0.13 | 4.65 | 2,233,345 | 54.66 |
| SB_iat | 20,000 | 50 | 3.85 ± 0.08 | 4.66 | 2,233,345 | 54.66 |
| SB_fedavg_p2 | 20,000 | 50 | 3.53 ± 0.09 | 4.65 | 2,233,345 | 71.47 |
| SB_fedclasp_p2 | 20,000 | 50 | 4.76 ± 0.09 | 5.74 | 2,233,345 | 71.47 |
| SB_fedclasp_norw_p2 | 20,000 | 50 | 4.86 ± 0.13 | 5.74 | 2,233,345 | 71.47 |
| SB_central_p2 | 20,000 | – | 3.72 ± 0.08 | 4.61 | 2,233,345 | – |

Step counts follow from round structure. A round is `local_steps` (100) × number of sites, and training stops at the
first round boundary at or after `max_steps` (`train.py:L489-529`). S-A therefore has 300 steps per round, giving
67 rounds = 20,100 steps (87 rounds = 26,100 for `_cm`). S-B has 400 steps per round, giving 50 rounds = 20,000. The
logs confirm this (`SA_fedclasp_s0/run/log.jsonl`: last `round` 67 at step 20,100; `SA_fedavg_cm_s0`: 87 at 26,100;
`SB_fedclasp_s0`: 50 at 20,000). Each federated site therefore did 6,700 local steps in S-A and 5,000 in S-B. Every
local-only site trained a full 20,000 steps (`sites_runs/<site>/summary.json`).

---

## 1. Backbone and adaptation

- **SAM variant.** SAM ViT-B through Hugging Face `transformers.SamModel`, loaded from `facebook/sam-vit-base` at
  revision `70c1a07f…`, with `attn_implementation='sdpa'` (`model.py:L93`; config.json `model.checkpoint`, `model.revision`).
- **Input and embedding.** The input is 3 × 1024 × 1024 (`data.py:L19`, `L79-89`). The image embedding is
  256 × 64 × 64 (`model.py:L131-133`).

**LoRA form** (`model.py:L17-29`). For a frozen linear map $W_0$:

$$h = W_0x + s\,A\,B\,x, \qquad s = \alpha/r,$$

- $B\in\mathbb{R}^{r\times d_{in}}$ is the input-side factor, initialised Kaiming-uniform with $a=\sqrt5$, i.e.
  $\mathcal U(-1/\sqrt{d_{in}},1/\sqrt{d_{in}})$.
- $A\in\mathbb{R}^{d_{out}\times r}$ is the output-side factor, initialised to zero, so $\Delta W=0$ at step 0.
- The code's naming is the reverse of PEFT's: code `B` is PEFT `lora_A`, code `A` is PEFT `lora_B`
  (`model.py:L18-19`). There is no LoRA dropout in the code.

**Image-encoder LoRA** (`model.py:L60-73`; config `lora dual`, `rank 8`, `alpha 8`, so $s=1$). All 12 ViT-B blocks:
LoRA on the Q and V slices of the fused `qkv` linear (768 → 3 × 768; K not adapted, `model.py:L44-57`) and on MLP
`lin1` (768 → 3072) and `lin2` (3072 → 768) (`model.py:L32-41`): 36 encoder entries in `model_info.json`
`adapted_modules` (45 entries in all, with decoder LoRA, class tokens and head).

**Mask-decoder LoRA** (`model.py:L76-85`; config `decoder_lora_rank 4`, alpha defaults to 4, so $s=1$). LoRA on
`q_proj` and `v_proj` of all 7 attention modules of the two-way transformer: `self_attn`, `cross_attn_token_to_image`
and `cross_attn_image_to_token` in layers 0 and 1, plus `final_attn_token_to_image` (`model_info.json`).

**Frozen** (`model.py:L63`; `train_decoder false`). All SAM base weights: patch and position embeddings, transformer
weights and neck of the encoder; the prompt encoder (box-corner, not-a-point and no-mask embeddings); the mask
decoder's output and IoU tokens, upscaling, hypernetwork MLPs and IoU head.

**Class tokens** (`model.py:L105-108`).
- One parameter of shape 118 × 256 (width = `mask_decoder_config.hidden_size`): row 0 unused (background), rows 1–117
  the TotalSegmentator classes in alphabetical id order; initialised $\mathcal N(0, 0.02^2)$.
- **How they enter decoding.** Tokens do not pass through the prompt encoder; they are appended directly to the
  decoder's sparse prompt embeddings (`model.py:L177-194`). Each prompt carries three sparse tokens:
  [box corner 1, box corner 2, $t_c$]. The two corners come from SAM's `_embed_boxes`, i.e. positional encoding plus
  corner-type embedding.
- A token-only prompt (NaN box, prompt kind `none`) replaces both corner tokens with SAM's `not_a_point_embed`
  (`model.py:L186-188`).
- The dense prompt is SAM's `no_mask_embed` broadcast over 64 × 64 (`model.py:L190`), and decoding uses
  `multimask_output=False`, giving one 256 × 256 low-resolution logit map per prompt.
- **Post-processing of decoder output.** Logits are upsampled bilinearly to 1024 × 1024, cropped to the resized slice
  region, then resized bilinearly to the original slice size (`model.py:L197-200`). Losses and predictions use
  original-resolution logits.

**Presence and coarse localisation head** (`model.py:L136-174`; config `presence`, `locate` and `presence_queries` all
true). Let $D=256$, $E\in\mathbb{R}^{4096\times D}$ the flattened image embedding, and $P$ SAM's dense positional
encoding (`get_image_wide_positional_embeddings`, 256 × 64 × 64).

- **Queries.** $\tilde q_c=\mathrm{sg}(t_c)+u_c$ for $c=1..117$.
  - The class tokens are detached ($\mathrm{sg}$ = stop-gradient, `model.py:L173`), so the head never updates them.
  - $u_c$ are the head's own learnable per-class offsets (`presence_head.query`, 118 × 256, zero init; `model.py:L148-149`).
- **Cross-attention.** One `nn.MultiheadAttention(256, 8 heads)`, then a residual connection and LayerNorm
  (`model.py:L160-161`):
  $a=\mathrm{MHA}(Q=\tilde q,\;K=E+P,\;V=E)$, $\;h_c=\mathrm{LN}(\tilde q_c+a_c)$.
- **Presence logit.** $s_c=\mathrm{Lin}_{256\to1}(\mathrm{GELU}(\mathrm{Lin}_{256\to256}(h_c)))$ (`model.py:L152,165`).
- **Coarse map** (`model.locate`, `model.py:L153-155,163-164`):
  - mask embedding $m_c=\mathrm{Lin}_{256\to256}(\mathrm{GELU}(\mathrm{Lin}_{256\to256}(h_c)))$;
  - pixel features $F=\mathrm{Conv}_{1\times1}(\mathrm{GELU}(\mathrm{Conv}_{3\times3,\,pad1}(E)))\in\mathbb{R}^{256\times64\times64}$;
  - coarse logits $q_c(g)=m_c^\top F(g)/\sqrt{256}$, giving a 64 × 64 map per class (one cell = 16 × 16 px of the 1024 canvas).
- **Gradient flow.** The image embedding entering the head is not detached, so the presence and locate losses update
  the encoder LoRA (`train.py:L286-288`).

**Trainable parameter count.**
- Every arm: 2,233,345 trainable of 95,969,073 total (`model_info.json` `trainable_params` and `total_params`, identical
  across all S-A and S-B runs and seeds). The one exception is FFA: 1,702,913 trainable of 95,969,073.
- Local-only arms report 2,233,345 per site model (`sites_runs/*/model_info.json`).
- The frozen SAM backbone is 93,735,728 parameters (`E0_frozen/run/model_info.json` `total_params`).

**Breakdown** (derived from module shapes; the sum equals `model_info.json` exactly):
- encoder LoRA, 12 blocks × (Q 12,288 + V 12,288 + lin1 30,720 + lin2 30,720) = 1,032,192 (= Phase 1 E3 count);
- decoder LoRA r = 4, 2 self-attn (256→256) × 4,096 + 5 cross-attn (256→128) × 3,072 = 23,552;
- class tokens 118 × 256 = 30,208;
- presence head 1,147,393 = query offsets 30,208 + MHA 263,168 + LayerNorm 512 + presence MLP 66,049 +
  mask MLP 131,584 + pixel convs (3 × 3 + 1 × 1) 655,872;
- **total 2,233,345**.

- **FFA** freezes all input-side factors `*.B`: 516,096 in the encoder and 14,336 in the decoder, i.e. 530,432 in total,
  which gives 1,702,913 trainable.
- **FedSA and IAT** keep 525,312 parameters local per site, so 1,708,033 are communicated.
- `model_info.json` labels the class tokens "117 x 256", but the parameter is 118 × 256 (row 0 unused, still counted).

---

## 2. Input preprocessing and training examples

**Volumes and slices.** Each CT and label map is read with SimpleITK and reoriented to LPS (`data.py:L62-65`); array
axes are (z, y, x) with x towards the patient's left, and training and inference use axial slices `ct[z]`. 209
TotalSegmentator files need ITK's permissive NIfTI reader (`data.py:L11-13`). There is no 3D resampling in the
pipeline: TotalSegmentator v3 is natively 1.5 mm isotropic (`data/prepared/audit.md`: spacing min = median = max =
1.5 mm on all axes), and the S-B datasets were resampled to 1.5 mm when packaged (Section 6.2).

**Slice to SAM image** (`data.py:L72-89`). Three HU windows become the three channels: soft tissue [−160, 240], lung
[−1350, 150] and bone [−500, 1300] (config `data.windows`), each clipped and scaled to 0–255. The slice is resized
bilinearly so that its longest *physical* side becomes 1024 px (`resized_hw`, aspect from pixel spacing), normalised
with SAM's ImageNet statistics (mean 123.675/116.28/103.53, SD 58.395/57.12/57.375 on 0–255) and zero-padded to
1024 × 1024 (top-left placement; padding is 0 after normalisation).

**Augmentation** (training only; `data.augment true`; `data.py:L118-127`). Paired random rotation
$\mathcal U(-10°,10°)$ and isotropic scaling $\mathcal U(0.9,1.1)$ about the slice centre; bilinear for HU, nearest
neighbour for labels; no flips (they would swap left/right classes).

**Which slices** (`data.py:L231-270`). Each site (or the pooled centralised data) has an endless stream: draw a training
volume uniformly at random, then `slices_per_volume` = 8 distinct random slices from it. The label map is first masked
to the site's annotated classes (`data.py:L251-252`), and only slices showing at least one *annotated* structure are
eligible (`labelled_slices`, `data.py:L221-222`). One optimiser step = one slice (DataLoader `batch_size=None`,
`train.py:L198`), 2 loader workers per stream. Stream seeds are `train.seed + k + 1000·resumes` with `k` the site index
(`train.py:L481-482`), and `[seed, worker id]` inside each worker (`data.py:L243`).

**Prompts per training slice** (`data.py:L165-191`, `L133-143`, `L103-115`). Every annotated class with
≥ `min_pixels_train` = 10 pixels on the augmented slice gets one prompt; if more than `max_prompts` = 16 qualify, a
random subset of 16 is used. Each prompt's kind is drawn independently with `prompt.mix`:

| Kind | Probability | Box (1024 frame) |
|---|---|---|
| `tight` | 0.4 | Bounding box of the class on the slice, each side moved outward by $\mathcal U(0,20)$ px (`expand_px 20`) |
| `shift` | 0.2 | Exact bounding box, each of the 4 coordinates moved by $\mathcal U(-20,20)$ px (`shift_px 20`), then sorted and clipped |
| `loose` | 0.2 | In-plane bounding box of the structure's whole 3D extent in the (masked) volume, for slices within its z-range, no jitter (`data.py:L225-228`, `L258`) |
| `none` | 0.2 | No box (NaN): class token only |

- **Targets.** The binary mask `lab == c` on the augmented slice, at original resolution (`data.py:L189`).
- **Negatives.** `prompt.negatives_per_slice` is not set in any main run, so no token-only prompts for absent
  structures are added (`data.py:L256`, `L262-264`). Absence is learned only through the presence and coarse targets
  below.
- **Naive baseline only.** `absent_per_slice=4` adds 4 random classes that the site does *not* annotate as token-only
  prompts with empty masks (`data.py:L146-154`, `L260-261`). See Section 4.4 for what these prompts actually train.

**Presence target per class and slice** (`data.py:L209-218`). With $n_c$ = pixel count on the augmented, masked slice:

$$a_c=\begin{cases}1 & n_c\ge10\\ 0 & n_c=0 \text{ and } c\in L_k\\ -1 \text{ (unknown, no loss)} & 1\le n_c\le 9,\ \text{or } c\notin L_k\end{cases}$$

For the naive baseline, classes outside $L_k$ are not set to −1. Their counts are 0 after masking, so they become
0 (absent) on every slice (`naive=bool(n_absent)`, `data.py:L268-269`).

**Coarse target** (`data.py:L194-206`).
- For each 16 × 16-px cell of the 1024 canvas covering the slice (`gh × gw` cells), $t_c(g)$ is the fraction of the
  cell's original pixels labelled $c$.
- Each pixel is assigned to a cell by its centre mapped into the canvas.
- Cells outside the slice region (padding) are excluded from the loss (`train.py:L73`).

**Other details.**
- Validation slices (monitoring only, Section 4.2) use `train=False`: no augmentation, a prompt for every class with
  ≥ 1 px, tight box + $\mathcal U(0,20)$, no cap on the number of prompts (`data.py:L170-187`).
- **Label maps.** TotalSegmentator masks are merged into one uint8 map; class id = 1 + alphabetical index, and in
  overlaps the later id wins. The audit counts 8,323,229 overlapping voxels in 1,858 subjects (`prepare_data.py:L53-72`,
  `audit.md`).

---

## 3. Losses (per training step at site $k$, label set $L_k$)

**Notation.** Prompt $j$ has class $c_j$, logits $z_j$ at original resolution $H\times W$, $p_j=\sigma(z_j)$ and
target $y_j$; $J^+$ = prompts with a non-empty target; $s_c$ = presence logit; $q_c$ = coarse logits on the slice's
cells $G$; $K=\{c: a_c\ge0\}$ (presence known); $P=\{c:a_c=1\}$ (present); $w_c$ = class weight (Section 3.4),
$w_c\equiv1$ without `reweight`.

### 3.1 Mask loss (`train.py:L38-64`)

$$\mathrm{BCE}_j=\tfrac{1}{HW}\sum_x \ell_{\mathrm{BCE}}(z_j(x),y_j(x)),\qquad
\mathrm{Dice}_j=1-\frac{2\sum_x p_jy_j+1}{\sum_x p_j+\sum_x y_j+1}$$

$$\mathcal L_{mask}=\lambda_{CE}\,\frac{1}{|J^+|}\sum_{j\in J^+}w_{c_j}\mathrm{BCE}_j+\lambda_{Dice}\,\frac{1}{|J^+|}\sum_{j\in J^+}w_{c_j}\mathrm{Dice}_j,
\qquad \lambda_{CE}=\lambda_{Dice}=1$$

- Prompts with an empty target are excluded from the mask loss (`train.py:L58-61`), because soft Dice on empty targets
  drove token-only prompts to predict nothing in the pilots.
- In practice only the naive baseline's absent prompts have empty targets.

### 3.2 Presence loss (`train.py:L62-64`)

$$\mathcal L_{pres}=\frac{1}{|K|}\sum_{c\in K}w_c\,\ell_{\mathrm{BCE}}(s_c,a_c)$$

- This is PyTorch's mean of weighted terms, divided by $|K|$ and not by $\sum w$.
- Known classes are those annotated at the site and either absent ($n_c=0$) or present ($n_c\ge10$). Unannotated
  classes and specks of 1–9 px give no loss (Section 2).
- Weight: `lambda_presence` = 1.

### 3.3 Coarse localisation loss (`train.py:L67-80`; `lambda_locate` = 1)

$$\mathcal L_{loc}=10\cdot\frac{1}{|K|}\sum_{c\in K}w_c\frac{1}{|G|}\sum_{g\in G}\ell_{\mathrm{BCE}}(q_c(g),t_c(g))
+\frac{1}{|P|}\sum_{c\in P}w_c\left[1-\frac{2\sum_g\sigma(q_c)t_c+1}{\sum_g\sigma(q_c)+\sum_g t_c+1}\right]$$

The factor 10 brings the mostly-empty cell BCE to the scale of the other terms (`train.py:L70-71`).

### 3.4 Annotation-frequency reweighting, $1/\pi_c$ (`train.py:L122-133`, applied at `L485-486`, `L290-298`)

With $n_k$ = labelled slices of site $k$ (FedAvg weight, Section 4.1) and $p_k=n_k/\sum_{k'}n_{k'}$:

$$\pi_c=\sum_{k:\,c\in L_k}p_k,\qquad w_c=\frac{\bar\pi}{\pi_c}\ (\pi_c>0),\qquad \bar\pi=\frac{1}{|\{c:\pi_c>0\}|}\sum_{c:\pi_c>0}\pi_c$$

Normalisation: $\sum_c\pi_cw_c/\sum_c\pi_c=1$ (mean weight over annotated (class, data) pairs = 1). Applied only in
federated runs with `reweight=true` (FedCLASP and its P2/P4 variants): per prompt in both mask terms, per class in the
presence BCE and in both locate terms; not in the distillation term.

**Resulting weights** (computed from `sites.json` `samples` and `label_sets`):

| Protocol | Annotating sites → $\pi_c$, $w_c$ (number of classes) |
|---|---|
| S-A P1 | J only → 0.709, 0.936 (75); J+other → 0.904, 0.734 (20); other+unknown → 0.291, 2.279 (22) |
| S-A P2 | J → 0.709, 0.714 (75); other → 0.195, 2.596 (20); unknown → 0.096, 5.249 (22) |
| S-A P4 | J only → 0.709, 1.052 (99); J+other+unknown → 1.0, 0.745 (12); J+unknown → 0.805, 0.926 (4); J+other → 0.904, 0.825 (2) |
| S-B | totalseg only → 0.736, 1.039 (97); 3 sites → 0.944, 0.810 (10); ped+ts → 0.857, 0.892 (4); amos+ts → 0.823, 0.930 (2); kits+ts → 0.792, 0.966 (2); all 4 → 1.0, 0.765 (2) |
| S-B P2 | totalseg → 0.736, 0.851 (97); amos → 0.087, 7.20 (9); pediatric → 0.121, 5.15 (7); kits23 → 0.056, 11.20 (4) |

### 3.5 Prompt-space distillation (`train.py:L200-261`; positive-only path, because `model.presence` is true)

- **Teacher.** A frozen copy of the global model at the start of the round (`set_teacher(g)`, `train.py:L492-494`).
- **When.** From round 2 onwards (`rnd > distill_after = 1`).
- **Weight.** $\lambda_{KD}=0.5$ (`federated.distill`).
- **Which classes.** $U_k=\{1..117\}\setminus L_k$, the classes site $k$ does not annotate (`train.py:L499`).
- **Cost.** The teacher runs one extra image-encoder pass per step (`train.py:L239-241`).

On each training slice the teacher computes presence probabilities $\tau_c=\sigma(s^T_c)$ for $c\in U_k$, and the
confident set is $S=\{c\in U_k:\tau_c>0.9\}$. If $S=\varnothing$ there is no KD term on that slice. Otherwise:

$$\mathcal L_{KD}=\frac{1}{|S|}\sum_{c\in S}\ell_{\mathrm{BCE}}(s_c,\tau_c)
+10\cdot\frac{1}{|S|\,64^2}\sum_{c\in S}\sum_{g}\ell_{\mathrm{BCE}}\big(q_c(g),\sigma(q^T_c(g))\big)
+\frac{1}{|M|}\sum_{c\in M}\big[\mathrm{BCE}(z_c,\hat m_c)+\mathrm{Dice}(\sigma(z_c),\hat m_c)\big]$$

- **Mask term set $M$.** Up to `distill_max` = 4 random classes from $S$ (`train.py:L252`). The teacher decodes each
  from its class token alone, giving soft masks $\hat m_c=\sigma(z^T_c)$ at 256 × 256 (no box, not upsampled). A class
  is kept only if $\hat m_c$ has ≥ 16 pixels above 0.5 (`train.py:L253-256`). The student decodes the same token-only
  prompts at 256 × 256, and the mask term is `seg_loss` with weights 1/1 (`train.py:L259-261`).
- **Coarse term.** Uses the full 64 × 64 grid, including padding cells.
- **Positive only.** Unannotated classes are never taught as absent, and an unsure teacher teaches nothing
  (`train.py:L211-215`).

### 3.6 Total local objective

$$\mathcal L_k=\mathcal L_{mask}+\lambda_p\mathcal L_{pres}+\lambda_l\mathcal L_{loc}\;[+\lambda_{KD}\mathcal L_{KD}]\;[+\tfrac{\mu}{2}\lVert\theta-\theta^t\rVert^2]\;[+\lambda_{SOR}\,\mathcal R_{SOR}]$$

- $\lambda_p=\lambda_l=1$, $\lambda_{KD}=0.5$ for FedCLASP, FedCLASP_norw and ConDist, $\mu=0.01$ for FedProx, and
  $\lambda_{SOR}=10^{-4}$ for IAT (`train.py:L293-308`).
- Centralised and local-only runs use the same $\mathcal L_{mask}+\mathcal L_{pres}+\mathcal L_{loc}$ with
  $w_c\equiv1$ and their own label sets.

---

## 4. Federated protocol and compared methods

### 4.1 Sites, weights, rounds

- **Sites.** S-A: J, other, unknown (`sites.json` `site_of`; Section 6.1). S-B: totalseg, amos, kits23, pediatric.
- **FedAvg weights** $n_k$ = labelled axial slices of the site's training scans, i.e. slices with any of the 117
  structures in the full reference, not only the site's annotated ones (`train.py:L611-613`; `prepare_data.py:L72`;
  `fetch_sb.py:L110`). From `sites.json` `samples`: S-A J 282,354 (0.709), other 77,606 (0.195), unknown 38,388
  (0.096); S-B totalseg 398,348 (0.736), amos 47,045 (0.087), kits23 30,251 (0.056), pediatric 65,733 (0.121).
- **Round** (`train.py:L489-529`). Every site, in sorted order, starts from the global model plus its own local
  tensors (if any) and trains `local_steps` = 100 steps (one slice per step) with a *freshly created AdamW*, so the
  optimiser state is reset for every site in every round (`train.py:L502`); the server then aggregates. All sites run
  sequentially in one process on one GPU (`train.py:L495-506`).
- **Optimiser** (`train.py:L263-272`). AdamW, lr $10^{-4}$, weight decay 0.01, PyTorch default betas and eps. The
  presence head (`presence_head.*`, including the query offsets) is a second parameter group with lr
  $3\times10^{-4}$ (`head_lr_mult` 3); class tokens and LoRA stay at $10^{-4}$. Constant learning rate (no scheduler
  in `train.py`). Gradient-norm clipping at 1.0 over all trainable parameters (`train.py:L312`).
- **Precision.** fp16 autocast with GradScaler on the T4 (compute capability < 8; `fedmed_lora/utils.py:L41-47`,
  `train.py:L168-169`; `model_info.json` `amp: torch.float16`); weights fp32.
- **Seeds.** `train.seed` ∈ {0,1,2} sets `torch.manual_seed` (LoRA $B$, class-token and head initialisation,
  `train.py:L575`), the data streams and prompt jitter, and the validation-slice selection. Sites and splits do not
  depend on the seed; test prompts are seeded per (scan, slice, mode), identically for every model
  (`evaluate.py:L194-196`).
- **Budget.** `max_steps` 20,000 total steps over all sites, checked at round boundaries (Section 0.3). There is no
  early stopping, and the final model is evaluated (`train.keep=last`: `best.pt` is overwritten at every validation,
  `train.py:L355-359`; config `budget` comment, `configs/phase2_sa_runs.yaml:L52-58`).
- **Payload per round.** $2\times4\text{ bytes}\times\#\text{shared tensors' elements}\times\#\text{sites}$: fp32,
  both directions (`train.py:L483`, `L525`). That is 8.93 MB per site per direction for full sharing, and 6.83 MB for
  FedSA and IAT.

### 4.2 Validation (monitoring only)

- Every 2,000 steps, i.e. at the first round end crossing a multiple of 2,000; the logs show steps 2,100, 4,200, …
- The global model, or each personalised site model, is scored on 4 random labelled slices of every validation scan of
  each site, with that site's label set and oracle-style boxes.
- The score is the pooled mean Dice over (slice, structure) pairs (`train.py:L324-346`, `L512-528`, `L113-119`).
- Because `keep=last`, validation does not select the evaluated model. `summary.json` `best_val` is therefore *not*
  the evaluated checkpoint's score.

### 4.3 Aggregation rules

- **FedAvg, factor-wise** (`train.py:L149-155`, `L507`):
  $\theta^{t+1}=\sum_kp_k\theta_k^{t+1}$ for every trainable tensor: each LoRA $A$ and $B$ separately (not $AB$),
  class tokens, and all presence-head weights.
- **Label-aware rows** (`aggregate=label_aware`; `train.py:L136-146`, `L508-510`). After FedAvg, the class-token rows
  $t_c$ and the head's query rows $u_c$ are replaced by:

  $$t_c^{t+1}=\frac{\sum_{k:\,c\in L_k}n_k\,t^{t+1}_{c,k}}{\sum_{k:\,c\in L_k}n_k}$$

  A class annotated nowhere keeps its previous row; this does not occur in P1, P2, P4 or S-B.
- **Personalised splits** (`federated.local`, `train.py:L478-479`, `L496`, `L506`). Tensors matching the patterns stay
  at each site and are never sent; the rest is averaged as in FedAvg. Each site's model (shared + own) is validated on
  its own scans, saved as `sites/<site>.pt`, and used for that site's test scans (`evaluate.py:L368`, `L423-427`).

### 4.4 Compared arms as implemented

All arms share the backbone, prompt mix, presence and coarse head, budget and inference.

- **Centralised** (`run_central`, `train.py:L397-414`, `L604-605`). One model on the pooled training scans, each scan
  with its own site's label set (per-item `allowed`); volumes drawn uniformly from the pooled list; no reweighting or
  distillation; validation per site, pooled.
- **Local only** (`run_local`, `train.py:L533-557`). Each site trains its own model for 20,000 steps from the same
  initialisation (`torch.manual_seed(seed)` per site, `L542`), on its own scans and labels, one site after another;
  test scans are scored with their own site's model.
- **FedAvg.** Section 4.3 with the partial-label losses of Section 3: unannotated classes get no mask, presence or
  coarse loss.
- **FedProx** (`train.py:L305-306`, `L498`): $+\frac{\mu}{2}\sum\lVert\theta-\theta^t\rVert^2$ over all trainable
  tensors, with $\mu=0.01$ and $\theta^t$ the model at the start of the site's round.
- **Naive** (`absent_per_slice=4`). Presence head and coarse maps are trained with *every* unannotated class as absent
  on every slice (targets 0), and 4 token-only prompts per slice carry empty masks for unannotated classes. Because
  empty-target prompts are dropped from $\mathcal L_{mask}$ (Section 3.1), those prompts add no mask loss: the label
  conflict acts through the presence and coarse targets only.
- **MENU**, labelled "Fed-MENU idea" (`configs/phase2_sa_runs.yaml:L75`). Label-aware averaging of class tokens and
  query offsets only, without reweighting or distillation. It is not the full Fed-MENU method.
- **ConDist**, labelled "ConDistFL idea" (`L76`). FedAvg plus the positive-only prompt-space distillation of
  Section 3.5 (weight 0.5). It is not ConDistFL's background-voxel KL; the 3D baseline in Section 9 implements that.
- **FedSA-LoRA** (`federated.local=["*.A"]`). All output-side factors (code `A`, PEFT `lora_B`) of encoder and decoder
  stay local; input-side factors, tokens and head are FedAvg-averaged. Personalised evaluation.
- **FFA-LoRA** (`model.freeze=["*.B"]`, `model.py:L118-125`). All input-side factors (code `B`) are re-drawn from
  $\mathcal U(-1/\sqrt{d_{in}},1/\sqrt{d_{in}})$ with a generator seeded by `freeze_seed·1,000,003 + crc32(name)` and
  frozen: identical at every site and at evaluation, and (`freeze_seed` 0) for all three training seeds. Only $A$,
  tokens and head are trained and FedAvg-averaged.
- **IAT** (`federated.local=["vision_encoder.*.B","mask_decoder.*.A"]`, `federated.sor=1e-4`; `train.py:L83-110`).
  Encoder layers share $A$ and keep $B$ local; decoder layers share $B$ and keep $A$ local. The
  subspace-orthogonality regulariser is recreated for each site and round, with anchors $A_0,B_0$ = the site's model at
  the start of its round. For encoder layers, with drift EMA $D\leftarrow\rho D+(1-\rho)\,\mathrm{sg}(B-B_0)$, $D_0=0$,
  $\rho=0.9$:

  $$S_\ell=(A-A_0)^\top A_0,\quad O_\ell=B_0D^\top,\quad \mathcal R_{SOR}=\sum_\ell\left(\frac{\langle S_\ell,O_\ell\rangle_F}{\lVert S_\ell\rVert_F\lVert O_\ell\rVert_F+\varepsilon}\right)^2,\ \varepsilon=10^{-8}$$

  For decoder layers $D\leftarrow\rho D+(1-\rho)\mathrm{sg}(A-A_0)$, $S_\ell=(B-B_0)B_0^\top$, $O_\ell=A_0^\top D$.
  Computed in fp32 outside autocast; the gradient reaches only the shared factor. $\rho$ and $\varepsilon$ are the
  authors' own choices, not taken from the IAT paper (`train.py:L88`).
- **FedCLASP.** FedAvg + label-aware rows + $1/\pi_c$ reweighting + distillation (weight 0.5). With distillation, the
  student's class tokens of *unannotated* classes receive gradients through the token-only mask-KD term; label-aware
  averaging discards those rows from non-annotating sites, whereas ConDist (plain FedAvg) keeps them.
- **FedCLASP_norw.** FedCLASP without the $1/\pi_c$ weights.
- **Compute-matched FedAvg** (`SA_fedavg_cm`). FedAvg with `max_steps=26000` (87 rounds, 26,100 steps). Rationale
  recorded in `configs/phase2_sa_runs.yaml:L89-94`: FedCLASP trained 4.59 h against FedAvg's 3.52 h for the same budget
  (× 1.30), so FedAvg gets 1.3 × 20,000 steps. Measured: 4.18 ± 0.14 h (Section 0.3).

---

## 5. Inference modes (`evaluate.py`)

**General.**
- One image-encoder pass per slice serves every mode (`evaluate.py:L173-252`).
- Within a slice, each mode's per-prompt logits at original resolution are combined by
  $\text{label}(x)=\arg\max_c z_c(x)$ where $\max_c z_c(x)>0$, else background. Overlapping masks therefore go to the
  highest logit (`L216-217`, `L226-227`).
- Slices are processed independently and stacked into the volume.
- Inference uses fp16 autocast; prompts are decoded in chunks of 16.

**Modes.**

| Mode | Rule (source) |
|---|---|
| `oracle` | Every reference structure with ≥ 1 px on the slice: tight box + $\mathcal U(0,20)$ px per side (`L54-64`). Only slices with reference structures are decoded. No post-processing. |
| `box3d` | One box per structure: the in-plane bounding box of its full 3D reference extent, given on every slice of its z-range. No jitter, no post-processing (`L56-58`, `L180-181`). |
| `auto` | Fully automatic, every slice, no reference (`auto_slice`, `L91-120`). See the stage list below. |
| `auto_P` | Diagnostic: candidates = the reference structures on the slice, no presence threshold; boxes from the model's coarse maps by the `auto` rule (floor and min_px apply) (`L270-271`). |
| `auto_B` | Diagnostic: presence-head detections (> 0.3); those truly on the slice get the oracle box (same generator as `oracle`); false positives keep their coarse-map box (`L274-281`). |
| `auto_PB` | Diagnostic: reference structures with oracle boxes, then `auto`'s largest-component step (`L272-273`). |
| `pred3d` | `oracle`'s rule, but structures and boxes come from a 3D model's label map: tight box of each class present on that slice of the 3D prediction + $\mathcal U(0,20)$, seeded by `crc32('pred3d')`. No presence head, no post-processing (`L195-196`). |
| `auto` with `prompt.auto_3d=true` | Ablation only (Section 8): 3D-consistent boxes, described after the stage list (`L136-160`). |

**`auto`, stage by stage.**
1. Presence probabilities $\sigma(s_c)$ for all 117 classes; candidates are those above `presence_threshold` = 0.3
   (config).
2. For each candidate, the coarse logits are upsampled to the slice like decoder logits (bilinear to 1024, crop,
   bilinear to original) and passed through a sigmoid to give $Q_c$, with peak $m_c$.
3. Region $\{x: Q_c(x)>\min(0.5,\,0.5\,m_c)\}$, kept only if $m_c\ge$ `coarse_floor` = 0.05 and the region has
   ≥ 10 px (`L106-115`).
4. Region box (`L78-88`): connected components below 10 % of the largest are dropped; the bounding box of the rest
   grows by 10 % of its width and height per side (≥ 1 px) and is clipped.
5. Stage 2 decodes token + box (no jitter); pixels are labelled by argmax.
6. After all slices, each class keeps only its largest 3D connected component (`largest_components`, `L163-170`;
   `scipy.ndimage.label` default 6-connectivity) (`L249-251`). The same step is applied to `auto_P`, `auto_B` and
   `auto_PB`.

**`auto` with `prompt.auto_3d=true`.**
- For each class, take the slices whose presence > 0.3 and coarse peak ≥ 0.05.
- On those slices, grid cells with coarse probability > min(0.5, 0.5·slice peak) form a slice × row × column map.
- Keep the largest 26-connected component of that map.
- Each slice it reaches is prompted with the box of its cells there, at 16-px cell resolution with no margin.
- Then the largest 3D component per class.

**Unused options.** z-smoothing (`prompt.presence_smooth_mm`, `z_runs`, `L123-133`) is implemented but was used in no
reported run.

**S-B scoring masks** (`L369-375`, `L431-432`).
- With `federated.score_site_labels`, each scan's predicted labels outside its dataset's label set are set to
  background before scoring, because there is no reference for them.
- P2 runs use `score_label_sets=sb.yaml`, so they are scored on each dataset's real labels, including structures
  hidden from that site in training.

**Settings of the reported evaluations.**

| Evaluation | Prompts and options | Source |
|---|---|---|
| S-A main | `--prompts auto oracle box3d`, all 109 test scans, `best.pt` (= final model) | `kaggle_notebook.py:L139`; `eval/summary.json` `ckpt`, `volumes` |
| S-B main | `--prompts auto oracle --max-volumes 160` | `kaggle_notebook.py:L151`, `L162`; `phase2_sb_runs.yaml:L39-40` |
| S-B remaining 179 scans | `--skip-volumes 160` | `kaggle_jobs/fedmed-sbrest-*`, `fedmed-p2rest-*` `script.py` CMD |
| Diagnostics | `--prompts auto auto_P auto_B auto_PB oracle` on 109 test scans | `kaggle_jobs/fedmed-dx-s*`, `fedmed-dxc-s*` |
| auto_3d | `prompt.auto_3d=true` | `fedmed-a3d-s*` |
| pred3d | `--prompts pred3d --box-dir` | `fedmed-p3d-s*`, `fedmed-b3c-s*`, `fedmed-b3f-s*` |

- S-B main: 40 scans per site, chosen as a site-balanced round-robin over a fixed permutation, `default_rng(0)`
  (`evaluate.py:L387-393`).
- Box sources for `pred3d`, per the column names in `results/phase2_b3*/tables/b3_pred3d.md`: p3d = Phase 1 central
  nnU-Net, b3c = SA3D_condist, b3f = SA3D_fedavg. Which 3D seed supplied the boxes for each 2D seed: UNKNOWN (the
  attached `*-ckpt` datasets are not in the repo).

---

## 6. Data and splits

### 6.1 Scenario S-A: TotalSegmentator v3, 117 structures

**Dataset audit** (`data/prepared/audit.json`, `splits.json`). 1,939 subjects; 44 excluded for having no labelled
voxels, leaving 1,895. The official `split` column of meta.csv has train and test only; validation = 10 % of each
institute's training subjects, seed 0 (`prepare_data.py:L87-101`). Sizes 1,608 train / 178 validation / 109 test;
labelled axial slices 398,348 / 45,879 / 28,659; 29,266 test axial slices in total. There is no patient-ID column, so
each scan counts as its own patient (`audit.md`).

**Site formation** (`train.py:L443-456`). Sites are the meta.csv `institute` values; values with < 20 test patients
(`min_test`) are merged into "other". J has 55 test scans and blank ("unknown") has 25, so both stay separate.
Institutes A–I and K are merged into "other". Counts from `subjects.csv`, matching `sites.json` `site_of`:

| Site | Train | Val | Test | Description |
|---|---|---|---|---|
| J | 1,050 | 117 | 55 | median age 64 y; Siemens or blank manufacturer |
| other | 311 | 34 | 29 | A 79/9/8, B 45/5/3, C 105/12/10, D 2/0/1, E 48/5/5, F 5/0/1, G 19/2/0, H 1/0/0, I 1/0/0, K 6/1/1 |
| unknown | 247 | 27 | 25 | no institute value; median age 6 y (range 0–115); mostly GE |

**Anatomical groups** (`configs/label_sets/groups.yaml`; counts from `classes.json`).
- Musculoskeletal 73 (24 ribs, 25 vertebrae), neuro 2, thorax 10, thoracic vessels 10, abdomen 16, abdominal vessels 6.

**Label protocols.** Counts from `sites.json` `label_sets`; definitions in `configs/label_sets/sa_p*.yaml`.

| Protocol | J | other | unknown | Annotated at ≥ 2 sites |
|---|---|---|---|---|
| P1 (main) | 95: MSK, neuro, thorax, thoracic vessels | 42: abdomen, abdominal vessels, thorax, thoracic vessels | 22: abdomen, abdominal vessels | 42 |
| P2 (disjoint) | 75: MSK, neuro | 20: thorax, thoracic vessels | 22: abdomen, abdominal vessels | 0 |
| P4 (S-B label structure) | 117: all | 14: the AMOS set | 16: the Pediatric-CT-SEG set | 18 |

- Every structure is annotated somewhere under every protocol.
- Test scans are always scored on their *complete* 117-class reference: no site masking in S-A (`score_site_labels`
  is unset).

### 6.2 Scenario S-B: real federation of 4 CT datasets

Mapping (`fetch_sb.py`, `configs/label_sets/sb_maps.yaml`, `sb.yaml`).
- **totalseg.** TotalSegmentator v3 as in S-A, with its own splits; all 117 structures.
- **amos.** AMOS22 CT scans with public labels: ids ≤ 500 from `labelsTr`/`labelsVa`, 300 scans (`fetch_sb.py:L198-199`).
  - 14 structures mapped: spleen, kidney R/L, gallbladder, esophagus, liver, stomach, aorta, inferior vena cava
    ("postcava"), pancreas, adrenal R/L, duodenum, urinary bladder.
  - Not mapped: label 15 prostate/uterus. The MRI cases 501–600 are not used.
- **kits23.** KiTS23, 489 cases. Kidney and tumour → `kidney_<side>`, cyst → `kidney_cyst_<side>` (4 structures).
  Side assignment (`fetch_sb.py:L83-96`): each connected piece of the union of the three labels is left if its centre
  of mass lies left of the body centre (mean x of voxels > −500 HU), so a tumour or cyst goes with its kidney.
- **pediatric.** Pediatric-CT-SEG (TCIA), 359 patients with exactly one CT and one RTSTRUCT (`fetch_sb.py:L212-218`);
  contours rasterised with `dcmrtstruct2nii`. 16 structures: adrenal L/R, bladder, duodenum, esophagus, gallbladder,
  heart, kidney L/R, colon (Large-Intestine plus Rectum), liver, pancreas, prostate, small bowel, spleen, stomach.
  - Not mapped (`fetch_sb.py:L52`; `sb_maps.yaml:L25-27`): Bones, Femoral-Head-*, Lung_L/R (whole lungs, while ours are
    lobes), Spinal-Canal, Skin, Gonads, Thymus, Uterus, UteroCervix, Breast-L/R.
  - The job scripts that built the packages embed the working-copy `fetch_sb.py`, which includes the 18 Nov two-word
    contour-name fix (`roi_key`); checked by decoding `kaggle_jobs/fedmed-sb-ped-{0,1}/script.py`.

**Unmapped labels and overlaps.** Anything unmapped is background and not annotated at that site, so it gets no loss
(`sb_maps.yaml:L1-4`). In overlaps the smaller structure keeps the shared voxels (`fetch_sb.py:L102`).

**Resampling of external datasets** (`fetch_sb.py:L56-71`).
- Reoriented to LPS, then 1.5 mm isotropic.
- CT: linear interpolation to int16, value −1024 outside.
- Labels: nearest neighbour onto the CT grid.

**Splits** (`fetch_sb.py:L120-142`). Seeded 70/10/20 split per dataset with `default_rng([0, crc32(dataset)])`, one scan
per patient. Confirmed by `SB_local_s0/logs/train.log` and the test counts:

| Site | Train | Val | Test | Labelled training slices | Annotated classes (sb.yaml) | sb_p2.yaml |
|---|---|---|---|---|---|---|
| totalseg | 1,608 | 178 | 109 | 398,348 | 117 | 97 (all but the 20 externally labelled) |
| amos | 210 | 30 | 60 | 47,045 | 14 | 9: liver, spleen, pancreas, stomach, gallbladder, aorta, IVC, adrenal L/R |
| kits23 | 342 | 49 | 98 | 30,251 | 4 | 4 |
| pediatric | 251 | 36 | 72 | 65,733 | 16 | 7: heart, esophagus, duodenum, small bowel, colon, bladder, prostate |
| **Total** | 2,411 | 293 | 339 | | | |

**Test sets.**
- **Main.** 160 scans, 40 per site. One paediatric scan (`Pediatric-CT-SEG-402`) has no reference voxel among its
  scored structures, so 159 patients are scored (`SB_*/eval/summary.json` `volumes` = 159).
- **Full.** All 339 test scans = main 160 + remaining 179 (totalseg 69, kits23 58, pediatric 32, amos 20;
  `results/phase2_sbrest`). Merged in `results/phase2_sbfull*/`, which holds 339 scans and 338 scored patients. The
  merge step is not a repository script.

---

## 7. Metrics and statistics

**Per (scan, structure) on the 3D grid** (`evaluate.py:L292-319`; `fedmed_lora/metrics.py:L1-52`). Dice, IoU,
precision, recall, HD95 and NSD. A structure is *evaluable* only if its reference is non-empty. **Missed** (empty
prediction): Dice = IoU = recall = NSD = 0, precision and HD95 = NaN. **False positive** (prediction with empty
reference): counted, not averaged. **NSD** at 3 mm (`--nsd-tol` default 3.0; `eval/summary.json` `nsd_tol_mm` = 3.0):
fraction of surface voxels of both masks within 3 mm of the other surface (surface = mask minus its binary erosion;
EDT with voxel spacing; `metrics.py:L22-36`). **HD95**: 95th percentile of pooled symmetric surface distances.
Slice-pair metrics (`dice_pairs`) are also written but are not the endpoint.

**Dice per patient** (`evaluate.py:L476`; `phase2_summary.py:L406-416`). With $C_i=\{c:|G_{i,c}|>0\}$ the structures
present in the scan's reference (S-B: within the dataset's scored label set):

$$\mathrm{Dice}_i=\frac{1}{|C_i|}\sum_{c\in C_i}\frac{2|P_{i,c}\cap G_{i,c}|}{|P_{i,c}|+|G_{i,c}|}$$

The arm-level value is the mean over patients. NSD per patient is defined the same way.

**Seeds** (`phase2_summary.py:L71-72`, `L458-470`). Tables give mean ± SD (ddof = 1) over the 3 seeds of each seed's
mean over patients. For paired tests, each patient's Dice is first averaged over the seeds (`patient()`, `L415-416`).

**Paired comparison** (`phase2_summary.py:L436-448`, `L483-492`). On common patients only (at least 6): mean
difference with a 95 % percentile bootstrap CI (1,000 resamples of patients, `default_rng(0)`; `metrics.py:L45-52`),
and the Wilcoxon signed-rank p-value from `scipy.stats.wilcoxon` defaults (two-sided, zero differences dropped; normal
approximation for n > 50, exact below when there are no ties). Holm correction within each table (`L473-480`). Per-run
CIs in `eval/summary.json` (`dice_subject_ci95`) use the same bootstrap of the per-patient mean.

**Holm families as saved on disk.**

| Table | Comparisons in the family |
|---|---|
| S-A primary endpoint, `results/phase2_summary/tables/table3_primary_endpoint.csv` (generated 22 Nov) | 11: FedCLASP vs FedAvg, local, central, FedProx, naive, MENU, ConDist, FedSA, FFA, IAT, FedCLASP_norw |
| S-A unannotated-structure comparisons (Table 5c) | Holm within each prompt mode |
| S-B, 159 patients (`phase2_summary_sb`) | 6: FedCLASP vs local, central, FedAvg, MENU, ConDist, norw |
| S-B, 338 patients (`phase2_summary_sb_full`) | 8: the same plus FedSA, IAT |
| S-B ablation (`tableSB4`) | 4: norw vs FedCLASP, FedAvg, MENU, ConDist |
| S-B FedAvg vs bounds (`tableSB5`) | FedAvg vs local and central |
| S-B per site (`tableSB6`) | FedCLASP − FedAvg within each site, Holm across sites |

- Statistics for P2, P4 and compute-matched runs (`paper_springer/notes/p4_cm_out.txt`, `new_arms_out.txt`,
  `results/phase2_summary_sb_p2/{main160,full339}.txt`) and the b3 tables were produced by scripts not in the
  repository. Their exact Holm families: UNKNOWN.
- The manuscript's pre-specified success rule (p < 0.05 and a mean gain ≥ 0.020) is not encoded in any script.

**Other S-A breakdowns** (`phase2_summary.py`).
- Table 4: Dice over structures annotated at the scan's own site vs only elsewhere, under the run's own label sets
  (`annotate`, `L376-382`).
- Table 5a: annotation gap per structure, with a descriptive bootstrap CI over structures (`gap`, `L419-423`).
- Table 5e: missed-volume rate and false-positive and missed volumes per scan by anatomical group (`L426-433`).
- Table 6: auto Dice per anatomical group and per site.

---

## 8. Analyses

### 8.1 Failure decomposition (`phase2_dx_stats.py:L27-36`, `L58-87`)

- **Inputs.** FedCLASP, FedAvg and Centralised, seeds 0–2, all 109 test scans, modes `auto`, `auto_P`, `auto_B`,
  `auto_PB`, `oracle` (`results/phase2_dx/<run>`).
- **Formula.** Per patient, after averaging over seeds, let $A,P,B,PB,O$ be the patient Dice of `auto`, `auto_P`,
  `auto_B`, `auto_PB` and `oracle`. The Shapley split over the two orders is:

$$\text{presence}=\tfrac12[(P-A)+(PB-B)],\quad \text{box}=\tfrac12[(B-A)+(PB-P)],\quad \text{presence}+\text{box}=PB-A$$

- **Further terms.** Interaction $PB-P-B+A$; mask loss with perfect prompts $1-PB$; post-processing effect $O-PB$
  (the largest-component step). Reported as means with bootstrap 95 % CI over patients; "% of gap" = share mean / gap
  mean; repeated per anatomical group, with ribs and vertebrae as their own group (`L44-55`, `L88-105`).
- **dx4 / dx5.** `auto_3d` (dx4) or `pred3d` with Phase 1 nnU-Net boxes (dx5) vs per-slice `auto`, paired over
  patients (Wilcoxon, bootstrap) on the seeds evaluated both ways, with the % of the gap $PB-A$ closed (`L106-124`).

### 8.2 Error categories (`phase2_confusion.py`)

- **Data.** Voxel confusion between predicted and reference label maps, from the NIfTI predictions saved by the
  diagnostic evaluations (`--save-nifti 200`, i.e. all 109 scans) (`collect`, `L50-69`).
- **Classification.** For each (mode, scan, structure present), the predicted mask of class $c$ is assigned to the
  reference label, including background, that it overlaps most (`classify`, `L72-88`):

| Category | Rule |
|---|---|
| missed | nothing predicted |
| right structure | the most-overlapped label is $c$ itself |
| neighbouring level | same rib side (`rib_left`/`rib_right`) or vertebral column, another level; offset in levels, + = caudal; levels C1–C7, T1–T12, L1–L6 |
| left-right twin | the `_left`/`_right` counterpart |
| another structure | any other label |
| background | outside every labelled structure |

False alarms per scan = structures predicted but absent. If a run appears in several kernels, the one with the most
scans is used (`L96-101`). Inputs: FedCLASP and FedAvg seeds 0–2 (dx), Centralised seeds 0–2 (dxc), `auto 3D` seeds
0–1 only (`results/phase2_conf/tables/conf1_categories.md`, column `seeds`). Level-offset statistics: n,
|offset| = 1 %, caudal %, median |offset| (`L124-126`).

### 8.3 Gradient alignment (`phase2_grad.py`; job `kaggle_jobs/fedmed-grad`)

- **Runs.** FedAvg and FedCLASP, S-A and S-B, seeds 0–2, `best.pt` (= final model).
- **Gradient per (structure, site)** (`L45-100`). For each structure annotated at ≥ 2 sites, at each annotating site:
  up to `--slices` 48 training slices showing the structure with ≥ 10 px, from `--volumes` 24 random training volumes
  of that site (rng seed 0). Each slice gets one prompt for that structure via `make_sample(train=False)` (tight box +
  $\mathcal U(0,20)$, no augmentation; `L88`). Loss = BCE + soft Dice (`seg_loss` 1/1; no presence or locate terms) at
  original resolution, fp16 autocast with a static loss scale of 1024. The gradient w.r.t. all trainable parameters is
  flattened; non-finite gradients are skipped. Slices alternate into two halves with mean gradients
  $g^{(1)}_{c,k},g^{(2)}_{c,k}$ (at least 4 slices required).
- **Alignment** (`align`, `L32-42`):

$$w_k=\cos(g^{(1)}_{c,k},g^{(2)}_{c,k}),\quad \mathrm{cross}_{kl}=\tfrac14\sum_{h,h'}\cos(g^{(h)}_{c,k},g^{(h')}_{c,l}),\quad
\mathrm{align}_{kl}=\frac{\mathrm{cross}_{kl}}{\sqrt{w_kw_l}}\ (\text{NaN if } w_k\le0 \text{ or } w_l\le 0)$$

  Both the within-site and the cross-site cosine use $N/2$ slices, so the ratio corrects for gradient noise.
- **Report** (`L118-146`). Site pairs with $\min(w_k,w_l)<0.1$ are set to NaN; per (arm, scenario, structure) the mean
  over site pairs and seeds; per arm the median and the mean with bootstrap 95 % CI over structures; S-A vs S-B by a
  one-sided Mann-Whitney U (S-A greater) on the per-structure alignments.
- **Counts** (`grad_*.csv`). S-A: 40 site pairs over 40 structures per run; S-B: 50 site pairs over 20 structures;
  `n_a`, `n_b` = 47–48 slices per (structure, site). After the filter, 38–39 S-A and 20 S-B structures remain
  (`results/phase2_grad/tables/grad_alignment.csv`).

### 8.4 Compute accounting

There is no dedicated script. Sources: `run/summary.json` (`hours` = training wall-clock accumulated over Kaggle
sessions, including validation and excluding evaluation; `steps`; `peak_gpu_gb` = `torch.cuda.max_memory_allocated`)
and `log.jsonl` (`comm_mb_round`); tabulated in Section 0.3. Total communication per run: S-A federated
67 × 53.6 MB = 3.59 GB, S-B 50 × 71.47 MB = 3.57 GB, FedAvg-cm 87 × 53.6 MB = 4.66 GB. 3D runs: sum of nnU-Net epoch
times (Section 9). Evaluation time is not summarised (per-scan seconds in `logs/eval.log`).

---

## 9. 3D federated baselines (SA3D_fedavg, SA3D_condist; seeds 0–2)

- **Software and configuration** (`nnunet_prepare.py:L1-38`). nnU-Net v2.8.1, pinned `nnunetv2==2.8.1`
  (`kaggle_notebook.py:L416`, `L864`); planner `nnUNetPlannerResEncM`, plans `nnUNetResEncUNetMPlans`, configuration
  `3d_fullres`. Dataset501: imagesTr = train + val scans, fold 0 = our 1,608 train / 178 val split
  (`splits_final.json`).
- **Plans** (`SA3D_fedavg_s0/run/nnunet_results/.../plans.json`). Spacing 1.5 mm isotropic, patch 112 × 112 × 128,
  batch 2; ResidualEncoderUNet with 5 stages, features 32/64/128/256/320, blocks 1/3/4/6/6, InstanceNorm, LeakyReLU;
  CTNormalization (clip to [−1003, 1601], z-score with mean −39.06 and SD 532.56).
- **Federated simulation in one process** (`nnUNetTrainer_FedPartial`, `nnunet_prepare.py:L112-249`; settings in
  `run/nnunet_results/fed.json`). Sites and weights as in the 2D runs (J 282,354; other 77,606; unknown 38,388);
  training scans only (J 1,050; other 311; unknown 247); label sets P1 (95/42/22); `rounds` 500, `local_steps` 80,
  `seed` 0/1/2; `distill` 0 (FedAvg) or 1.0 (ConDist).
- **One round = one nnU-Net epoch** (`L219-235`; `debug.json`). Each site trains 80 iterations at batch 2 from the
  global weights with a fresh SGD (momentum 0.99, Nesterov, weight decay 3e-5) at the round's poly learning rate
  $0.01\,(1-t/500)^{0.9}$; then all floating-point state tensors are averaged with the site weights
  (`partial3d.py:L49-66`). 240 iterations per round, 120,000 in total (40,000 per site). Gradient clipping 12, AMP with
  GradScaler, `torch.compile` (`train.log`).
- **Sampling and augmentation** (`L102-109`, `L148-185`; `debug.json`). nnU-Net's loader with 33 % foreground
  oversampling, centred only on the site's annotated classes. nnU-Net v2 default augmentation (`debug.json` transform
  list: rotation p 0.2 ±30°, scaling p 0.2 0.7–1.4, Gaussian noise, blur, brightness, contrast, low-resolution
  simulation, gamma, mirroring on all 3 axes), with segmentations resampled nearest-neighbour.
- **Marginal loss** (`partial3d.py:L15-27`; `L139-145`, `L190-198`). Logits of background and of classes outside $L_k$
  are merged by log-sum-exp into one channel, and the target maps unannotated classes to it. nnU-Net Dice (no
  background, smooth 1e-5, `batch_dice` false) + CE, weights 1:1; deep supervision over 4 outputs with weights
  [0.571, 0.286, 0.143, 0] (`debug.json` `ds_w`).
- **ConDistFL term** (`partial3d.py:L30-46`; `nnunet_prepare.py:L199-202`, `L224-227`). Teacher = the round's global
  model, from round 2 (epoch ≥ 1), weight 1.0. $\mathrm{KL}(p_T\Vert p_S)$ over {background} ∪ the site's unannotated
  classes (both renormalised over that set), averaged over voxels whose site target is the merged background, on the
  full-resolution output only, with at most $2^{18}$ voxels sampled per sample.
- **Validation.** nnU-Net's 10 iterations of pseudo-Dice per round, for curves only; the final nnU-Net validation is
  skipped (`L75-76`, `L129`).
- **Prediction** (`L563-586`). `checkpoint_final.pth` after round 500 via
  `nnUNetv2_predict ... --continue_prediction -npp 1 -nps 1`. CLI defaults are not overridden: tile step 0.5,
  test-time mirroring over axes (0, 1, 2) (`debug.json` `inference_allowed_mirroring_axes`). Test CTs above 20 M voxels
  are predicted in parts along their longest axis with 64-voxel overlap on each side of a cut, each part supplying its
  own share (`L37-38`, `L382-458`); 32 of 109 scans were split (`logs/predict.log`).
- **Evaluation.** `evaluate.py --pred-dir` (mode name `nnunet`) on all 109 test scans, full 117-class reference, same
  metrics as the 2D runs (`eval/summary.json`).
- **Training time** (sum of logged epoch times, 500 epochs each): FedAvg 34.50, 33.40 and 34.24 h; ConDist 48.75,
  47.68 and 47.17 h. One T4 per run, two runs per session (`phase2_sa_runs.yaml:L185-194`; logs `-num_gpus 1`).
- **Parameter count of the 3D network: UNKNOWN** (not logged).

---

## 10. Phase 1 (FedMed-LoRA reproduction), brief

Sources: `configs/default.yaml`, `kaggle_notebook.py:L82-112`, `results/phase1/<run>/run/config.json`,
`model_info.json`, `summary.json`.

**Shared settings.**
- Box-prompted SAM ViT-B, the same preprocessing, tight box + $\mathcal U(0,20)$ training prompts, BCE + Dice 1:1,
  AdamW 1e-4.
- Validation every 2,000 steps on all 178 validation scans (4 slices each).
- Early stopping: patience 5, min gain 0.001 on `dice_pairs`, max 100,000 steps, best checkpoint kept.
- No class tokens, no presence head, full labels.

**Models** (trainable parameters from `model_info.json`; frozen SAM total 93,735,728):
- E0: frozen SAM (`model.lora=none`), 0 trainable.
- MedSAM: `flaviagiammarino/medsam-vit-base` @ `a3cb4c5…`, unit pixel normalisation, soft-tissue window × 3, not
  adapted, 0 trainable.
- E1 LoRA Q/V only, r 8: 294,912. E2 LoRA MLP only, r 8: 737,280. E3 dual LoRA, r 8: 1,032,192.
- E4 dual LoRA r 4 (α 4): 516,096; r 16 (α 16): 2,064,384.
- FT_full: full fine-tuning of image encoder + mask decoder, prompt encoder frozen, 93,729,252 trainable; lr 1e-5,
  chosen by 6,000-step validation pilots of 1e-5 vs 3e-5 (`kaggle_notebook.py:L54`, `L105-112`).

**Federated and references.**
- S1_fedavg: FedAvg of E3 over the 3 institute sites with full labels and 100 local steps per round.
- S1_local: E3 trained alone at each site.
- References: TotalSegmentator 2.18.0 (task `total`), and nnU-Net v2.8.1 ResEnc-M 3d_fullres trained centrally on our
  split for 1,000 epochs (completed epochs 0–999 in the training logs; both GPUs).
- Phase 1 test evaluation: 109 scans, modes `oracle`, `shift10`, `shift20`, `shift40`, `box3d`
  (`E3_dual_s0/eval/summary.json`).

---

## 11. Hardware and software

**Hardware.**
- Kaggle notebooks on machine shape `NvidiaTeslaT4` (`kaggle_notebook.py:L752`): 2 × T4 per session, one experiment
  per GPU (`kaggle_notebook.py:L5`).
- Every 2D run reports GPU "Tesla T4", 14.6 GiB (`model_info.json` `env`).
- Sessions last at most 12 h. Runs pause and resume from `state.pt`; resumes 0–2 per run (`summary.json` `resumes`).

**Software, all Phase 2 2D runs** (111 `model_info.json` files): Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0,
transformers 5.21.0, SimpleITK 2.5.6 (24 runs) or 2.5.7 (87 runs), numpy 2.1.3, scipy 1.16.3.

**3D and other.**
- 3D runs: nnunetv2 2.8.1, torch 2.11.0+cu130, cuDNN 92700, Tesla T4 (`debug.json`).
- Phase 1 reference: TotalSegmentator 2.18.0.
- Pediatric conversion: `dcmrtstruct2nii` with `pydicom<3` (`fetch_sb.py:L7`).
- The environment that ran the local statistics scripts is not recorded. The local Python at the time of writing is
  3.14.6 with scipy 1.16.3, numpy 2.5.2, pandas 3.1.0.

---

## 12. Inconsistencies and caveats found

1. **Step counts.** Docs say "20,000 steps" for all methods. Federated S-A runs actually ran 20,100 steps (67 × 300),
   FedAvg-cm 26,100 (not 26,000), and local-only arms 20,000 *per site* (60,000 / 80,000 in total), while each
   federated site did 6,700 (S-A) or 5,000 (S-B) local steps (Section 0.3).
2. **Validation split.** The old manuscript (`paper/content.py:L231`) says "official training, validation and test
   splits". TotalSegmentator v3 has only train/test; validation is a seeded 10 % of each institute's training subjects
   (`prepare_data.py:L90-101`).
3. **Naive baseline.** The run-matrix comment says "unannotated structures trained as absent". Under `model.presence`
   the empty-mask prompts receive *no mask loss* (`train.py:L58-61`), so the conflict enters only through presence and
   coarse targets (Section 4.4).
4. **"MENU" and "ConDist" 2D arms.** These are components of FedCLASP (label-aware rows; positive-only prompt
   distillation), not re-implementations of Fed-MENU or ConDistFL. Only `SA3D_condist` implements ConDistFL's
   background-voxel KL.
5. **Old manuscript's automatic-mode description** (`paper/content.py:L220-224`) omits the per-class
   largest-3D-component post-processing that `auto` applies (`evaluate.py:L249-251`); says "box around the main
   component", whereas the code keeps all components ≥ 10 % of the largest; and says "peaks above 0.05", whereas the
   code uses ≥ 0.05.
6. **Presence threshold.** The README example uses `prompt.presence_threshold=0.5`, which is also the code default
   (`evaluate.py:L183`). All main runs used 0.3 (config.json), chosen on pilot validation scans
   (`phase2_sa_runs.yaml:L59-63`).
7. **Loose box and augmentation.** `loose` prompts use the 3D box from the *un-augmented* volume, while the slice and
   target are rotated and scaled (`data.py:L170-185`), so loose boxes do not follow the augmentation.
8. **Coarse KD term.** It covers the full 64 × 64 grid including padding cells (`train.py:L250-251`), unlike
   $\mathcal L_{loc}$, which uses only the slice's cells.
9. **FFA seeds.** The frozen `*.B` factors are identical across the three FFA seeds (`freeze_seed` 0,
   `model.py:L121`).
10. **FedAvg weights and $\pi_c$.** Both count labelled slices over *all* 117 structures, not slices showing the site's
    annotated structures (`prepare_data.py:L72`, `train.py:L611-613`).
11. **`best_val`.** With `keep=last`, `summary.json` `best_val` and `status.json` "best validation Dice" are the maxima
    over validations, not the score of the evaluated (final) model.
12. **Class-token count.** `model_info.json` says "class_tokens (117 x 256)", but the parameter (and `presence_head.query`)
    is 118 × 256; row 0 is unused but trained and counted.
13. **Holm families depend on generation time.** The S-A table (11 comparisons) predates the P2, P4 and cm arms;
    rerunning `phase2_summary.py` on the current YAML would add them to the family. The S-B 159-patient table has 6
    comparisons, the 338-patient table 8. Statistics for P2, P4, cm and b3, and the merge of the full S-B evaluation,
    come from scripts not in the repository.
14. **S-B scan counts.** The "test scans" column in `tableSB1_main` counts 339 (or 160) scans, but patient-level
    analyses use 338 (159), because one paediatric test scan has no scored reference.
15. **Old manuscript caption** "FedCLASP without reweighting has two seeds" (`paper/content.py:L299`) is outdated:
    `SB_fedclasp_norw_s0`–`s2` all finished and were evaluated (`status.json`).
16. **Success criterion.** The manuscript's success rule (p < 0.05 *and* a gain ≥ 0.020) is not in any analysis
    script.
17. **3D mirroring.** The 3D nnU-Net baselines and the Phase 1 nnU-Net use nnU-Net's default mirroring augmentation and
    test-time mirroring on all axes (0, 1, 2), including left–right (`debug.json` of `SA3D_*` and `nnUNet`), although
    many classes are lateralised. The 2D pipeline explicitly avoids flips for this reason (`data.py:L119`).
18. **Uncommitted and untracked code.** `evaluate.py`, `train.py`, `fetch_sb.py`, `nnunet_prepare.py`,
    `kaggle_notebook.py` and the run YAMLs have uncommitted edits. `fedmed_lora/partial3d.py`, `phase2_confusion.py`,
    `phase2_dx_stats.py`, `phase2_grad.py`, `phase2_sb_stats.py`, `configs/label_sets/sa_p4.yaml` and `sb_p2.yaml` are
    untracked (`git status`), although reported runs and analyses depend on them. Eval logs of the early main runs cite
    `evaluate.py:418` where the current file has the same statement at L480, so those runs used an earlier
    `evaluate.py`; the diff shows the `auto`, `oracle` and `box3d` logic unchanged. Commit the working copy before
    submission so that cited lines are reproducible.
19. **Gradient-alignment docstring.** It says the prompt is "a tight-box prompt, as in training". The code uses the
    validation-style tight box + $\mathcal U(0,20)$ only, not the training prompt mix (`phase2_grad.py:L88`).
20. **S-A "unknown" site.** Configs and docs call it "the paediatric group", but it is defined by a missing institute
    value and includes adults (age 0–115 y, median 6 y; 284 of 299 scans have an age).
