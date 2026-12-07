# Revision plan: supervisor's referee report (major revision), 7 Dec 2026

Base text: the user's Overleaf copy (`Federated_SAM_for_whole_body_CT.zip`, unpacked to `revision/base/`), which differs from
`manuscript/main.tex` only in Overleaf compile fixes, the S6a caption and the missing AI-use statement. The revision
starts from that copy and carries the AI-use statement over from `manuscript/main.tex`.

Kaggle: 16 accounts, 480 GPU-h left this week (quota checked 7 Dec 00:10 Dhaka). Tokens only through FEDMED_ACCOUNTS_FILE.

| # | Comment | Action | Needs GPU | Where in the revision |
|---|---|---|---|---|
| M1 | Conclusion rests on a 2D ViT-B with a 2D localiser | Narrow title, abstract, discussion and conclusion to 2D slice-wise self-prompting; discuss natively 3D promptable models; add the TotalSegmentator localiser (M4) as a 3D whole-body localiser that needs no federation; 2.5D-context head as an extra localiser if time allows | eval (M4); optional training (2.5D) | Title, abstract, 3.7, 4.3, 4.4, limitations |
| M2 | S-B confounds label-definition and domain shift | (a) per-structure oracle Dice by dataset: local (own convention) vs federated (pooled convention) shows where definitions conflict; (b) KiTS23 rescored against kidney without tumour; (c) S-B error taxonomy like Fig. 6 from saved automatic label maps | eval job on S-B hosts (c, b) | New S-B paragraph + Supplementary table |
| M3 | S-A site identity confounded with label sets; paediatric site U never analysed | Per-site automatic Dice (J, O, U) for all arms; FedCLASP - FedAvg per site with CIs; annotated / not annotated per site | none | Results 3.2 + Supplementary table |
| M4 | Localiser swap stops before a dedicated spine / whole-body labeller | TotalSegmentator 2.18 (public weights, never trained on our test scans) as localiser: (i) boxes for all structures, (ii) boxes for ribs and vertebrae only, own self-prompting for the rest; on all 109 scans and the 65-scan clean subset | eval jobs (3 seeds x FedCLASP / FedAvg / central) | Fig. 8, Section 3.4, Table 5 C2 note |
| M5 | Privacy and communication asserted, not measured | Communication table from logged payloads (MB per round x rounds, both directions, fp32) for every arm incl. 3D nnU-Net; server aggregation time measured; privacy wording "honest-but-curious server, no secure aggregation or DP" | none | Methods 2.9 + new table + limitations |
| M6 | No sensitivity analysis for thresholds | (a) presence threshold 0.1-0.7 and box-region fraction 0.3/0.5/0.7, test set, FedCLASP / FedAvg / central x 3 seeds (eval only); (b) reweighting strength gamma in w_c = (pi_bar/pi_c)^gamma: 0, 0.5 (new), 1 on S-A and S-B x 3 seeds; (c) distillation weight 0.25/1.0 and teacher threshold 0.7 on S-A x 3 seeds | eval + 15 training runs | New sensitivity table (Supplement) + Methods text |
| M7 | S-B seed variance; no compute-matched FedAvg under P2 | Per-seed per-dataset S-B table and sign consistency across seeds; compute-matched FedAvg under P2 on S-A and S-B (26,100 / 26,000 steps) x 3 seeds | 6 training runs | Results 3.3 + 3.6, Supplement |
| M8 | Reproducibility; duplicate patients | Release package (code, configs, label sets, splits, site assignment, per-patient results) prepared locally; public/anonymous link only after the user approves; duplicate-patient check on TotalSegmentator by vertebra-volume fingerprints | none | Data/code availability, Methods 2.2 |
| m1 | TODO placeholders | AI-use statement filled; author, affiliation, funding, CRediT need the user | - | Title page, back matter |
| m2 | "Mann-Whitneyp" | Reworded so p never follows the test name directly | - | 3.6 |
| m3 | 42% denominator | "41.6% of the ribs and vertebrae present" everywhere | - | Abstract, 3.3 |
| m4 | Table 1 counts | Kim et al. and Wan et al. checked against the full papers | web | Table 1 |
| m5 | NSD missing for S-B | NSD column added to Table 4 | none | Table 4 |
| m6 | Fig. 6a rows | Check sums; state the rounding and the left-right twin share | none | Fig. 6 caption |
| m7 | TotalSegmentator v3.0.0 citation | Cite the Zenodo v3.0.0 record next to the paper | web | Refs |
| m8 | SAM-Med2D formatted as journal | Fix .bib entry type | - | Refs |
| m9 | Sequential simulation | Into limitations | - | 4.4 |
| m10 | "eleven ... baselines" ambiguous | "eleven 2D reference methods (centralised, local, federated, personalised and partial-label)" | - | Abstract, intro |
| m11 | Eq. 4 Dice-term scale | State the weights (10 for cell BCE, 1 for Dice) | - | 2.3 |
| m12 | Fig. 7 caption | Colour scale and what the white outlines are | - | Fig. 7 |
| m13 | KiTS23 489 cases | "the 489 cases of the public KiTS23 training release" | - | 2.2 |
| m14 | Local > centralised in Table 4 | One sentence: per-dataset scoring, no label conflict, no domain shift | - | 3.6 |
| m15 | "FedAvg won by 0.053" | "FedAvg exceeded FedCLASP by 0.053" | - | Abstract |
