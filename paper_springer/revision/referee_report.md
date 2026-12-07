# Referee Report

**Manuscript:** "Federated adaptation of the Segment Anything Model for whole-body CT: prompted segmentation transfers, automatic localisation does not"
**Recommendation: Major revision**

---

## 1. Summary of the submission

The manuscript asks whether a federated, partially labelled adaptation of the Segment Anything Model (SAM) can segment 117 whole-body CT structures *without* a human prompt. The authors build FedCLASP (class tokens as prompts, a presence-and-localisation head for self-prompting, label-aware token averaging, annotation-frequency loss reweighting, and prompt-space distillation), benchmark it against eleven federated, personalised and partial-label baselines plus two federated 3D nnU-Net models (three seeds each), in a simulated three-site federation built from TotalSegmentator (1,895 scans) and a "real" federation of four public datasets (339 test scans). The headline findings are negative and clearly reported: (i) with oracle boxes, federated SAM matches centralised training (Dice ≈ 0.83); (ii) without prompts it collapses (0.16–0.31 federated, 0.42 centralised); (iii) an oracle-substitution/Shapley decomposition attributes 69% of the automatic-mode gap to localisation, with rib/vertebra level confusion as the dominant symptom; (iv) a compute-matched FedAvg erases FedCLASP's advantage, and FedAvg wins by 0.053 Dice in the real federation; (v) federated 3D nnU-Net models (0.56) beat automatic federated SAM (0.31) by ~0.25 Dice. A pre-specified decision rule is reported as failing three of four criteria, and the paper is explicitly framed as a diagnostic benchmark rather than a new state of the art.

## 2. Significance and novelty assessment

### Strengths

1. **A genuinely untested question, answered at scale.** No prior study combines >100 structures, partial labels, automatic prompting and federated training; the closest works each cover a handful of abdominal organs [1–3]. The benchmark of twelve 2D methods plus two federated 3D models with three seeds each is, to my knowledge, the largest controlled comparison in federated medical segmentation, exceeding the scope of recent FL segmentation benchmarks [4].
2. **Exceptional methodological honesty.** The pre-specified decision rule (Section 3.8, Table 5), the compute-matched FedAvg control, and the willingness to publish a negative result for the proposed method are all practices that top venues increasingly demand but rarely receive. The matched-compute finding — that a 1.3× step-cost difference explained FedCLASP's entire advantage is exactly the kind of control missing from most federated SAM papers [5, 6].
3. **The failure analysis is the real contribution.** The oracle-substitution design (true presence / true boxes / both), the Shapley split, the "where masks land" overlap analysis, and the gradient-alignment measurement that explains *why* the real federation reverses the partial-label advantage, together form a transferable evaluation template for promptable segmentation. The level-confusion finding connects to a known, hard problem in spine imaging.
4. **Statistics are above the field's standard.** Paired Wilcoxon tests, percentile bootstrap CIs on per-patient differences, Holm correction within comparison families, and seed-aware reporting of mean ± SD are all correct choices and align with current recommendations for validation in medical image analysis.

### Weaknesses (why major revision, not acceptance)

1. **The generality of the headline conclusion outstrips the evidence.** "Federated 3D models are currently the better automatic choice" is established only against a 2D SAM ViT-B with a 2D slice-wise localiser. The authors acknowledge that natively 3D promptable models may localise better, but given that this is the paper's central claim, a 3D SAM variant or at least a stronger discussion is needed (see Major 1).
2. **The "real federation" is still four public datasets**, re-sampled to a common grid and mapped onto TotalSegmentator classes. Label-definition shift (e.g., KiTS23 kidney masks including tumour) is entangled with domain shift; the P4 control is helpful but does not fully resolve this (see Major 2).
3. **Privacy is the motivation but is never operationalised.** No secure aggregation, no differential privacy, no communication-cost measurements — the latter particularly surprising given that cheap communication is the standard argument for LoRA-based federated SAM [6, 7] (see Major 5).
4. **Reproducibility materials are not available at review time.** The code-availability statement is a promise ("will be made available on publication"), and the manuscript carries unresolved author/affiliation/funding placeholders and a missing AI-tools statement (see Major 8 and Minor 1).

## 3. Benchmarking against the published literature

### 3.1 Positioning (Table 1 of the manuscript)

I verified the studies the manuscript claims as closest prior work. All exist and are characterised accurately:

| Study (as cited) | Venue | Scope | FL | Partial labels | Automatic | Verified accuracy |
|---|---|---|---|---|---|---|
| Fed-MENU (Xu et al.) | IEEE TMI 2023 | abdominal organs, inconsistent labels | yes | yes | yes (CNN) | Correct [1] |
| ConDistFL (Wang et al.) | MICCAI-W 2023 | abdominal CT, partial annotation | yes | yes | yes (CNN) | Correct [2] |
| Kim et al. | MedIA 2024 | 8 abdominal datasets, 7 organs, distillation | yes | yes | yes (CNN) | Correct [8] |
| Fed3D-KDNet (AlZubi & Mukhtar) | IEEE Access 2025 | SAM 3D + auto prompts, weak labels | yes | yes | yes | Correct [3] |
| MaskSAM (Xie et al.) | ICCV 2025 | auto-prompt SAM, mask classification | no | no | yes | Correct [9] |
| FedSA-LoRA / FFA-LoRA / IAT | ICLR 2025 / ICLR 2024 / ICML 2026 | federated LoRA specifics | yes | no | no | Correct [6, 10] |
| pFedSAM | ICASSP 2026 | personalised federated SAM | yes | no | yes | Correct [5] |
| FedFMS | MICCAI 2024 | federated SAM ≈ centralised | yes | no | prompted | Correct (claim concerns prompted mode) |

The claim that no prior study combines the five properties of this work is consistent with my own searches, including recent FL segmentation benchmarks that emerged in 2026 [4, 11]. The Table 1 disclaimer that results are not comparable across studies is appropriate and honest.

### 3.2 Are the reported metric levels plausible against the literature?

Cross-study comparison is complicated by the 117-structure, per-patient, missed-structure-as-zero scoring, which no prior paper uses; the authors are right not to force comparability. Directional checks:

- **Central nnU-Net, 0.865 Dice on the S-A test set.** TotalSegmentator's own paper reports mean Dice around 0.89–0.90 across its structures with a specialised nnU-Net configuration [12], and independent validations confirm strong abdominal-organ accuracy with weaker small/diffuse structures [13]. 0.865 under the harsher per-patient, missed-as-zero scoring and a ResEnc-M configuration is plausible, arguably conservative.
- **Prompted federated SAM, 0.835 with oracle boxes.** Consistent with the SAM fine-tuning literature: MedSAM and related adaptations reach high Dice when well prompted but degrade with prompt quality and object complexity [14], and the comprehensive empirical study of SAM fine-tuning finds parameter-efficient encoder+decoder adaptation to be the strongest strategy [15], which matches the LoRA design here. The large oracle-box (0.83) vs single-3D-box (0.60) drop is a useful, sobering datum for the interactive-use argument that papers such as MedSAM rely on [14].
- **Automatic federated SAM, 0.16–0.31.** No directly comparable number exists; MaskSAM and AutoProSAM report strong auto-prompting results, but on 3–13 organ benchmarks with central training and dedicated 3D pipelines [9, 16]. The manuscript's own centralised 2D SAM at 0.418 makes the federated numbers credible rather than anomalous.
- **Federated 3D nnU-Net, 0.56 under P1 partial labels.** Consistent with the nnU-Net Revisited position that carefully trained CNNs remain the reference standard for 3D segmentation [17]; the ~0.30 drop from the central model (0.865) quantifies the partial-label + federation penalty on 117 structures, far larger than the gaps reported on 7–13 abdominal organs [1, 2], which is itself an informative scaling result.
- **Level confusion in ribs/vertebrae.** This is a well-documented failure mode: the VerSe benchmark and successor work show that vertebral *labelling* (counting levels) is the hard part of spine segmentation, distinct from segmentation itself [18, 19]. The manuscript's discussion misses this literature entirely — a notable omission, because off-the-shelf spine labellers exist and could have been tested as a fourth localiser (see Major 4).

Overall: the numbers are internally consistent (I verified the arithmetic of the splits, site weights and abstract-level claims against Tables 2–5; all reconcile) and plausible relative to the field.

## 4. Major comments

**Major 1 — The central conclusion rests on a single 2D backbone with a 2D localiser.**
The abstract and conclusion state that "federated 3D models are currently the better automatic choice". The experiments support this for SAM ViT-B adapted slice-wise with a per-slice coarse-map localiser. Two of the paper's own findings point the other way: with good boxes SAM is an excellent segmenter (0.789 with central-nnU-Net boxes), and the failure is entirely localisation. Since natively 3D promptable models exist (e.g., SAM-Med3D, cited as [35]) and 3D context is precisely what level counting requires, the claim should be weakened, or a 3D-capable SAM variant (or a 2.5D localiser using adjacent slices) should be added. At minimum, the title/abstract should make clear that the negative result is specific to 2D ViT-B self-prompting.

**Major 2 — Confounding of label-definition shift and domain shift in S-B.**
The real-federation result (FedAvg +0.053 over FedCLASP) is the paper's strongest evidence against the method, yet S-B mixes dataset shift with systematically different label conventions (KiTS23 kidney+tumour, paediatric RT contours, AMOS mappings to background). The P4 control shows the *label structure* alone does not explain the loss, but it cannot separate *label definition* shift from *image* domain shift. Please state explicitly which S-B failures are label-convention artefacts (e.g., a kidney mask scored against a tumour-exclusive reference) and consider an error taxonomy for S-B analogous to Figure 6.

**Major 3 — The simulated federation S-A conflates site identity with label sets.**
In S-A, each site's label set is assigned by the authors (P1), and site U is almost entirely paediatric (median age 6). Site-level effects (scanner, age) and label-set effects are therefore not fully separable in the main federation; the P2/P4 controls address label structure but the paediatric confound (site U contributes 22 structures with 247 training scans) is never analysed separately. Please report per-site results for S-A, or justify why pooling them is safe.

**Major 4 — The localiser-swap experiment stops short of the obvious fourth localiser.**
Given that rib/vertebra level confusion is the flagship finding, and that dedicated vertebra labelling/segmentation pipelines are mature and publicly available [18–20], the localiser ladder (2D coarse maps → 3D self-prompting → federated 3D boxes → central nnU-Net boxes) should include, or at least discuss, a dedicated spine/whole-body labeller. If a commodity vertebra-counting model supplies boxes, federated SAM might already be competitive for the musculoskeletal group; if it is not, the "federated localiser gap" claim is sharpened. Either outcome materially strengthens the paper.

**Major 5 — Privacy and communication costs are asserted, not measured.**
The motivating premise is that hospitals cannot share images, yet the federation is simulated in one process with no secure aggregation, no DP, and — more importantly for the LoRA-federated-SAM literature [6, 7] — no measurement of communication volume (parameters per round × rounds × sites) or of the server-side aggregation cost. Please add a communication-cost table (FedAvg vs FedCLASP vs personalised variants) and temper privacy claims to "feasibility under the honest-but-curious, no-DP assumption".

**Major 6 — Threshold and hyperparameter provenance.**
The presence threshold (0.3), the box-region rule min(0.5, 0.5·m_c), the distillation teacher threshold (0.9), the KD weight (0.5) and the reweighting exponent are all described as chosen on pilot/validation runs, but no sensitivity analysis is provided for any of them. Since automatic-mode Dice is highly sensitive to the precision/recall trade-off of the presence head (missed structures score 0), a sensitivity table for at least the presence threshold and the reweighting weight is required.

**Major 7 — Statistical power and seed variance in S-B.**
FedCLASP's S-B SD across seeds is 0.063 — larger than most of the reported between-method differences (e.g., FedCLASP w/o reweighting differs by 0.035). With three seeds, seed-level instability and patient-level pairing may be confounded; please report per-seed per-dataset results (Supplementary Table S6 partly does), and discuss whether the S-B ordering of FedCLASP variants is stable across seeds. Also clarify why the compute-matched FedAvg control was not run for P2, given that the P2 conclusion (+0.052) is one of the paper's few positive claims for FedCLASP.

**Major 8 — Reproducibility and editorial completeness.**
The manuscript cannot be reproduced from its current state: no code repository (even anonymised), no statement on AI-tool use, unresolved author/affiliation/funding placeholders. For a benchmark paper whose value is the evaluation protocol itself, releasing the site-assignment scripts, label mappings, split files and per-patient results *at review time* should be a condition of acceptance. I also ask the authors to state whether the TotalSegmentator "one scan = one patient" assumption was checked for duplicate patients, since it affects the bootstrap CIs.

## 5. Minor comments

1. Replace all [TODO] placeholders (title page, AI-tool statement, acknowledgements, funding, code availability). Several are required by the journal's policy.
2. Page 14: "Mann–Whitneyp = 0.006" — spacing/typographic error (also check the second instance on the same page).
3. Abstract: "42% of ribs and vertebrae were segmented at a neighbouring level" — the text reports 41.6% *of the structures present*; make the denominator consistent.
4. Table 1: "Data as described in each paper's abstract" — for Kim et al. and Wan et al., please verify structure counts against the full papers, not abstracts.
5. Table 3: NSD is reported for S-A but not S-B (Table 4). Either add NSD to Table 4 or state why it is omitted.
6. Figure 6a percentages: confirm they sum to 100% per row; as printed, several rows appear not to.
7. Reference [1]: the TotalSegmentator paper describes 104 structures/1,204 scans; you use v3.0.0 with 117 structures and 1,939 scans. Cite the version-specific release (or its documentation) alongside the paper.
8. Reference [19] (SAM-Med2D) is an arXiv preprint with a DOI formatted as a journal citation; harmonise.
9. Section 3.9: "sites were simulated sequentially in one process" — this belongs in the limitations, not only in implementation details, for readers who skim.
10. The phrase "eleven federated, personalised and partial-label baselines" in the abstract is ambiguous (some baselines are neither federated nor personalised — e.g., naive training, centralised). Consider "twelve 2D reference methods".
11. Equation 4: state the value of the Dice term weight relative to the cell-wise BCE; as written, the factor 10 is explained but the Dice term's relative scale is not.
12. Figure 7: the coarse-map panel is informative but the caption should state the colour scale and that white outlines are reference contours of *other* structures.
13. Check "KiTS23 (489 cases)" against the challenge release you cite [52]; the manuscript's own Table 2 splits total 489, but the publicly released case count has changed across challenge versions.
14. The local training row in Table 4 (0.577) exceeding centralised (0.557) deserves a sentence: it is an important consequence of per-dataset scoring and domain shift, and readers will initially find it paradoxical.
15. "FedAvg won by 0.053 in the real federation" (abstract) — clarify this is FedCLASP minus FedAvg, to avoid implying a comparison against all methods.

## 6. Assessment of claims vs evidence

| Claim | Evidence in paper | Verdict |
|---|---|---|
| Prompted segmentation transfers under federation and partial labels | Table 3 (0.831–0.835 vs 0.847 central), Fig. 4a | Supported |
| Automatic federated SAM fails; localisation is the dominant cause (69%) | Shapley decomposition, Fig. 5; consistent across FedAvg and centralised | Supported, well controlled |
| FedCLASP's advantage is explained by compute, not design (S-A) | Compute-matched FedAvg +0.018 | Supported; strongest single result |
| FedCLASP helps when label sets are disjoint (P2) | +0.052/+0.084, but no compute-matched control | Supported with the caveat of Major 7 |
| Federated 3D models are the better automatic choice | FedAvg-3D 0.560 vs FedCLASP 0.305 | Supported for 2D ViT-B SAM only (Major 1) |
| No prior work combines >100 structures + partial labels + auto prompts + real federation + 3D baselines | Table 1; my searches found none | Supported [1–3, 8, 9] |

## 7. Recommendation and rationale

**Major revision.** This is a carefully executed, unusually honest benchmark whose failure analysis will be cited by anyone building promptable segmentation systems, and whose controls (matched compute, oracle substitution, gradient alignment) set a standard the federated-imaging field needs. It is not currently acceptable at a Q1 journal for four reasons: the headline conclusion exceeds the 2D ViT-B evidence (Major 1), the real-federation confounds are not fully dissected (Major 2), privacy and communication costs are asserted rather than measured (Major 5), and the reproducibility package is absent (Major 8). All are fixable without new model training except possibly Major 4, which requires only an additional localiser swap rather than a new method. If the authors deliver these, the paper's diagnostic contribution justifies publication on its own terms — as a rigorous negative result, which is what it set out to be.

## References

1. Xuanang Xu, Han Deng, Jaime Gateño, et al. Federated Multi-Organ Segmentation With Inconsistent Labels. IEEE Transactions on Medical Imaging. 2023. doi:10.1109/tmi.2023.3270140.
2. Po-Chuan Wang, Chen Shen, Weichung Wang, et al. ConDistFL: Conditional Distillation for Federated Learning from Partially Annotated Data. Lecture notes in computer science. 2023. doi:10.1007/978-3-031-47401-9_30.
3. Tareq Mahmod Alzubi, Hamza Mukhtar. Federated Knowledge Distillation With 3D Transformer Adaptation for Weakly Labeled Multi-Organ Medical Image Segmentation. IEEE Access. 2025. doi:10.1109/access.2025.3569073.
4. Meilu Zhu, Zhiwei Wang, Axiu Mao, Yuxing Li, Xiaohan Xing, Yixuan Yuan, et al. FL-MedSegBench: A Comprehensive Benchmark for Federated Learning on Medical Image Segmentation. arXiv. 2026. doi:10.48550/arxiv.2603.11659.
5. Tong Wang, Xingyue Zhao, Linghao Zhuang, et al. pFedSAM: Personalized Federated Learning of Segment Anything Model for Medical Image Segmentation. IEEE International Conference on Acoustics Speech and Signal Processing. 2026. doi:10.1109/icassp55912.2026.11464856.
6. Pengxin Guo, Shuang Zeng, Yanran Wang, et al. Selective Aggregation for Low-Rank Adaptation in Federated Learning. International Conference on Learning Representations. 2025. doi:10.48550/arxiv.2410.01463.
7. Mothilal Asokan, Joseph Geo Benjamin, Mohammad K. Yaqub, et al. A Federated Learning-Friendly Approach for Parameter-Efficient Fine-Tuning of SAM in 3D Segmentation. Lecture notes in computer science. 2025. doi:10.1007/978-3-031-77610-6_21.
8. Soopil Kim, Heejung Park, Myeongkyun Kang, et al. Federated learning with knowledge distillation for multi-organ segmentation with partially labeled datasets. Medical Image Analysis. 2024. doi:10.1016/j.media.2024.103156.
9. Xie B, Tang H, Duan B, Cai D, Yan Y, Agam G. MaskSAM: Auto-Prompt SAM with Mask Classification for Volumetric Medical Image Segmentation. 2025 IEEE/CVF International Conference on Computer Vision (ICCV). 2025. doi:10.1109/iccv51701.2025.02264.
10. Xingyue Zhao, Wenke Huang, Linghao Zhuang, Haoran Wu, Anwen Jiang, Zhifeng Wang, et al. Shift-Dependent Asymmetry: Orthogonal Inverse Low-Rank Adaptation for Federated Medical Segmentation. International Conference on Machine Learning. 2026. doi:10.48550/arxiv.2606.08687.
11. Junbin Mao, Xu Tian, J ZHU, Ludi Li, Jin Liu. Benchmark Evaluation of Federated Learning on Multi-organ Images. arXiv. 2026. doi:10.48550/arxiv.2607.08219.
12. Jakob Wasserthal, Hanns-Christian Breit, Manfred T. Meyer, et al. TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images. Radiology Artificial Intelligence. 2023. doi:10.1148/ryai.230024.
13. G Lappas, N Patlakas-Giavridis, P Giannikopoulos, et al. Multifaceted validation of TotalSegmentator performance in abdominal organ segmentation on CT scans integrated in clinical-grade PACS. European Journal of Radiology Artificial Intelligence. 2026. doi:10.1016/j.ejrai.2026.100090.
14. Ma J, He Y, Li F, Han L, You C, Wang B. Segment anything in medical images. Nature Communications. 2024. doi:10.1038/s41467-024-44824-z.
15. Hanxue Gu, Haoyu Dong, Jichen Yang, et al. How to build the best medical image segmentation algorithm using foundation models: a comprehensive empirical study with Segment Anything Model. The Journal of Machine Learning for Biomedical Imaging. 2025. doi:10.59275/j.melba.2025-86a6.
16. Chengyin Li, Rafi Ibn Sultan, Prashant Khanduri, et al. AutoProSAM: Automated Prompting SAM for 3D Multi-Organ Segmentation. IEEE Winter Conference on Applications of Computer Vision. 2025. doi:10.1109/wacv61041.2025.00352.
17. Fabian Isensee, Tassilo Wald, Constantin Ulrich, et al. nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation. Lecture notes in computer science. 2024. doi:10.1007/978-3-031-72114-4_47.
18. Anjany Sekuboyina, Malek El Husseini, Amirhossein Bayat, et al. VerSe: A Vertebrae labelling and segmentation benchmark for multi-detector CT images. Medical Image Analysis. 2021. doi:10.1016/j.media.2021.102166.
19. Nikolas Leßmann, Bram van Ginneken, Pim A. de Jong, et al. Iterative fully convolutional neural networks for automatic vertebra segmentation and identification. Medical Image Analysis. 2019. doi:10.1016/j.media.2019.02.005.
20. Liebl H, Schinz D, Sekuboyina A, Malagutti L, Löffler MT, Bayat A, et al. A computed tomography vertebral segmentation dataset with anatomical variations and multi-vendor scanner data. Scientific Data. 2021. doi:10.1038/s41597-021-01060-0.
