# FedCLASP paper: Springer Nature submission package

Built 2 December 2026. Template: official Springer Nature `sn-jnl` v3.1 (December 2024), two-column layout (`iicol`),
numbered references (`sn-mathphys-num`). Framing: benchmark and failure analysis (the decision rule's criteria 2-4
failed, so the paper does not claim a new state of the art).

## What is in `submission/`

| File | What it is |
|---|---|
| `FedCLASP_Manuscript.pdf` | The compiled paper: 23 pages in Springer's two-column template (about 7,000 words of text, 9 figures, 5 tables, 63 references) |
| `FedCLASP_LaTeX_source.zip` | Flat LaTeX source: `main.tex`, `main.bbl`, `references.bib`, `sn-jnl.cls`, `sn-mathphys-num.bst`, `Fig1.pdf`-`Fig9.pdf`. Tested in an empty folder: compiles with the bundled `.bbl` and with `bibtex`, 0 errors, 0 undefined references, same 23 pages |
| `FedCLASP_Supplementary_Information.pdf` | 5 pages, Tables S1-S7 (single-column `sn-jnl`) |
| `FedCLASP_Supplementary_Code.zip` | Anonymised code, configuration, site assignment, splits and per-patient results for the reviewers (about 80 MB), built by `revision/build_release.py`; upload as supplementary material. Rebuild it after new results, before `package.py` copies it |
| `FedCLASP_Cover_Letter.docx` | Cover letter with [placeholders] for journal, editor and authors |
| `Figures/` | Each figure as vector PDF and as a 600-dpi PNG, for upload as separate artwork if the journal asks |

Page count: Springer's two-column template has a smaller text block (160 x 216 mm) and larger reference type than an
IEEE journal, so these 23 pages correspond to roughly 15 IEEE-style pages. The text is about 7,000 words, below the
8,500-11,000 words of the Springer guide. Springer re-typesets accepted papers itself.

## To do before submission (only the authors can do these)

1. **Choose the journal** and read its *Submission guidelines*: abstract structure (the paper uses Purpose / Methods /
   Results / Conclusion), word limit, reference style (change `sn-mathphys-num` in `\documentclass` if needed), the
   heading of the declarations, single- or double-blind review, and whether it wants single column (remove `iicol`).
2. Replace every `[TODO ...]` in `manuscript/main.tex`, `supplementary/supplementary.tex` and the cover letter: author
   names, affiliations, institutional e-mail addresses, ORCIDs (entered in the submission system), acknowledgements,
   funding, competing interests, author contributions (CRediT), code repository URL.
3. **Ethics statement** (Declarations): a draft is given for public, de-identified data; confirm the wording.
4. **AI-use statement**: drafted at the end of Methods ("Implementation", "Use of AI tools"); check that it matches how
   you worked and edit it in your own words.
5. **Commit the code** that produced the reported numbers (several files are uncommitted or untracked, see
   `notes/methods_spec.md` section 12), and add the analysis scripts in `analysis_scripts/` (criterion 3, P2/P4/compute
   controls, S-B disjoint labels and teacher check, SAM with 3D boxes, GPU hours) to the repository before you publish
   the code link.
6. Keep the manuscript out of a public repository (add `paper/` and `paper_springer/` to `.gitignore` if the repo is
   public).
7. Change the Kaggle account passwords and expire the API tokens when the project is finished.

## Caveats worth knowing (all stated or handled in the paper)

- The 2D "MENU-style" and "ConDist-style" arms are FedCLASP's own components, not the published Fed-MENU or ConDistFL.
- Federated S-A runs did 20,100 steps (67 rounds); compute-matched FedAvg 26,100.
- The controls (compute, P2, P4, S-B P2) and the 3D-box analyses are separate Holm families.
- Which 3D seed supplied the boxes for each 2D seed in the SAM + 3D-box runs is not recorded.
- The 3D nnU-Net baselines used nnU-Net's default mirroring augmentation (including left-right).

## How everything is regenerated

| Output | Script (in `figures_src/` unless stated) |
|---|---|
| Fig. 1 workflow, Fig. 3 architecture | `fig1_workflow.py`, `fig3_architecture.py` (python-pptx, exported by PowerPoint; editable `.pptx` next to them) |
| Fig. 2, 4, 5, 6, 8, 9 | `make_data_figs.py` (reads `results/` and `notes/*.txt`) |
| Fig. 7 and the Fig. 3 images | `xai_infer.py` (local inference with the FedCLASP seed-0 checkpoint on test scan s0038), `xai_assets.py`, `fig7_qualitative.py` |
| CT thumbnails | `make_thumbs.py` |
| Table rows (main and supplement) | `make_tables.py`, `make_supp_tables.py` |
| References | `notes/references.bib` (73 verified entries, report in `notes/reference_check.md`) -> `bib_compact.py` -> `manuscript/references.bib` |
| Package and tests | `bash figures_src/package.sh` |

Method details with source lines: `notes/methods_spec.md`. Re-run outputs used by the paper: `notes/crit3_out.txt`,
`notes/new_arms_out.txt`, `notes/p4_cm_out.txt`, `notes/grad_report.txt`.
