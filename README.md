# EAKD-RCF: Entropy-Driven Adaptive Knowledge Distillation with Reliable Candidate Fusion and Selection

Official reproducible codebase, verified experimental results, statistical analysis scripts, and publication-grade figures & tables for:

> **Entropy-driven adaptive knowledge distillation with reliable candidate fusion and selection for imbalanced binary classification** (*Scientific Reports* final submission-aligned release **`v1.5.7-submission.1`**).

> **Release Scope Notice**: Release **`v1.5.7-submission.1`** synchronizes all final submission figures (Main Figs. 1–8 and Supplementary Figs. S1–S18 incl. S2a/S2b and restored 13-group Fig. S7b), cleaned supplementary tables (37 formal tables + 2 methods tables), plotting scripts, and reproducibility documentation with the revised *Scientific Reports* submission. **The frozen EAKD-RCF algorithm (`src/frozen_core/`), frozen experimental configurations (`configs/`), formal predictions, and numerical experimental results remain 100% unchanged** from `v1.5.6.2-revision.1` (`10.5281/zenodo.25532297`); no models were retrained or re-optimized.

---

## 1. Frozen Algorithm & Configuration Integrity

- **Frozen Algorithm**: `EAKD-RCF` (internal configuration ID `Final-A` / `A`).
- **Frozen Configuration Integrity Hashes (Distinct Objects)**:
  - **Logical configuration `seal()` SHA-256** (`FINAL_REVISED_CONFIG.json` canonical payload):
    `6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a`
  - **File-byte SHA-256** (`configs/formal_main_experiment.json`):
    `22f25ed7309472f4ee6fef3913a0047f729a25a17a9fb048afa30dde5d934495`
- **Leakage-Free Data Isolation (`M12-S` & `M13`)**:
  1. Outer 5-repeat × 5-fold stratified CV (seeds 42–46; external `Mammography` uses pre-locked grouped `balanced_group_kfold` keeping identical-feature groups 100% intact).
  2. Inside each outer training fold $D_{\text{train}}$, an 80/20 split separates $D_{\text{sub}}$ (imputation, one-hot encoding, `StandardScaler`, target-excluded 5-fold inner OOF teachers, and student MLP training) from $D_{\text{val}}$ (candidate calibration, 199-point MCC threshold search, and guarded RCF selection). Identical $D_{\text{sub}}$-trained models predict on both $D_{\text{val}}$ and $D_{\text{test}}$; outer test labels $y_{\text{test}}$ remain strictly isolated (`0.00e+00` perturbation diff).
  3. **EAKD**: Heterogeneous teachers (`LR` & `RF` with 3-fold Platt calibration; `XGBoost` kept raw by design) weighted by inverse raw Brier score produce soft targets $p_i^T$. Sample-specific temperature follows frozen $T(H) = 1 + H^2 \in [1, 2]$ ($\gamma = 2.0$), and fold-level global reliability $\bar{\lambda} \in [0.05, 0.50]$ is broadcast across $D_{\text{sub}}$. Student MLP (`64 -> 32 -> 1`, ReLU, dropout 0.1) optimizes Effective-Number weighted ($\beta = 0.999$) BCE + $T_i^2 D_{\text{KL}}$ plus auxiliary Brier penalty ($\mu_B = 0.05$).
  4. **RCF**: Evaluates always-available fixed fusion (`0.75 p^S + 0.25 p^T`), support-gated adaptive 10-feature fusion (`|D_val| >= 60` & both classes), and support-gated direct teacher candidates (`min(n_0, n_1) > 40` in $D_{\text{sub}}$) under ECE/Brier calibration guards. See `EXPERIMENT_PROTOCOL.md` and `docs/Supplementary_Methods_S1_S3_EN.md` for complete equations and frozen ablation rules.

<p align="center">
  <img src="figures/main/Fig04_performance_and_error_distributions.png" width="92%" alt="Fig. 4: Classification performance and positive-class probability error distributions"/>
</p>

---

## 2. Final Submission Figure & Table Locations (Author Vector vs. Programmatic Base)

| Asset Type | Authoritative Path | Count & Formats | Provenance |
|---|---|---|---|
| **Main Framework Figs. 1–3** | `figures/framework/Fig01..Fig03.*` | 3 figs × `{svg, pdf, png}` | Author-finalized vector schematics (SVG archived verbatim; PDF/PNG rendered directly from SVG). |
| **Main Experimental Figs. 4, 5, 7, 8** | `figures/main/Fig04,05,07,08.*` | 4 figs × `{svg, pdf, png}` | Author-finalized Times New Roman vector layouts from `figures/source_data/` (reproducible in programmatic base layout via `figures/scripts/generate_main_figures.py` -> `_repro_figures/main/`). |
| **Main Experimental Fig. 6** | `figures/main/Fig06_entropy_and_teacher_reliability.*` | 1 fig × `{svg, pdf, png}` | Directly script-generated in Times New Roman (`n = 108,130` OOF records; exact subsample `n = 4,000`: **3,637** correct, **363** incorrect). |
| **Supplementary Figs. S1–S18 (incl. S2a, S2b)** | `figures/supplementary/FigS01..FigS18.*` | 19 figs × `{svg, pdf, png}` | 100% script-reproducible via `figures/scripts/generate_supp_figures.py` -> `_repro_figures/supplementary/` (incl. restored 13-group `Fig. S7b`). |
| **Main Tables 1–6** | `tables/main/{csv,xlsx,docx,latex}/` | 6 tables × 4 formats | Verified authoritative values (`Table 6` serialized sizes in `KiB = bytes / 1024`). |
| **Formal Supplementary Tables S1a–S19** | `tables/supplementary/{csv,xlsx,docx,latex}/` | **37** formal tables (incl. `S9` & `S9b`) | Cleaned publication display names & headers, synchronized across CSV/XLSX/DOCX/LaTeX. |
| **Supplementary Methods S1–S3 (+ 2 Methods Tables)** | `docs/Supplementary_Methods_S1_S3_EN.md` | 3 sections + 2 tables | Complete KD tabular adaptations, deterministic RCF selection rules, and software environment. |

> **Non-Overwriting Plotting Guarantee**: Running `generate_main_figures.py` or `generate_supp_figures.py` writes to `_repro_figures/` by default and **never overwrites** the authoritative submission figures in `figures/main/` or `figures/supplementary/`.

---

## 3. Repository Directory Structure

```text
EAKD-RCF/
├── README.md                              # Project documentation (this file)
├── LICENSE                                # MIT code license
├── CITATION.cff                           # Machine-readable citation metadata (Concept DOI 10.5281/zenodo.25532296)
├── DATA_SOURCES.md                        # Official provenance, conversion & licensing for all 11 datasets
├── EXPERIMENT_PROTOCOL.md                 # Frozen EAKD-RCF mathematical & protocol specification
├── requirements_lock.txt                  # Exact frozen Python 3.8.15 dependency versions
├── SHA256SUMS.txt                         # Non-self-referential SHA-256 checksum manifest
├── configs/                               # Frozen config, approvals, input SHA256s & locked splits
├── docs/                                  # Known limitations, Supplementary Methods S1–S3, figure/table indices & captions
├── src/
│   ├── cli.py                             # Unified portable CLI (check-env, enumerate-tasks, run-smoke, export-and-stats)
│   ├── download_datasets.py               # Official external downloader & core SHA-256 verifier
│   ├── external/                          # UCI->KEEL converter & Mammography grouped splitter
│   └── frozen_core/                       # Complete frozen EAKD-RCF, 19 baselines, ablations & runners (UNCHANGED)
├── scripts/
│   ├── verify_public_release.py           # Leak, path, numerical/figure conflict & SHA-256 integrity audit
│   ├── reproduce_tables.py                # Recomputes core, external, controlled-IR & 3 prob-error aggregations (<1e-9)
│   ├── run_statistical_tests.py           # Recomputes 9-metric Friedman + 1,710 Wilcoxon-Holm pairs
│   ├── replay_predictions_audit.py        # Fold-level & per-sample replay verification + public coverage audit
│   └── benchmark_cpu_cost.py              # Matched single-threaded CPU component-level benchmark
├── results/
│   ├── core_9ds/                          # 9,225 core method-folds (41 configs), dataset/macro CSVs
│   ├── external/                          # 1,350 external method-folds (27 configs x 2 datasets)
│   ├── r156_verified/                     # Authoritative EXP01–EXP11 & R156.1 verified CSVs
│   └── historical_dev/                    # Separated historical exploratory dev probes (non-formal)
├── tables/
│   ├── main/                              # Main Tables 1–6 (CSV, XLSX, DOCX, LaTeX)
│   └── supplementary/                     # All 37 cleaned Supplementary Tables S1a–S19 (CSV, XLSX, DOCX, LaTeX)
├── figures/
│   ├── framework/                         # Author final Main Figs. 1–3 (SVG, PDF, 600 DPI PNG)
│   ├── main/                              # Authoritative Main Figs. 4–8 (SVG, PDF, 600 DPI PNG)
│   ├── supplementary/                     # Authoritative Supplementary Figs. S1–S18 incl. S2a/S2b (SVG, PDF, PNG)
│   ├── source_data/                       # Repo-local CSV/CSV.GZ source data (incl. restored 13-row FigS07b CSV)
│   └── scripts/                           # Self-contained relative-path main & supplementary figure generators
└── historical_audit_superseded/           # Archived pre-R156.1/R156.2 historical audit records (audit only)
```

---

## 4. Environment, Datasets & Reproduction Commands

### 4.1 Environment Setup
All formal verification and deterministic CPU reproduction runs use **Python 3.8.15** with single-threaded deterministic CPU flags (`CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`).

```bash
conda create -n eakd_rcf python=3.8.15 -y
conda activate eakd_rcf
pip install -r requirements_lock.txt
python src/cli.py check-env
```

### 4.2 Dataset Acquisition & Licensing (All 11 Benchmarks)
Third-party raw datasets are **not** bundled in this repository. Complete official URLs, versions, missing-value rules, identical-feature group statistics, and redistribution licenses are documented in [`DATA_SOURCES.md`](DATA_SOURCES.md):
- Core 9 datasets: 8 UCI benchmarks + Pima Indians Diabetes (OpenML `data_id=37`).
- External 2 datasets: `Mammography` (OpenML `data_id=310`, $n=11,183$, strictly distinct from UCI `Mammographic` $n=961$) and `Abalone19` (KEEL `cod=115`, $n=4,174$, legally reconstructed from CC BY 4.0 UCI Abalone DOI `10.24432/C55C7W` by removing 0-based rows `[716, 805, 4176]`).

```bash
python src/download_datasets.py --verify-core --data-dir ./data
python src/download_datasets.py --download-external --data-dir ./data/external
```

### 4.3 Self-Contained Verification & Figure Reproduction (Zero Raw Data Required)
```bash
# Integrity, frozen seal(), task enumeration, table/stats recomputation & prediction replay audit
python scripts/verify_public_release.py
python src/cli.py check-env
python src/cli.py enumerate-tasks
python scripts/reproduce_tables.py
python scripts/run_statistical_tests.py
python scripts/replay_predictions_audit.py

# Regenerate programmatic base Main Figs. 4-8 (writes to _repro_figures/main/ by default)
python figures/scripts/generate_main_figures.py --out-dir _repro_figures/main

# Regenerate all 19 Supplementary Figs. S1-S18 incl. Fig. S7b (writes to _repro_figures/supplementary/ by default)
python figures/scripts/generate_supp_figures.py --out-dir _repro_figures/supplementary

# Single-figure regeneration examples
python figures/scripts/plot_Fig06.py --out-dir _repro_figures/single
python figures/scripts/plot_FigS07.py --out-dir _repro_figures/single
```

### 4.4 Public Scope of Historical Checkpoints & Per-Sample Predictions
This repository publicly archives:
- **Complete fold-level results**: all **9,225** core method-fold evaluations (`results/core_9ds/folds.csv.gz`), all **1,350** external method-fold evaluations (`results/external/08_EXTERNAL_FOLD_METRICS.csv.gz`), all **300** Controlled-IR method-fold evaluations + **40** NA records (`results/r156_verified/EXP01_*`), and all **1,310** valid supplementary task summaries.
- **Public anonymized prediction/error records**: full positive-class absolute probability error records for the 8 representative methods (`figures/source_data/Fig04b_positive_abs_error_8methods_complete.csv.gz`, 65,440 records), 21-method error summaries across all **33,795** records/method (**8,180** positive + **25,615** negative), deterministic 4,000-record OOF subsample (`Fig06b_real_oof_scatter_subsample_seed2026.csv`), and all **21** autograd gradient summary groups (`EXP05_GRADIENT_COMPONENTS.csv`).
- **Not bundled in Git/Zenodo (due to archive size & binary checkpoint format)**: multi-gigabyte raw pickled model checkpoints (`*.gz` for 225 core + 50 external teacher suites and 10,575 method-folds) and full 1,385,595 core + 2,073,195 external per-sample probability dumps; all can be reproduced from official public datasets using `src/frozen_core/runner/` and `src/cli.py run-smoke`.

---

## 5. Authoritative Experimental Summary (`results/r156_verified/`)

- **Verified Formal Scale**:
  - Core 9 datasets × 25 folds × 41 unique formal configs = **9,225** core method-fold evaluations + **225** core teachers (**33,795** outer-test predictions/method = **8,180** positive + **25,615** negative).
  - Valid supplementary experiment tasks = **1,310**; Controlled-IR accounting = **60** feasible fold tasks (× 5 method branches = **300** method-fold evaluations) + **40** structurally infeasible NA fold tasks (**100** scheduled IR fold tasks total, zero NA interpolation).
  - External 2 datasets × 25 folds × 27 unique configs = **1,350** external method-fold evaluations + **50** external teachers.
- **Core 9-Dataset Macro Mean (Table 2, 20 Primary Methods)**:
  - `EAKD-RCF`: MCC = **0.612250435** (#1/20 primary; #2/41 overall; Friedman mean rank = **8.11**, $\chi^2 = 67.32, p = 2.55 \times 10^{-7}$; Holm-190 min $p_{\text{adj}} = 0.7422$, all pairs non-significant), F1 = **0.717830107**, G-Mean = **0.780869537**, AP = **0.797406**, AUC = **0.879100**, ECE = **0.079287593**, Brier = **0.103692245**, NLL ($\epsilon = 10^{-8}$) = **0.328981**, BSS = **0.480970**.
  - `Conventional KD+RCF` (matched control): MCC = **0.618654308** (+0.0064 above `EAKD-RCF`).
- **Positive-Class Probability Error — Three Distinct Verified Aggregation Definitions (`EAKD-RCF`, `n = 8,180` positive predictions)**:
  1. **Pooled across all repeated outer-test positive predictions** (`EXP04_PROBABILITY_ERROR_DISTRIBUTIONS.csv`): MAE = **0.27676989** (`0.2768`).
  2. **Dataset-level pooled macro mean** (pool within each dataset, equal weight across 9 datasets; `EXP04_BALANCED_PROBABILITY_SUMMARY.csv`): MAE = **0.36062654** (`0.3606`).
  3. **Fold-wise dataset macro mean** (per-fold MAE -> 25-fold mean -> 9-dataset mean; `EXP04_CLASS_CONDITIONAL_METRICS.csv`): MAE = **0.360086** (`0.3601`).
- **Controlled IR (Authoritative 10-Fold)**: `Sick` 100:1 `EAKD-RCF` MCC = **0.717287026** vs. `Teacher Ensemble` **0.791605279**; `Sick` 50:1 **0.7873** vs. **0.8152**; 40 infeasible NA conditions retained uninterpolated.
- **External Severe-Imbalance Evaluation (Table 5, Fig. 7)**:
  - `Mammography` (IR = 42.01): `EAKD-RCF` MCC = **0.601156257** (SD = **0.220219**), ROC-AUC = **0.955365885**, AP = **0.765674740**.
  - `Abalone19` (IR = 129.44, $n_1 = 32$): `EAKD-RCF` MCC = **0.040711483**, ROC-AUC = **0.756372054**, AP = **0.040847971**.
- **Matched Single-Threaded CPU Cost (Table 6, Fig. S6)**: Shared OOF teachers = **121.604 s**; `KD` = **6.98 ms**, **46.6 KiB**; `Conventional KD+RCF` = **91.66 ms**, **2,976.6 KiB**; `EAKD-RCF` = **101.00 ms**, **3,095.5 KiB** (`KiB = bytes / 1024`).

---

## 6. Version History, Citation & Licensing

- **Code License**: MIT License ([`LICENSE`](LICENSE)). Third-party datasets retain upstream licenses ([`DATA_SOURCES.md`](DATA_SOURCES.md)).
- **Citation**: See [`CITATION.cff`](CITATION.cff) (Jihang Li, Jue Zhang, Hanye Liu, Ping Jiang, Lele Su, Hui Zhang, 2026).
- **Archival Release Lineage (All Historical Versions Permanently Preserved)**:
  - `main` / `v1.0.0-scirep-submission`: Original submission baseline (`f74ee431` / tag `4e22e480`, untouched).
  - `revision/r156-2-final-manuscript-release` / `v1.5.6.2-revision.1`: Prior revision snapshot (`c4603e2e` / tag `a67c203e`, Zenodo Version DOI `10.5281/zenodo.25532297`, preserved untouched).
  - **`revision/r157-1-final-submission` / `v1.5.7-submission.1`** *(current release)*: Final *Scientific Reports* figure, table, source-data, and documentation synchronization release.
  - **Permanent Zenodo Concept DOI (All Versions)**: https://doi.org/10.5281/zenodo.25532296 (automatically resolves to the latest archived version).
