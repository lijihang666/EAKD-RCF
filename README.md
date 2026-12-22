# EAKD-RCF: Entropy-Driven Adaptive Knowledge Distillation with Reliable Candidate Fusion and Selection

Official reproducible codebase, verified experimental results, statistical analysis scripts, and publication-grade figures & tables for:

> **Entropy-driven adaptive knowledge distillation with reliable candidate fusion and selection for imbalanced binary classification** (*Scientific Reports* revision release **`v1.5.6.2-revision`**).

---

## 1. Frozen Algorithm & Research Framework

- **Frozen Algorithm**: `Final-A` (`EAKD-RCF`), invariant configuration hash:
  `6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a`
- **Leakage-Free Data Isolation (`M12-S` & `M13`)**:
  1. Outer 5-repeat × 5-fold stratified CV (seeds 42–46; external `Mammography_OpenML` uses pre-locked grouped `M-A` `balanced_group_kfold` keeping identical-feature groups 100% intact).
  2. Inside each outer training fold $D_{\text{train}}$, an 80/20 split separates $D_{\text{sub}}$ (imputation, one-hot encoding, `StandardScaler`, M13 target-excluded 5-fold inner OOF teachers, and student MLP training) from $D_{\text{val}}$ (candidate calibration, 199-point MCC threshold search, and guarded RCF selection). Under `M12-S`, identical $D_{\text{sub}}$-trained models predict on both $D_{\text{val}}$ and $D_{\text{test}}$; outer test labels $y_{\text{test}}$ remain strictly isolated (`0.00e+00` perturbation diff).
  3. **EAKD**: Heterogeneous teachers (`LR` & `RF` with 3-fold Platt calibration; `XGBoost` kept `RAW_BY_DESIGN`) weighted by inverse raw Brier score produce soft targets $p_i^T$. Sample-specific temperature follows frozen $T_i = 1 + H_i^2 \in [1, 2]$ ($\gamma = 2.0$), and fold-level global reliability $\bar{\lambda} = \mathrm{mean}(\ell_i) \in [0.05, 0.50]$ is broadcast across $D_{\text{sub}}$. Student MLP (`64 -> 32 -> 1`, Dropout 0.1) optimizes Effective-Number weighted ($\beta = 0.999$) BCE + $T_i^2 D_{\text{KL}}$ plus auxiliary Brier penalty ($\mu_B = 0.05$).
  4. **RCF**: Evaluates always-available fixed fusion (`0.75 p^S + 0.25 p^T`), support-gated dynamic 10-feature fusion (`|D_val| >= 60` & both classes), and support-gated direct teacher candidates (`min(bincount(y_sub)) > 40`) under ECE/Brier calibration guards. See `EXPERIMENT_PROTOCOL.md` for complete equations and frozen ablation bit definitions (`011`: `T_FIXED=2.0`, `101`: `REL_FIXED=0.275`, `110`: `C0=head_else_fixed`).

<p align="center">
  <img src="figures/main/Fig04_performance_and_error_distributions.png" width="92%" alt="Fig. 4: Main performance and minority-class probability error distributions"/>
</p>

---

## 2. Repository Directory Structure

```text
EAKD-RCF/
├── README.md                              # Project documentation (this file)
├── LICENSE                                # MIT code license
├── CITATION.cff                           # Machine-readable citation metadata
├── DATA_SOURCES.md                        # Provenance, conversion & licensing for all 11 datasets
├── EXPERIMENT_PROTOCOL.md                 # Frozen Final-A mathematical & protocol specification
├── requirements_lock.txt                  # Exact frozen Python 3.8.15 dependency versions
├── SHA256SUMS.txt                         # Non-self-referential SHA-256 checksum manifest
├── configs/                               # Frozen config, approvals, input SHA256s & locked splits
├── docs/KNOWN_LIMITATIONS.md              # Explicit scientific & engineering boundaries
├── src/
│   ├── cli.py                             # Unified portable CLI (check-env, enumerate, smoke, stats)
│   ├── download_datasets.py               # Official external downloader & core SHA-256 verifier
│   ├── external/                          # UCI->KEEL converter & Mammography M-A grouped splitter
│   └── frozen_core/                       # Complete frozen Final-A, 19 baselines, ablations & runners
├── scripts/
│   ├── verify_public_release.py           # Leak, path, numerical conflict & SHA-256 integrity audit
│   ├── reproduce_tables.py                # Recomputes core, external & controlled-IR tables (<1e-9)
│   ├── run_statistical_tests.py           # Recomputes 9-metric Friedman + 1,710 Wilcoxon-Holm pairs
│   ├── replay_predictions_audit.py        # Fold-level & per-sample replay verification + coverage
│   └── benchmark_cpu_cost.py              # Matched single-threaded CPU component-level benchmark
├── results/
│   ├── core_9ds/                          # 9,225 core method-folds (41 configs), dataset/macro CSVs
│   ├── external/                          # 1,350 external method-folds (27 configs x 2 datasets)
│   ├── r156_verified/                     # Single authoritative EXP01–EXP11 & R156.1 audit CSVs
│   └── historical_dev/                    # Separated historical R146–R151 dev probes (non-formal)
├── tables/
│   ├── main/                              # Main Tables 1–6 (CSV, XLSX, DOCX, LaTeX)
│   └── supplementary/                     # Supplementary Tables S1a–S19 (CSV, XLSX, DOCX, LaTeX)
├── figures/
│   ├── framework/                         # Fig. 1–3 framework diagrams (SVG, PDF, 600 DPI PNG, PPTX)
│   ├── main/                              # Final Nature-style Fig. 4–8 (SVG, PDF, 600 DPI PNG)
│   ├── supplementary/                     # Final verified Fig. S1–S18 incl. S2a/S2b (SVG, PDF, PNG)
│   ├── source_data/                       # Repo-local CSV/CSV.GZ source data for all 24 exp figures
│   └── scripts/                           # Self-contained relative-path main & supp figure scripts
└── historical_audit_superseded/           # Archived superseded pre-R156.1/R156.2 files (audit only)
```

---

## 3. Environment & Installation

All formal verification and deterministic CPU reproduction runs use **Python 3.8.15** with single-threaded deterministic CPU flags (`CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`).

```bash
conda create -n eakd_rcf python=3.8.15 -y
conda activate eakd_rcf
pip install -r requirements_lock.txt
python src/cli.py check-env
```

---

## 4. Datasets Acquisition & Verification (All 11 Benchmarks)

Third-party raw datasets are **not** bundled in this repository. Complete official URLs, versions, missing-value rules, identical-feature group statistics, and license boundaries are documented in [`DATA_SOURCES.md`](DATA_SOURCES.md).

```bash
# 1. Verify locally obtained 9 core datasets against frozen SHA-256 hashes (configs/input_hashes.csv)
python src/download_datasets.py --verify-core --data-dir ./data

# 2. Download Mammography_OpenML (OpenML ID 310) & legally reconstruct Abalone19_KEEL
#    from CC BY 4.0 UCI Abalone (DOI: 10.24432/C55C7W, dropping 0-based indices [716, 805, 4176])
python src/download_datasets.py --download-external --data-dir ./data
```

- **Important**: Core `Mammographic` (UCI Mammographic Mass, $n = 961$) is strictly distinct from external `Mammography_OpenML` (OpenML ID 310, $n = 11,183$). Neither external dataset contains verified patient IDs; they evaluate tabular generalization under severe imbalance rather than patient-level clinical validation.

---

## 5. Running Experiments & Verification

### 5.1 Self-Contained Verification (Zero Raw Data Required)
```bash
python scripts/verify_public_release.py
python scripts/reproduce_tables.py
python scripts/run_statistical_tests.py
python scripts/replay_predictions_audit.py
python src/cli.py check-env
python src/cli.py enumerate-tasks
python src/cli.py export-and-stats
```

### 5.2 Reproducing Publication Figures (Zero Raw Data Required)
```bash
# Regenerate all 5 Main Experimental Figures (Fig. 4–8, Nature / Scientific Reports style)
python figures/scripts/generate_main_figures.py --out-dir _repro_figures

# Regenerate all 19 Supplementary Figures (Fig. S1–S18 incl. S2a & S2b)
python figures/scripts/generate_supp_figures.py --out-dir _repro_supp

# Single-figure regeneration examples
python figures/scripts/plot_Fig06.py --out-dir _repro_single
python figures/scripts/plot_FigS07.py --out-dir _repro_single
```

### 5.3 Representative-Fold Retraining, Test-Label Perturbation & Cost Benchmark (Requires Verified Local Data)
```bash
# Deterministic representative-fold end-to-end training + 0.00e+00 test-label leak check
python src/cli.py run-smoke --dataset WDBC --data-dir ./data --methods A KD_RCF teacher_only LR --check-perturbation
python src/cli.py run-smoke --dataset Hepatitis --data-dir ./data --methods A KD_RCF teacher_only LR --check-perturbation
python src/cli.py run-smoke --dataset Mammography_OpenML --data-dir ./data/external --methods A KD_RCF teacher_only LR --check-perturbation
python src/cli.py run-smoke --dataset Abalone19_KEEL --data-dir ./data/external --methods A KD_RCF teacher_only LR --check-perturbation

# Single-threaded CPU component-level cost benchmark
python scripts/benchmark_cpu_cost.py --data-dir ./data --datasets WDBC Hepatitis --methods LR XGBoost KD KD_RCF A

# Full formal/supplement/external runners (inside src/frozen_core/runner/)
python src/frozen_core/runner/run_final_all.py --data ./data --approval src/frozen_core/runner/FORMAL_RUN_APPROVAL.json
```

---

## 6. Authoritative Experimental Summary (`results/r156_verified/`)

- **Verified Scale**:
  - Core 9 datasets × 5×5 folds × 41 unique formal configs = **9,225** core method-fold evaluations + **225** core teacher suites (**1,385,595** total outer-test predictions; **33,795**/method = **8,180** positive + **25,615** negative).
  - Valid supplementary tasks = **1,310** (+ **40** structurally infeasible Controlled-IR NA tasks retained uninterpolated).
  - External 2 datasets × 5×5 folds × 27 unique configs = **1,350** external method-fold evaluations + **50** teachers (**2,073,195** outer-test predictions).
- **Core 9-Dataset Macro Mean (20 Main Methods, Table 2)**:
  - `EAKD-RCF`: MCC = **0.6123** (`0.612250435`, #1/20 macro; #2/41 overall; Friedman mean rank = **8.11** [#6/20]; $\chi^2 = 67.32, \text{df} = 19, p = 2.55 \times 10^{-7}$; zero Holm-190 pairwise significance, min $p_{\text{adj}} = 0.7422$), F1 = **0.7178**, G-Mean = **0.7809**, AP = **0.7974**, AUC = **0.8791**, ECE = **0.0793**, Brier = **0.1037**, NLL ($\epsilon = 10^{-8}$) = **0.3290**, BSS = **0.4810**.
- **Transparent Attribution & Ablations (Table 3)**:
  - `Conventional KD + RCF` attains macro MCC = **0.6187** (`0.618654308`, +0.0064 above `EAKD-RCF`).
  - Core 225-fold RCF selections: Fixed fusion **74** (32.89%), Adaptive fusion **35** (15.56%), Direct teacher candidates **116** (51.56%: LR 39, RF 28, Ensemble 27, XGB 22).
  - Single-factor ablations: `011` (`T_FIXED=2.0`) = **0.6034**, `101` (`REL_FIXED=0.275`) = **0.6045**, `110` (`C0=head_else_fixed`) = **0.6020**, `noBrier` = **0.6095** ($A - \text{noBrier} = +0.0028$ MCC, $+0.000013$ Brier).
- **Entropy, Reliability & Autograd Gradients (Fig. 6, Fig. S7)**:
  - Across **108,130** OOF records, teacher error increases monotonically from **0.26%** (`[0, 0.2)`, 139 errors) to **37.99%** (`[0.8, 1.0]`). Fig. 6b plots a real 4,000-record subsample (**3,637** correct, **363** incorrect). Across **134,369** autograd batch records, BCE accounts for 53.95%–62.39%, KL 35.79%–45.41%, and Brier only 0.36%–2.42%.
- **Controlled IR & Robustness (Tables S6–S8, Figs. S4 & S11)**:
  - Authoritative 10-fold Controlled IR: `Sick` 100:1 `EAKD-RCF` = **0.7173** vs. `Teacher Ensemble` **0.7916**; `Sick` 50:1 **0.7873** vs. **0.8152**; 40 NA conditions retained uninterpolated.
  - Teacher degradation (60 QA-verified tasks, 119 label flips): `EAKD-RCF` 5%/10%/20% = **0.8944 / 0.8930 / 0.8915** vs. `KD + RCF` **0.9016 / 0.9014 / 0.8931**.
- **External Severe-Imbalance Evaluation (Table 5, Fig. 7)**:
  - `Mammography_OpenML` (M-A, IR = 42.01): `EAKD-RCF` ROC-AUC = **0.9554** (#1/27), AP = **0.7657** (#2/27), Brier1 = **0.3026** (#2/27), MCC = **0.6012 ± 0.2202** (#10/27).
  - `Abalone19_KEEL` (Original 5×5, IR = 129.44, $n_1 = 32$): `EAKD-RCF` MCC = **0.0407 ± 0.0470** (#24/27), AP = **0.0408**, ROC-AUC = **0.7564** (#15/27), Brier1 = **0.9124**.
- **Matched Single-Threaded CPU Cost (Table 6, Fig. S6)**:
  - Shared M13 teachers = **121.604 s**; post-processing separates `Conventional KD` (**0.0226 s**, **6.98 ms** single-sample inference, **46.6 KB**) from `Conventional KD + RCF` (**0.0840 s**, **91.66 ms**, **2,976.6 KB**) and `EAKD-RCF` (**0.0812 s**, **101.00 ms**, **3,095.5 KB**).

---

## 7. Known Limitations

See [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) for the complete calibrated disclosure covering non-significant Holm-190 comparisons, `Conventional KD + RCF` exceeding `Final-A` on core MCC, 51.56% direct teacher selection and multi-model deployment latency, minor Brier regularization impact, extreme minority scarcity failure (`Abalone19_KEEL`, `Sick 100:1`), non-patient-level low-dimensional external benchmarks, and historical checkpoint RNG non-serialization.

---

## 8. Citation, Licensing & Archival Versions

- **Citation**: Please cite using [`CITATION.cff`](CITATION.cff) (Jihang Li, Jue Zhang, Hanye Liu, Ping Jiang, Lele Su, Hui Zhang, 2026). Formal journal DOI and Zenodo archival DOI will be added upon author minting and publication.
- **Code License**: MIT License ([`LICENSE`](LICENSE)).
- **Third-Party Data License**: Third-party datasets retain their respective upstream licenses and redistribution restrictions ([`DATA_SOURCES.md`](DATA_SOURCES.md)).
- **Versioned Branches & Tags**:
  - Original submission baseline (untouched): `main` / tag `v1.0.0-scirep-submission`
  - Final manuscript revision release: branch `revision/r156-2-final-manuscript-release` / tag `v1.5.6.2-revision`
  - Zenodo Permanent Archive: `PENDING_AUTHOR_ZENODO` (author release package prepared for minting from `v1.5.6.2-revision`).
