# EAKD-RCF — Final Publication & Reproducibility Release (R1.5.5)

**Recommended Manuscript Title**: *Entropy-driven adaptive knowledge distillation with reliable candidate fusion and selection for imbalanced binary classification*

This repository provides the frozen **Final-A (EAKD-RCF)** implementation, all 19 pre-specified main baselines, 9 attribution controls, ablation/factorial/supplement runners, external validation adapters (`Mammography_OpenML` M-A & `Abalone19_KEEL` 5×5), verified aggregate/fold-level results, all 23 publication tables (CSV/XLSX/DOCX/LaTeX), and all 20 publication figures (3 Framework Figures + 17 Experiment Figures).

## Key Verified Results (Frozen Final-A)
- **Core 9 Datasets (5×5 CV, 41 configs, 9,225 method evals + 225 teachers)**:
  - Final-A: `MCC = 0.612250`, `F1 = 0.717830`, `G-Mean = 0.780870`, `AP = 0.797406`, `AUC = 0.879100`, `ECE = 0.079288`, `Brier = 0.103692`, `NLL (eps=1e-8) = 0.328981`, `BSS = 0.480970`.
  - Ranks `#1/20` among pre-specified main methods (no Holm-adjusted pairwise significance, min `p_Holm = 0.7422` vs Stacking `0.611491`); ranks `#2/41` behind `Conventional KD + RCF` (`0.618654`).
  - 225-fold selection breakdown: `fixed` 74 (32.89%), `rcf` 35 (15.56%), direct teacher bypass 116 (51.56%: LR 39, RF 28, ensemble 27, XGB 22).
- **External Benchmarks (Strictly Separate from Core 9-DS; 1,350 evals + 50 teachers)**:
  - `Mammography_OpenML` (M-A group-isolated 5×5, 675 evals): Final-A `AUC = 0.955366` (#1/27), `AP = 0.765675` (#2/27), `Brier1 = 0.302624` (#2/27), `MCC = 0.601156` (#10/27; Teacher Ensemble #1 at `0.6323`).
  - `Abalone19_KEEL` (5×5, 675 evals): Final-A `MCC = 0.040711`, verified `AUC = 0.756372`, `AP = 0.040848`, `Brier = 0.009636` (extreme minority scarcity failure mode preserved).

## Quick-Start Reproducibility Commands
```bash
# 1. Environment, imports & frozen seal() hash verification
python src/cli.py check-env

# 2. Enumerate all formal, supplement & external tasks
python src/cli.py enumerate-tasks

# 3. Download & verify external datasets (OpenML d/310 & UCI Abalone CC BY 4.0 -> Abalone19_KEEL)
python src/download_datasets.py --download-external --data-dir ./data

# 4. Representative fold real training + test-label perturbation check (e.g., WDBC)
python src/cli.py run-smoke --dataset WDBC --data-dir ./data --methods A KD_RCF teacher_only LR --check-perturbation

# 5. Recompute authoritative metrics & verify table consistency
python src/cli.py export-and-stats
python scripts/reproduce_tables.py

# 6. Re-render all framework & experiment figures from public results
python figures/scripts/render_framework_figures.py
python figures/scripts/render_exp_figures_part1.py
python figures/scripts/render_exp_figures_part2.py

# 7. Privacy, path-leak & SHA-256 integrity audit
python scripts/verify_public_release.py
```

See [DATA_SOURCES.md](DATA_SOURCES.md), [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md), and [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) for complete documentation.
