# Supplementary Methods (English — Verified Against Frozen Source Code)

## Supplementary Methods S1. Tabular Adaptations of Knowledge Distillation Baselines

To ensure fair cross-method evaluation under the identical outer 5 x 5 repeated stratified cross-validation splits, sub-training (`D_sub`, 80%) / internal validation (`D_val`, 20%) protocol, and validation-side probability calibration and MCC-maximizing thresholding, nine knowledge-distillation (KD) baselines were implemented in `src/frozen_core/core.py` (`MethodRunner.predict_method_prepared`) and executed through `src/frozen_core/runner/baselines145.py`. Several baselines originate from multi-class visual classification or long-tailed image recognition; the implementations evaluated in this study represent task-specific tabular binary adaptations rather than exact reproductions of the original computer-vision architectures, image augmentations, or multi-stage visual training schedules.

All nine KD baselines share the identical tabular student network (`MLPStudentNet`: two hidden layers of 64 and 32 units with ReLU activation and dropout = 0.1, followed by a single binary logit output unit) trained with Adam (learning rate = 0.01, weight decay = 1e-4, batch size = 128, maximum 200 epochs, training-loss patience = 30, gradient norm clipping = 5.0), and receive strictly target-excluded out-of-fold (OOF) teacher probabilities fitted within `D_sub`. Importantly, teacher configurations differ across baselines according to their frozen implementation: `Yang-ATD` and `CalibKD` use the single Platt-calibrated OOF Random Forest (RF) teacher (`stack[:, 1]`), `UMKD-UDD` consumes the three-expert calibrated OOF teacher stack (LR, RF, XGBoost) for sample-wise entropy weighting, and the remaining six KD baselines consume the raw-Brier-weighted heterogeneous three-teacher OOF ensemble (`LR + RF + XGBoost`).

| Method | Teacher configuration | Distillation mechanism | Student architecture | Key hyperparameters |
|---|---|---|---|---|
| KD | Raw-Brier-weighted 3-teacher OOF ensemble (LR, RF, XGBoost) | Standard fixed-temperature binary KL distillation combined with unweighted BCE supervision | MLP (64–32–1, ReLU, dropout 0.1) | Fixed T = 2.0, lambda = 0.70, no class-balanced weighting, no Brier term |
| BKD | Raw-Brier-weighted 3-teacher OOF ensemble (LR, RF, XGBoost) | Instance-balanced (unweighted) BCE supervision paired with effective-number class-balanced KL distillation weights | MLP (64–32–1, ReLU, dropout 0.1) | Fixed T = 2.0, lambda = 0.70, effective-number beta = 0.999 on KD term only |
| CBD | Raw-Brier-weighted 3-teacher OOF ensemble (LR, RF, XGBoost) | Class-balanced bootstrap resampling of `(X_sub, y_sub, p^T)` prior to fixed-temperature KD training | MLP (64–32–1, ReLU, dropout 0.1) | Fixed T = 2.0, lambda = 0.70, resample ratio = 1.0 (equalized class counts) |
| CalibKD | Single Platt-calibrated OOF RF teacher | Fixed-temperature KL distillation augmented with an unweighted Brier probability regularizer | MLP (64–32–1, ReLU, dropout 0.1) | Fixed T = 2.0, lambda = 0.70, mu_B = 0.05 (Brier regularizer) |
| CCKD | Raw-Brier-weighted 3-teacher OOF ensemble (LR, RF, XGBoost) | Training-fold class-prior rectification of teacher probabilities (`p / pi_c^power` normalized) paired with class-balanced KD weights | MLP (64–32–1, ReLU, dropout 0.1) | Fixed T = 2.0, lambda = 0.70, prior power = 1.0, effective-number beta = 0.999 on KD term |
| SRW-KD | Raw-Brier-weighted 3-teacher OOF ensemble (LR, RF, XGBoost) | Sample-wise reweighting using within-class k-nearest-neighbor cosine similarity in preprocessed feature space combined with sqrt class-balanced weight | MLP (64–32–1, ReLU, dropout 0.1) | Fixed T = 2.0, lambda = 0.70, k_neighbors = 10, weight strength = 1.0 |
| Yang-ATD | Single Platt-calibrated OOF RF teacher | Inverse entropy-based sample temperature (lower temperature for high-entropy hard samples, higher temperature for low-entropy easy samples); image logit-mixup omitted | MLP (64–32–1, ReLU, dropout 0.1) | T_min = 1.0, T_max = 2.0, gamma = 2.0, lambda = 0.70 |
| UMKD-UDD | 3-expert calibrated OOF teacher stack (LR, RF, XGBoost) | Per-sample expert softmax weighting by negative entropy (`softmax(-power * H_m)`) plus sample-wise certainty and disagreement gating on lambda_i and class-balanced KD weight | MLP (64–32–1, ReLU, dropout 0.1) | Fixed T = 2.0, uncertainty power = 3.0, lambda_i in [0, 0.95] scaled from 0.70, beta = 0.999 on KD term |
| CB-DistillGrad | Raw-Brier-weighted 3-teacher OOF ensemble (LR, RF, XGBoost) | Conflict-aware sample-wise lambda_i downweighting teacher-label disagreements, paired with class-balanced BCE, conflict-reweighted KD, and unweighted Brier regularizer | MLP (64–32–1, ReLU, dropout 0.1) | Fixed T = 2.0, tau = 0.50, conflict floor = 0.25, lambda_i clipped to [0, 0.45], beta = 0.999, mu_B = 0.05 |

---

## Supplementary Methods S2. Complete Deterministic Candidate Selection Rules in RCF

All candidate construction, probability calibration, thresholding, and selection operations are executed strictly on the internal validation partition `D_val` in `src/frozen_core/selection.py` (`CandidateSelector`, `raw`, `fithead`, `grid`, `score`, `post`) and `src/frozen_core/core.py` (`_rcf_features`, `_fit_rcf_head`, `_predict_rcf_blend`, `MetricUtils.composite_score`).

### 1. Support-Gated Candidate Pool Construction
Given student probabilities `p^S`, unified teacher probabilities `p^T`, and individual teacher outputs `p^(LR), p^(RF), p^(XGB)` produced by frozen models fitted on `D_sub`, the candidate dictionary `C` is constructed in deterministic insertion order:
1. **Fixed fusion anchor (`fixed`, always included)**: `C^F = 0.75 * p^S + 0.25 * p^T` (`blend_teacher_weight = 0.25`).
2. **Teacher candidates (admitted iff `min(n_0(D_sub), n_1(D_sub)) > 40`, i.e., `rcf_teacher_guard_min_class = 40`)**:
   - Unified Teacher Ensemble: raw-Brier-weighted teacher ensemble probability `p^T`;
   - Individual base teachers: LR teacher, RF teacher, and XGBoost teacher (evaluated in deterministic order LR, RF, XGBoost).
   If either class in `D_sub` has at most 40 samples, all four teacher candidates are excluded from `C`.
3. **Adaptive fusion candidate (`rcf`, admitted iff `|D_val| >= 60` and both classes are present in `D_val`)**:
   - A 10-dimensional prediction-state vector `[p^S, p^T, z_tilde^S, z_tilde^T, 1 - u^S, 1 - u^T, |p^S - 0.5|, |p^T - 0.5|, |p^T - p^S|, Var_m(p^(m))]` (logits clipped to `[-10, 10]`) is standardized on `D_val` and passed to a class-balanced L2-regularized logistic regression head (`C = 0.25`, `lbfgs`, `max_iter = 1000`).
   - From head probability `h_i`, the bounded adaptive teacher mixing weight is computed as `alpha_i = clip((h_i - p_i^S) / (p_i^T - p_i^S), 0.50, 0.95)` whenever `|p_i^T - p_i^S| > 1e-6`, and `clip(0.25, 0.50, 0.95) = 0.50` otherwise, yielding `C^A = (1 - alpha_i) * p_i^S + alpha_i * p_i^T`.
   - In the `w/o Candidate-pool Selection` ablation (`C: Off`), multi-candidate selection is disabled: if the adaptive fusion head is eligible (`|D_val| >= 60` and both classes present), `rcf` is used directly; otherwise, it falls back to `fixed`.

### 2. Per-Candidate Calibration, Threshold Search, and Composite Utility
For each eligible candidate `c in C`:
- **Platt calibration eligibility**: A 1D logistic calibrator (`ProbabilityCalibrator`, L-BFGS on clipped log-odds `logit(clip(p, 1e-6, 1 - 1e-6))`, `max_iter = 1000`) is fitted on `D_val`. If fitting succeeds with finite slope and intercept, both `[Raw, Platt]` are evaluated; otherwise only `[Raw]` is evaluated.
- **Decision threshold search**: For each probability variant `q`, MCC is evaluated across a fixed 199-point grid `t in linspace(0.01, 0.99, 199)` (step `0.005`) using `y_hat = (q >= t)`. The threshold maximizing MCC is selected via `np.argmax` (ties are broken deterministically in favor of the **smallest threshold**; if `D_val` contains only one class, `t = 0.5`).
- **Composite utility `J(c)`**:
  `J(c) = MCC(c) + 0.25 * F1(c) + 0.25 * G-Mean(c) - 0.20 * ECE(c) - 0.20 * Brier(c)`,
  where ECE uses 10 equal-width bins over `[0, 1]` omitting empty bins.
- **Intra-candidate Raw vs. Platt selection rule (tolerance `0.002`)**: Starting from `Raw`, `Platt` replaces `Raw` for candidate `c` if and only if:
  `J(Platt) > J(Raw) + 1e-12`, **OR** (`J(Platt) >= J(Raw) - 0.002` AND `ECE(Platt) <= ECE(Raw)` AND `Brier(Platt) <= Brier(Raw)`).
  Note that `0.002` applies exclusively to this intra-candidate calibration check, not to inter-candidate replacement.

### 3. Deterministic Sequential Candidate Selection & Fallback
With frozen defaults (`rcf_candidate_min_gain = 0.0`, `rcf_teacher_min_gain = 0.0`, `rcf_pareto_guard = False`, `rcf_dual_pareto_guard = False`), `CandidateSelector.select()` initializes `best` to Fixed fusion and iterates over the remaining eligible candidates in deterministic order (Teacher Ensemble, LR teacher, RF teacher, XGBoost teacher, Adaptive fusion). For each candidate `c`, two boolean gates are evaluated—an anchor eligibility gate `allowed(c, fixed)` and an incumbent replacement gate `replace_best(c, best)`—and `best` is updated to `c` iff `allowed AND replace_best`:

| Candidate family | Anchor eligibility `allowed(c, fixed)` | Incumbent replacement `replace_best(c, best)` |
|---|---|---|
| Unified Teacher Ensemble | `J(c) >= J(fixed)` **OR** (`J(c) >= J(fixed) - 0.005` AND `ECE(c) <= ECE(fixed)` AND `Brier(c) <= Brier(fixed) + 0.015`) | `J(c) > J(best)` **OR** (`J(c) >= J(best) - 0.005` AND `ECE(c) <= ECE(best)` AND `Brier(c) <= Brier(best) + 0.015`) |
| Individual Base Teacher (LR / RF / XGBoost) | `J(c) >= J(fixed)` AND `ECE(c) <= ECE(fixed) + 0.04` AND `Brier(c) <= Brier(fixed) + 0.020` (no near-tie rescue) | `J(c) > J(best)` AND `ECE(c) <= ECE(best) + 0.04` AND `Brier(c) <= Brier(best) + 0.020` |
| Adaptive Fusion | `J(c) >= J(fixed)` AND `ECE(c) <= ECE(fixed) + 0.03` AND `Brier(c) <= Brier(fixed) + 0.015` | If `best` is a teacher family: `J(c) > J(best)` **OR** (`J(c) >= J(best) - 0.005` AND `ECE(c) <= ECE(best)` AND `Brier(c) <= Brier(best) + 0.015`); otherwise `J(c) > J(best)` |

If no alternative satisfies both gates, the fixed fusion anchor `fixed` is retained as the deterministic fallback. Once `c*` is selected, the corresponding fitted base models (from `D_sub`), fusion head (if `c* = rcf`), selected calibrator (if Platt was retained), and threshold `t*` are frozen and applied directly to the held-out outer test fold without retraining on `D_sub union D_val`.

---

## Supplementary Methods S3. Software Environment and Reproducibility

- **Public Code Repository**: https://github.com/lijihang666/EAKD-RCF
- **Current Submission-Aligned Release Tag**: `v1.5.7-submission.1` (synchronizes final *Scientific Reports* main figures, all 19 supplementary figures including restored 13-group `Fig. S7b`, all 37 cleaned supplementary tables, and documentation while leaving the frozen algorithm, configurations, and formal experimental results 100% unchanged).
- **Prior Verified Archive Snapshot (Preserved Untouched)**:
  - Original submission baseline: `main` / tag `v1.0.0-scirep-submission` (`4e22e480cab3db8c80fe5db358139acc7bcd89fb`).
  - Prior revision release: `v1.5.6.2-revision.1` (annotated tag `a67c203e58f6a29273108a6fb08f0267ddcc0bd8`, commit `c4603e2e6927cdd7771b8ffd3dd71888d8f81f48`, Zenodo Version DOI https://doi.org/10.5281/zenodo.25532297).
- **Permanent Zenodo Concept DOI (Resolves to Latest Version)**: https://doi.org/10.5281/zenodo.25532296 (the version-specific Zenodo DOI for `v1.5.7-submission.1` is minted automatically by Zenodo upon release publication under this Concept DOI).
- **Frozen Configuration Integrity Hashes (Distinct Objects)**:
  - Logical configuration `seal()` SHA-256 (`FINAL_REVISED_CONFIG.json` canonical payload): `6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a`.
  - File-byte SHA-256 (`configs/formal_main_experiment.json`): `22f25ed7309472f4ee6fef3913a0047f729a25a17a9fb048afa30dde5d934495`.
- **Locked Software Environment (`requirements_lock.txt`)**: Python 3.8.15 (single-threaded CPU deterministic execution via `torch.set_num_threads(1)`), `numpy`, `scipy`, `pandas`, `scikit-learn`, `imbalanced-learn`, `xgboost==2.1.4`, `torch`, `matplotlib`, `openpyxl`.
- **Integrity & Release Verification Command**: `python scripts/verify_public_release.py` (0 privacy/path leaks, 0 active numerical/figure conflicts, 100% non-self-referential `SHA256SUMS.txt` match).
- **Dataset Access & Provenance**: All 11 datasets are public benchmarks: eight primary datasets from the UCI Machine Learning Repository, Pima Indians Diabetes from OpenML (`data_id=37`, historical UCI distribution), Mammography from OpenML (`data_id=310`, distinct from UCI Mammographic Mass), and Abalone19 from KEEL (`cod=115`, derived from UCI Abalone DOI `10.24432/C55C7W` by removing three duplicate records and encoding class 19 as positive). Raw third-party datasets are not redistributed; download instructions, preprocessing rules, and checksums are provided in `DATA_SOURCES.md`.
