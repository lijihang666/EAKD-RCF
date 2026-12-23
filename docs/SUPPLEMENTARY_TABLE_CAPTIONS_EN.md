# Supplementary Table Titles and Notes (English — Final Cleaned Version)

## Supplementary Table S1a (`Table_S1a_MCC_by_dataset`)
**Supplementary Table S1a. Dataset-wise MCC across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking.
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control, excluded from 20-method primary ranking); 9 core datasets; 25 outer folds/dataset. | *Rows × Cols*: 21 × 11

## Supplementary Table S1b (`Table_S1b_F1_by_dataset`)
**Supplementary Table S1b. Dataset-wise F1-score across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking.
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control); 9 core datasets. | *Rows × Cols*: 21 × 11

## Supplementary Table S1c (`Table_S1c_GMean_by_dataset`)
**Supplementary Table S1c. Dataset-wise G-Mean across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking.
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control); 9 core datasets. | *Rows × Cols*: 21 × 11

## Supplementary Table S1d (`Table_S1d_ECE_by_dataset`)
**Supplementary Table S1d. Dataset-wise ECE across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking.
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control); 9 core datasets; 10 equal-width bins. | *Rows × Cols*: 21 × 11

## Supplementary Table S1e (`Table_S1e_Brier_by_dataset`)
**Supplementary Table S1e. Dataset-wise Brier score across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking.
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control); 9 core datasets. | *Rows × Cols*: 21 × 11

## Supplementary Table S1f (`Table_S1f_AP_by_dataset`)
**Supplementary Table S1f. Dataset-wise AP across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking.
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control); 9 core datasets. | *Rows × Cols*: 21 × 11

## Supplementary Table S1g (`Table_S1g_AUC_by_dataset`)
**Supplementary Table S1g. Dataset-wise AUC across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking.
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control); 9 core datasets. | *Rows × Cols*: 21 × 11

## Supplementary Table S1h (`Table_S1h_NLL_by_dataset`)
**Supplementary Table S1h. Dataset-wise negative log-likelihood (NLL) across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking. NLL is reported in nats with probabilities clipped to [1e-8, 1-1e-8].
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control); probabilities clipped to [1e-8, 1-1e-8]. | *Rows × Cols*: 21 × 11

## Supplementary Table S1i (`Table_S1i_BSS_by_dataset`)
**Supplementary Table S1i. Dataset-wise Brier skill score (BSS) across the nine primary benchmark datasets (20 primary methods plus Conventional KD+RCF matched control).**
- *Note*: Dataset-wise 25-fold outer-test means and equal-weight macro-average across the nine primary benchmarks. Conventional KD+RCF is an attribution control excluded from the 20-method primary ranking.
- *Scope*: 21 rows (20 primary + Conventional KD+RCF matched control); reference prevalence from D_sub. | *Rows × Cols*: 21 × 11

## Supplementary Table S2a (`Table_S2a_factorial_8cells`)
**Supplementary Table S2a. Complete 2³ factorial ablation results across the nine primary benchmark datasets.**
- *Note*: T = Dynamic Temperature (On: T(H)=1+H^2; Off: fixed T=2.0); R = Global Reliability (On: adaptive lambda_bar; Off: fixed lambda=0.275); C = Candidate-pool Selection (On: full support-gated pool; Off: adaptive fusion head when |D_val|>=60 with both classes, else fixed fallback).
- *Scope*: 8 factorial configurations (T: Dynamic Temperature, R: Global Reliability, C: Candidate-pool Selection; C: Off retains adaptive fusion head when eligible, else fixed fallback). | *Rows × Cols*: 8 × 10

## Supplementary Table S2b (`Table_S2b_factorial_effects_95ci`)
**Supplementary Table S2b. Estimated factorial main and interaction contrasts with nominal 95% confidence intervals across N = 9 primary benchmarks.**
- *Note*: Standard full factorial contrasts (= 2 × effect-coded regression slope) with nominal Student-t 95% confidence intervals across N = 9 primary benchmarks (df = 8). Tiny non-zero contrasts (< 0.00005) are retained to 6 decimal places to avoid misleading rounding to zero.
- *Scope*: 42 rows (6 metrics × 7 factorial effects); standard full factorial contrasts (= 2 × effect-coded slope) with nominal Student-t 95% CI (df = 8). | *Rows × Cols*: 42 × 14

## Supplementary Table S3 (`Table_S3_temperature_6configs`)
**Supplementary Table S3. Comparison of six formal temperature-scaling schedules across the nine primary benchmark datasets.**
- *Note*: Values are decimal scores unless labeled otherwise (multiply by 100 for percentages); NLL is in nats; BS0 and BS1 denote negative- and positive-class conditional Brier scores.
- *Scope*: 6 formal temperature configurations (Increasing T(H) = 1+H² with γ=2; Fixed T = 2.0). | *Rows × Cols*: 6 × 10

## Supplementary Table S4 (`Table_S4_reliability_4configs`)
**Supplementary Table S4. Comparison of four formal teacher reliability-control mechanisms across the nine primary benchmark datasets.**
- *Note*: Values are decimal scores unless labeled otherwise (multiply by 100 for percentages); NLL is in nats; BS0 and BS1 denote negative- and positive-class conditional Brier scores.
- *Scope*: 4 formal reliability configurations (Global, Class-balanced, Fixed lambda=0.275, Class-conditional). | *Rows × Cols*: 4 × 10

## Supplementary Table S5a (`Table_S5a_core20_all_metrics`)
**Supplementary Table S5a. Complete multi-metric summary of the 20 primary methods across the nine primary benchmark datasets.**
- *Note*: Equal-weight macro-average across the 9 primary benchmark datasets (20 primary comparison methods). Rankings reflect descriptive averages rather than Holm-significant pairwise superiority.
- *Scope*: 20 primary methods (equal-weight macro-average over 9 primary benchmarks; BS0/BS1/Balanced Brier/NLL/BSS included). | *Rows × Cols*: 20 × 17

## Supplementary Table S5b (`Table_S5b_between_dataset_sd`)
**Supplementary Table S5b. Between-dataset standard deviations of the 20 primary methods across the nine primary benchmark datasets.**
- *Note*: Values are decimal scores unless labeled otherwise (multiply by 100 for percentages); NLL is in nats; BS0 and BS1 denote negative- and positive-class conditional Brier scores.
- *Scope*: 20 primary methods; sample SD across the 9 dataset means. | *Rows × Cols*: 20 × 10

## Supplementary Table S6 (`Table_S6_controlled_ir_resolved`)
**Supplementary Table S6. Controlled severe-imbalance experiment results on WDBC and Sick (authoritative 10-fold averages; 40 infeasible cells retained as NA).**
- *Note*: Authoritative 10-fold averages across feasible controlled sub-training imbalance settings (outer test prevalence unchanged). 40 method-fold runs across four unsupported conditions (WDBC 50:1, WDBC 100:1, Sick 5:1, and Sick 10:1) are retained as infeasible NA and never interpolated. At Sick 100:1, EAKD-RCF MCC is 0.7173 versus Teacher Ensemble 0.7916.
- *Scope*: 30 feasible method × IR rows (60 method-fold runs across WDBC 5/10/20 and Sick 20/50/100; WDBC 50/100 and Sick 5/10 infeasible NA documented in note). | *Rows × Cols*: 30 × 16

## Supplementary Table S7 (`Table_S7_teacher_degradation_corrected`)
**Supplementary Table S7. Robustness under synthetic teacher-quality degradation (5%, 10%, and 20%; verified 119 label flips).**
- *Note*: Evaluated across 20 matched folds on WDBC and Sick using the corrected teacher-degradation tasks (119 verified label flips total).
- *Scope*: 9 rows (3 rates × 3 methods) across 20 matched outer folds on WDBC and Sick. | *Rows × Cols*: 9 × 12

## Supplementary Table S8 (`Table_S8_label_noise`)
**Supplementary Table S8. Robustness under training-label noise (5%, 10%, and 20%; outer test labels uncorrupted).**
- *Note*: Evaluated across 20 matched folds on WDBC and Sick with training-label noise applied strictly to training partitions (outer test labels uncorrupted).
- *Scope*: 9 rows (3 rates × 3 methods) across 20 matched outer folds on WDBC and Sick. | *Rows × Cols*: 9 × 12

## Supplementary Table S9 (`Table_S9_proper_scores_41configs`)
**Supplementary Table S9. Proper scoring rules, class-conditional Brier scores, and diagnostic calibration slopes/intercepts across all 41 formal configurations.**
- *Note*: Complete proper scoring and class-conditional calibration summary across all 41 formal configurations (9 primary benchmarks). Calibration slope and intercept are diagnostic regressions and do not alter predicted probabilities.
- *Scope*: 41 unique formal configurations across 9 primary benchmarks; slope/intercept are diagnostic only. | *Rows × Cols*: 41 × 12

## Supplementary Table S9b (`Table_S9b_probability_error_27methods`)
**Supplementary Table S9b. Class-conditional scoring metrics and dataset-equal-weighted absolute probability errors across 27 evaluated configurations.**
- *Note*: All 27 evaluated configurations (20 primary methods plus 7 attribution controls). Proper scores and mean |p−y| columns are equal-weight macro-averages across the nine primary benchmark datasets (for EAKD-RCF: macro mean |p−y| = 0.2047 all, 0.3601 positive, 0.1533 negative). By contrast, Supplementary Figs. S15–S17 display pooled per-record distributions across all 225 outer folds (33,795 all, 8,180 positive, and 25,615 negative prediction records per method; EAKD-RCF pooled means: 0.1335, 0.2768, and 0.0877) for the 21 methods (20 primary plus Conventional KD+RCF).
- *Scope*: 27 configurations (20 primary + 7 attribution controls); 9-dataset macro means (Figs. S15–S17 plot pooled distributions over 33,795 all / 8,180 positive / 25,615 negative records/method for 21 methods). | *Rows × Cols*: 27 × 12

## Supplementary Table S10 (`Table_S10_parameter_sensitivity`)
**Supplementary Table S10. Hyperparameter and student-architecture sensitivity across 40 matched outer folds (Hepatitis, Sick, WDBC, WPBC).**
- *Note*: Evaluated over 40 matched outer folds (Hepatitis, Sick, WDBC, WPBC). Default EAKD-RCF achieves MCC = 0.6562; reduced-capacity MLP-32 achieves 0.6583 (retained as sensitivity evidence, not substituted for frozen default).
- *Scope*: 16 configurations including frozen Default EAKD-RCF (MCC = 0.6562) and reduced-capacity MLP-32 (MCC = 0.6583). | *Rows × Cols*: 16 × 12

## Supplementary Table S11a (`Table_S11a_historical_225fold_cost`)
**Supplementary Table S11a. Historical 225-fold computational costs across 27 configurations (recovered from core checkpoints; separate cohort from Table S11b).**
- *Note*: Historical 225-fold cohort recovered from core checkpoints (strictly separate from the matched CPU benchmark in Table S11b). Serialized model size is reported in KiB (= bytes / 1024).
- *Scope*: 27 configurations × 225 core outer folds; serialized size converted strictly as KiB = bytes / 1024. | *Rows × Cols*: 27 × 8

## Supplementary Table S11b (`Table_S11b_fresh_matched_cpu_per_dataset`)
**Supplementary Table S11b. Matched single-threaded CPU computational cost breakdown per benchmark dataset (WDBC, Hepatitis, Sick).**
- *Note*: Matched single-threaded CPU benchmark (torch.set_num_threads(1)) on representative outer folds of WDBC, Hepatitis, and Sick. Serialized model size is in KiB (= bytes / 1024). Peak traced memory reflects Python tracemalloc allocations (not full operating-system process RSS).
- *Scope*: 30 rows (3 datasets × 10 methods); serialized size in KiB (= bytes / 1024); Python tracemalloc traced memory (MB, not full OS process RSS). | *Rows × Cols*: 30 × 11

## Supplementary Table S11c (`Table_S11c_deployment_branch_cost`)
**Supplementary Table S11c. Historical 225-fold EAKD-RCF deployment-branch inference latency and serialized model size.**
- *Note*: Actual deployment-branch profile of EAKD-RCF across all 225 core outer folds. Serialized sizes are computed as bytes / 1024 (KiB).
- *Scope*: 6 actually deployed candidate branches summing to 225 folds; serialized size in KiB (= bytes / 1024). | *Rows × Cols*: 6 × 9

## Supplementary Table S12 (`Table_S12_all41_formal_configs`)
**Supplementary Table S12. Complete multi-metric summary across all 41 unique formal configurations on the nine primary benchmark datasets.**
- *Note*: All 41 unique formal configurations across the nine primary benchmark datasets (9,225 method-fold evaluations total), ordered by descending macro-averaged MCC.
- *Scope*: All 41 formal configurations ordered by descending macro-averaged MCC (Conventional KD+RCF ranked #1 overall at 0.6187, EAKD-RCF #2 at 0.6123). | *Rows × Cols*: 41 × 13

## Supplementary Table S13 (`Table_S13_matched_paired_attribution_contrasts`)
**Supplementary Table S13. Matched paired attribution contrasts with nominal 95% confidence intervals and Wilcoxon-Holm tests across N = 9 primary benchmarks.**
- *Note*: Paired dataset-level contrasts across N = 9 primary benchmarks (nominal Student-t 95% CI, df = 8). Primary 6-contrast and exploratory 10-contrast Holm families are kept strictly separate.
- *Scope*: 80 rows (8 metrics × 10 paired contrasts); distinguishes original 6-contrast family from exploratory 10-contrast family. | *Rows × Cols*: 80 × 13

## Supplementary Table S14a (`Table_S14a_friedman_all9_metrics`)
**Supplementary Table S14a. Dataset-level Friedman omnibus test statistics across the 20 primary methods for all nine evaluation metrics (N = 9 blocks, df = 19).**
- *Note*: Dataset-level Friedman omnibus tests across the 20 primary methods with N = 9 benchmark datasets as blocks (df = 19). Omnibus significance indicates overall differences among methods, not pairwise superiority of EAKD-RCF.
- *Scope*: 9 evaluation metrics; N = 9 primary datasets as blocks (never 225 correlated folds). | *Rows × Cols*: 9 × 8

## Supplementary Table S14b (`Table_S14b_friedman_mean_ranks_9metrics`)
**Supplementary Table S14b. Friedman average ranks of the 20 primary methods across all nine evaluation metrics (N = 9 datasets; 1 = best, 20 = worst).**
- *Note*: Friedman average ranks across the N = 9 primary benchmark datasets (rank 1 = best, rank 20 = worst; ties assigned midranks).
- *Scope*: 20 primary methods ordered by MCC average rank (EAKD-RCF = 8.11). | *Rows × Cols*: 20 × 10

## Supplementary Table S14c (`Table_S14c_wilcoxon_holm_A_vs_19_all9_metrics`)
**Supplementary Table S14c. Pairwise Wilcoxon signed-rank tests, Holm-adjusted p-values, effect sizes, and Win/Tie/Loss counts for EAKD-RCF versus 19 primary baselines across nine metrics.**
- *Note*: Direction-aligned paired advantages of EAKD-RCF over each of the 19 primary comparators across N = 9 benchmarks (positive = favors EAKD-RCF). Nominal Student-t 95% CIs (df = 8); no pairwise comparison reaches significance after Holm correction across 190 pairs (MCC min Holm p = 0.7422).
- *Scope*: 171 rows (9 metrics × 19 baselines); reports raw p, full 190-pair Holm p, and 19-pair family Holm p. | *Rows × Cols*: 171 × 10

## Supplementary Table S15a (`Table_S15a_external_Mammography_OpenML_all27`)
**Supplementary Table S15a. Complete external evaluation across all 27 configurations on Mammography (OpenML ID 310; n = 11,183; IR = 42.01; 25 outer folds).**
- *Note*: Mammography (OpenML ID 310; n = 11,183; 260 positives; IR = 42.01; distinct from core UCI Mammographic Mass). 25 correlated outer folds under group-aware support-preserving splitting; reported descriptively.
- *Scope*: 27 configurations (20 primary + 7 attribution controls); 25 correlated outer folds reported descriptively (distinct from UCI Mammographic Mass). | *Rows × Cols*: 27 × 13

## Supplementary Table S15b (`Table_S15b_external_Abalone19_KEEL_all27`)
**Supplementary Table S15b. Complete external evaluation across all 27 configurations on Abalone19 (KEEL cod=115 derived from UCI Abalone; n = 4,174; IR = 129.44; 25 outer folds).**
- *Note*: Abalone19 (KEEL cod=115 derived from UCI Abalone DOI 10.24432/C55C7W by removing 3 duplicate rows; n = 4,174; 32 positives; IR = 129.44). 25 correlated outer folds reported descriptively.
- *Scope*: 27 configurations (20 primary + 7 attribution controls); 25 correlated outer folds reported descriptively. | *Rows × Cols*: 27 × 13

## Supplementary Table S16 (`Table_S16_frozen_config_and_hashes`)
**Supplementary Table S16. Frozen configuration provenance, historical SHA-256 verification seals, and verified public release / Zenodo archive identifiers.**
- *Note*: Historical frozen provenance seals (rows 1–26) are preserved unchanged without overwriting historical commit hashes. Verified current public archive identifiers (rows 27–30) are listed separately and were verified read-only via GitHub REST, DOI Handle, and DataCite APIs.
- *Scope*: 26 historical frozen provenance rows preserved unchanged plus 4 separated verified public archive rows (GitHub v1.5.6.2-revision.1, commit c4603e2e, Zenodo version DOI 10.5281/zenodo.25532297, concept DOI 10.5281/zenodo.25532296). | *Rows × Cols*: 30 × 5

## Supplementary Table S17a (`Table_S17a_validation_protocol_sensitivity`)
**Supplementary Table S17a. Validation and base-model refitting protocol sensitivity across 40 matched outer folds (Hepatitis, Sick, WDBC, WPBC).**
- *Note*: Evaluated across 40 matched outer folds (Hepatitis, Sick, WDBC, WPBC). Same-model validation is the frozen primary protocol; the other three protocols are exploratory sensitivity checks only.
- *Scope*: 4 protocols: Same-model validation (Primary) vs. three exploratory alternatives (Cross-fitted, Full refit OOF, Full refit retained). | *Rows × Cols*: 4 × 14

## Supplementary Table S17b (`Table_S17b_external_failure_diagnostics`)
**Supplementary Table S17b. External failure-mode diagnostics and exploratory support-threshold analyses on Abalone19 and Mammography.**
- *Note*: Complete 79-row external diagnostic registry for Abalone19 and Mammography. Exploratory calibration/threshold and support-gate diagnostics are explicitly tagged and do not replace frozen primary evaluations.
- *Scope*: 79 diagnostic rows spanning teacher ranking, raw student, deployed branch, calibration × threshold, and support-gate sensitivity (exploratory items explicitly labeled). | *Rows × Cols*: 79 × 11

## Supplementary Table S18a (`Table_S18a_sample_size_stratified`)
**Supplementary Table S18a. Sample-size stratified performance across the nine primary benchmark datasets.**
- *Note*: Values are decimal scores unless labeled otherwise (multiply by 100 for percentages); NLL is in nats; BS0 and BS1 denote negative- and positive-class conditional Brier scores.
- *Scope*: 48 rows across sample-size strata (n < 300, 300 <= n < 1000, n >= 1000) and key comparators. | *Rows × Cols*: 48 × 9

## Supplementary Table S18b (`Table_S18b_leave_one_dataset_out`)
**Supplementary Table S18b. Leave-one-dataset-out sensitivity analysis across the nine primary benchmark datasets.**
- *Note*: Values are decimal scores unless labeled otherwise (multiply by 100 for percentages); NLL is in nats; BS0 and BS1 denote negative- and positive-class conditional Brier scores.
- *Scope*: 70 rows (all-9 baseline plus 9 omitted-dataset subsets × 7 key methods). | *Rows × Cols*: 70 × 7

## Supplementary Table S19 (`Table_S19_candidate_selection_and_support`)
**Supplementary Table S19. Detailed EAKD-RCF candidate-selection frequencies and minority-class support statistics across datasets.**
- *Note*: Exact selection frequencies across all 225 core outer folds (9 datasets × 25 folds): Fixed fusion 74 (32.89%), Adaptive fusion 35 (15.56%), and Teacher-related outputs 116 (51.56%: LR 39, RF 28, Teacher Ensemble 27, XGBoost 22).
- *Scope*: 10 rows (9 primary datasets plus 225-fold total) with exact counts and percentages across all six candidates. | *Rows × Cols*: 10 × 16
