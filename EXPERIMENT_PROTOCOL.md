# 03 — Frozen Algorithm Definition (Final-A / EAKD-RCF)

- **Configuration Identifier**: `A` (`EAKD-RCF`, Final-A, frozen — NO further hyperparameter search or algorithmic modification permitted)
- **Frozen Configuration Hash (`FINAL_REVISED_CONFIG.json['configuration_hash']`)**: `6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a`
- **Frozen Ablation Bit Definitions (`learning.py` L92–116, `formal_plan.py` L17/40, `selection.py` L160/168)**:
  - `011` (`T=0`): `T_FIXED = 2.0` (fixed temperature 2.0, vs. frozen `T_INC(H) = 1 + H^2`, $\gamma = 2.0$)
  - `101` (`R=0`): `REL_FIXED = 0.275` (fixed distillation weight 0.275, vs. fold-level global reliability $\bar{\lambda}$)
  - `110` (`C=0`): `pool = 'C0'` = `head_else_fixed` (adaptive RCF fusion head when $|D_{\text{val}}| \ge 60$ and both classes exist, else fixed fusion — without multi-candidate pool selection; distinct from Stage-3 always-fixed fusion `fixed`)
- **Authoritative Source Code**:
  - `R145_resume_E/core.py` (metrics, `sanitize_probabilities(eps=1e-8)`, Platt calibration, threshold search, effective-number weights)
  - `R145_resume_E/splits.py` (5×5 stratified repeated CV, seeds 42–46; Sub/Val 80/20 split; group isolation)
  - `R145_resume_E/learning.py` (M13 target-excluded multi-teacher OOF, dynamic temperature, global reliability scaling, student MLP training)
  - `R145_resume_E/selection.py` (RCF fixed fusion, dynamic reliability-constrained fusion head, single-teacher/ensemble candidates, validation-side calibration & guarded MCC selection)
  - `R145_resume_E/protocol.py` (M12-S unified evaluation protocol)
  - `R154_1_External_Validation/src/external_m_protocol.py` (External-only M-A `balanced_group_kfold` adapter for `Mammography_OpenML`; core 9 datasets untouched)

## 1. Evaluation & Data-Isolation Protocol (M12-S & M13)
1. **Outer Repeated Cross-Validation**: 5 repeats × 5 folds (seeds 42–46) on 9 core datasets (25 folds/dataset, 225 core folds total) and on `Abalone19_KEEL` (25 folds). On `Mammography_OpenML`, due to an intact 3,329-row identical-feature conflicting-label group causing 17/25 nested support failures under standard `StratifiedGroupKFold`, the pre-locked external protocol **M-A** (`balanced_group_kfold`, 5×5 outer, 100% group-isolated) is used without modifying core 9-dataset splits.
2. **Inner Sub/Val Split (`M12-S`)**: Each outer training fold $D_{\text{train}}$ is split 80/20 into $D_{\text{sub}}$ and $D_{\text{val}}$. All scalers/imputers/encoders, teachers, student MLP, calibrators, dynamic RCF head, and decision thresholds are fitted strictly within $D_{\text{train}}$ ($D_{\text{sub}}$ for base models, $D_{\text{val}}$ for calibration/selection/thresholding). The **same** $D_{\text{sub}}$-trained base models predict on $D_{\text{val}}$ and $D_{\text{test}}$ (`M12-S` — eliminating the old train/eval model mismatch). Outer test labels $y_{\text{test}}$ are never used until final metric computation (verified zero perturbation diff `0.00e+00`).
3. **Target-Excluded Teacher OOF (`M13`)**: Inside $D_{\text{sub}}$, 5-fold stratified inner OOF generates out-of-fold teacher probabilities for student distillation. For each inner target fold $k$, teacher Platt calibrators (3-fold sigmoid CV on LR and RF; XGBoost kept `RAW_BY_DESIGN`) and teacher quality weights $w_m \propto (\text{Brier}_{\text{raw},m} + 10^{-6})^{-1}$ are fitted strictly on $D_{\text{sub}} \setminus D_k$ — zero target-fold leakage.

## 2. Entropy-Driven Adaptive Knowledge Distillation (EAKD)
- **Teacher Pool**: Logistic Regression (`LR`), Random Forest (`RF`), XGBoost (`XGB`), standardized features (median imputation + `StandardScaler` fit on $D_{\text{sub}}$).
- **Teacher Ensemble Soft Target**: $p_i^T = \sum_{m=1}^3 w_m p_{i,m}^T$, clipped to $[10^{-8}, 1-10^{-8}]$.
- **Normalized Binary Entropy**:
  $$H_i = -\frac{p_i^T \log_2 p_i^T + (1-p_i^T)\log_2(1-p_i^T)}{\log_2 2} \in [0, 1]$$
- **Frozen Dynamic Temperature**:
  $$T_i = T_{\min} + (T_{\max} - T_{\min}) H_i^\gamma = 1 + H_i^2, \quad T_{\min}=1.0,\; T_{\max}=2.0,\; \gamma=2.0$$
- **Global Fold-Level Reliability Distillation Strength** (CRITICAL CORRECTION vs. original draft):
  - Per-sample teacher-label agreement on $D_{\text{sub}}$: $r_i = y_i p_i^T + (1-y_i)(1-p_i^T)$
  - Sample reliability score: $\ell_i = 0.05 + 0.45 \cdot \operatorname{clip}\left(\frac{r_i - 0.5}{0.5}, 0, 1\right) \in [0.05, 0.50]$
  - **Actual frozen implementation (`learning.py` L96–134)**: $\bar{\lambda} = \frac{1}{|D_{\text{sub}}|} \sum_{i \in D_{\text{sub}}} \ell_i$ is broadcast as a **fold-level scalar** across all training samples in $D_{\text{sub}}$. It is **NOT** an enabled per-sample $\lambda_i$ mechanism.
- **Student Architecture & Optimization**: 2-hidden-layer MLP (`Input(d) -> Dense(64) -> ReLU -> Dropout(0.1) -> Dense(32) -> ReLU -> Dropout(0.1) -> Dense(1) -> Sigmoid`), Adam (`lr=0.01`, `weight_decay=1e-4`), batch size `128`, max `200` epochs, early stopping patience `30`, gradient norm clipping `5.0`.
- **Joint Training Loss**:
  $$\mathcal{L} = \frac{1}{N} \sum_{i=1}^N c_{y_i} \Big[(1-\bar{\lambda})\,\mathcal{L}_{\text{BCE}}(z_i^S, y_i) + \bar{\lambda}\,T_i^2\,D_{\text{KL}}\big(\sigma(z_i^T / T_i) \,\|\, \sigma(z_i^S / T_i)\big)\Big] + \mu_B \cdot \frac{1}{N}\sum_{i=1}^N (p_i^S - y_i)^2$$
  where $c_y \propto \frac{1-\beta}{1-\beta^{n_y}}$ are Effective-Number class weights ($\beta=0.999$) applied to **both** BCE and $T_i^2 D_{\text{KL}}$ terms, and $\mu_B = 0.05$ is the auxiliary Brier penalty.

## 3. Reliable Candidate Fusion and Selection (RCF)
- **Candidate Pool** (evaluated on $D_{\text{val}}$):
  1. `fixed`: Fixed fusion $p_{\text{fixed}} = 0.75\,p^S + 0.25\,p^T$ (always available).
  2. `rcf` (Dynamic Reliability-Constrained Fusion): 10-feature regularized logistic meta-head outputting $\alpha(x) \in [0.50, 0.95]$ via $p_{\text{rcf}} = \alpha(x) p^S + (1-\alpha(x)) p^T$, enabled when $|D_{\text{val}}| \ge 60$ and both classes appear in $D_{\text{val}}$.
  3. `teacher` (Weighted Teacher Ensemble) & `teacher_pool:{LR, RF, XGB}` (Individual Teachers): enabled when $\min(\text{bincount}(y_{\text{sub}})) > 40$ (support gate).
- **Calibration & Thresholding**: Each eligible candidate is evaluated in both RAW and inner-CV Platt-calibrated form on $D_{\text{val}}$ with a 199-point MCC threshold grid $\tau \in [0.01, 0.99]$ (step `0.005`).
- **Guarded Selection Rule**: Candidates must satisfy calibration guards relative to baseline (`dynamic`: $\Delta\text{ECE} \le 0.03$, $\Delta\text{Brier} \le 0.015$; `teacher_pool`: $\Delta\text{ECE} \le 0.04$, $\Delta\text{Brier} \le 0.02$; tie tolerance `0.005`).
- **Direct Teacher Selection Disclosure**: Across the 225 core folds, Final-A selects `fixed` in 74 folds (32.89%), `rcf` in 35 folds (15.56%), and a teacher candidate directly in **116 folds (51.56%)** (`LR`: 39, `RF`: 28, `XGB`: 22, `teacher` ensemble: 27). When a teacher candidate is selected, student inference is not used at deployment.

## 4. Frozen Metric Definitions (`core.py` L601–705)
- Probability sanitization: `np.clip(prob, 1e-8, 1.0 - 1e-8)` applied consistently to AUC, AP (PRAUC), Brier, Brier0, Brier1, Balanced Brier, ECE (10-bin), BSS (using training-fold natural prevalence $\pi_{\text{sub}}$), and NLL (`eps=1e-8`).
- Precision when $TP+FP=0$ is defined as `0.0` (`zero_division=0`).

## 5. Raw `FINAL_REVISED_CONFIG.json` Snapshot
```json
{
  "status": "FROZEN_DEVELOPMENT_SELECTION_ONLY",
  "approved_for_formal_run": false,
  "selected": "A",
  "mechanisms": [
    "T_INC",
    "REL_GLOBAL"
  ],
  "protocol": "M12-S",
  "weight": "TARGET_EXCLUDED_NESTED_WEIGHT",
  "scheme": "A",
  "fixed_teacher": 0.25,
  "parameters": {
    "data_dir": "data",
    "output_dir": "outputs/02_main_comparison",
    "datasets": "all",
    "methods_filter": "LR,RF,XGBoost,BalancedRF,EasyEnsemble,KD,Yang-ATD-adapted,BKD,CBD,CalibKD,CCKD,SRW-KD,UMKD-UDD-adapted,CB-DistillGrad,ESTD-KD-RCF",
    "n_splits": 5,
    "n_repeats": 5,
    "random_state": 42,
    "gamma": 2.0,
    "fixed_temperature": 2.0,
    "t_min": 1.0,
    "t_max": 2.0,
    "lambda_kd": 0.7,
    "use_class_balanced": true,
    "use_focal": false,
    "focal_gamma": 0.5,
    "cb_beta": 0.999,
    "use_adaptive_lambda": true,
    "use_reliability_lambda": true,
    "lambda_min": 0.05,
    "lambda_max": 0.5,
    "reliability_tau": 0.5,
    "reliability_power": 1.0,
    "use_reliable_soft_label": false,
    "estd_decouple_kd_class_weight": false,
    "label_smoothing_eps": 0.05,
    "use_brier_loss": true,
    "mu_brier": 0.05,
    "use_weighted_brier": false,
    "use_global_reliability_scale": false,
    "global_reliability_power": 1.0,
    "use_margin_loss": false,
    "margin_weight": 0.0,
    "margin_value": 1.0,
    "use_reliability_hard_boost": false,
    "hard_boost_weight": 0.0,
    "hard_boost_power": 1.0,
    "use_pairwise_rank_loss": false,
    "rank_loss_weight": 0.0,
    "rank_loss_margin": 1.0,
    "use_post_calibration": true,
    "use_teacher_oof": true,
    "use_teacher_calibration": true,
    "teacher_calibration_method": "sigmoid",
    "calibration_cv": 3,
    "inner_oof_splits": 5,
    "use_teacher_weighting": true,
    "teacher_weight_power": 1.0,
    "teacher_weight_metric": "brier",
    "use_samplewise_teacher_weighting": false,
    "samplewise_teacher_certainty_power": 1.0,
    "enable_teacher_svm": false,
    "use_threshold_search": true,
    "threshold_metric": "MCC",
    "threshold_val_size": 0.2,
    "student_lr": 0.01,
    "student_weight_decay": 0.0001,
    "student_epochs": 200,
    "student_batch_size": 128,
    "student_patience": 30,
    "grad_clip_norm": 5.0,
    "student_type": "mlp",
    "mlp_hidden1": 64,
    "mlp_hidden2": 32,
    "mlp_dropout": 0.1,
    "enable_lr": true,
    "enable_svm": true,
    "enable_rf": true,
    "enable_xgb": true,
    "enable_balanced_rf": true,
    "enable_easy_ensemble": true,
    "enable_public_kd_methods": true,
    "enable_dtkd_style_kd": true,
    "enable_bkd_style_kd": true,
    "enable_cbd_style_kd": true,
    "enable_krdistill_style_kd": true,
    "enable_bikd_style_kd": true,
    "enable_cckd_style_kd": true,
    "enable_srw_style_kd": true,
    "enable_umkd_style_kd": true,
    "enable_cbdistillgrad_style_kd": true,
    "bkd_weight_beta": 0.999,
    "cbd_resample_ratio": 1.0,
    "bikd_lambda_min": 0.0,
    "bikd_lambda_max": 0.6,
    "bikd_student_hardness_power": 1.0,
    "bikd_teacher_reliability_power": 1.0,
    "cckd_prior_power": 1.0,
    "srw_k_neighbors": 10,
    "srw_weight_strength": 1.0,
    "umkd_uncertainty_power": 3.0,
    "cbdg_conflict_floor": 0.25,
    "enable_diagnostic_outputs": true,
    "make_xai_plots": false,
    "enable_stage_contribution_suite": false,
    "enable_student_arch_sensitivity": false,
    "enable_alpha_bounds_sensitivity": false,
    "enable_teacher_state_analysis": true,
    "enable_statistical_tests": true,
    "teacher_state_quantile": 0.25,
    "alpha_min_grid": "0.10,0.30,0.50",
    "alpha_max_grid": "0.70,0.90,0.95",
    "enable_student": true,
    "enable_fixed_t_kd": true,
    "enable_atd_style_kd": true,
    "enable_calibkd_style": true,
    "enable_ours": true,
    "enable_ours_blend": false,
    "blend_teacher_weight": 0.25,
    "enable_ours_auto_blend": false,
    "enable_ours_alpha_sweep": false,
    "blend_alpha_grid": "0.0,0.25,0.5,0.75,1.0",
    "blend_selection_metric": "balanced",
    "blend_space": "prob",
    "enable_rcf_methods": true,
    "enable_gamma_tau_grid": false,
    "enable_rcf_ablation_suite": false,
    "rcf_min_alpha": 0.5,
    "rcf_max_alpha": 0.95,
    "rcf_C": 0.25,
    "rcf_min_val_samples": 60,
    "rcf_enable_teacher_candidate": true,
    "rcf_enable_teacher_pool_candidate": true,
    "rcf_teacher_guard_min_class": 40,
    "rcf_include_raw_teacher_candidate": false,
    "rcf_adaptive_post_calibration": true,
    "rcf_enable_student_guard": false,
    "rcf_candidate_min_gain": 0.0,
    "rcf_teacher_min_gain": 0.0,
    "rcf_teacher_tie_tol": 0.005,
    "rcf_teacher_pool_ece_tol": 0.04,
    "rcf_teacher_pool_brier_tol": 0.02,
    "rcf_dynamic_ece_tol": 0.03,
    "rcf_dynamic_brier_tol": 0.015,
    "rcf_dynamic_tie_tol": 0.005,
    "rcf_student_min_gain": 0.05,
    "rcf_student_mcc_gain": 0.05,
    "rcf_student_max_fixed_mcc": 0.55,
    "rcf_pareto_guard": false,
    "rcf_pareto_min_gain": 0.005,
    "rcf_pareto_ece_tol": 0.025,
    "rcf_pareto_brier_tol": 0.012,
    "rcf_enable_calibrator_pool": false,
    "rcf_isotonic_min_class": 20,
    "rcf_threshold_metric_pool": "",
    "rcf_dual_pareto_guard": false,
    "rcf_dual_mcc_tol": 0.005,
    "rcf_dual_gmean_tol": 0.01,
    "rcf_safe_calibrator_pool": false,
    "rcf_safe_cal_ece_tol": 0.002,
    "rcf_safe_cal_brier_tol": 0.001,
    "teacher_disagreement_gate": false,
    "teacher_entropy_gate_power": 1.0,
    "teacher_disagreement_gate_power": 1.0,
    "enable_ablation": false,
    "ablation_without_adaptive_temp": true,
    "ablation_without_adaptive_lambda": true,
    "ablation_with_legacy_reliable_soft_target": true,
    "ablation_with_v6_lambda_floor": true,
    "ablation_with_coupled_cb_kd_weight": true,
    "ablation_without_reliability_kd_weight": true,
    "ablation_without_brier": true,
    "ablation_without_cbfocal": true,
    "ablation_without_teacher_calibration": false,
    "plot_reliability": false,
    "plot_temp_distribution": false,
    "torch_num_threads": 1,
    "resume_from_partial": true,
    "verbose": 1
  },
  "seeds": [
    42,
    43,
    44,
    45,
    46
  ],
  "selection": {
    "default": "A",
    "checks": {
      "B": {
        "eligible": false,
        "low": -0.015448506323591698,
        "holm": 0.6539786991960301,
        "oriented": {
          "GMean": 0.0005953129166696991,
          "PRAUC": -0.002600885231337391,
          "Sensitivity": -0.008528791937681302,
          "ECE": -0.00042749136430421386,
          "Brier": -0.0014275774439330702,
          "Brier0": 0.00046663110835971217,
          "Brier1": -0.007595195873956628
        }
      },
      "C": {
        "eligible": false,
        "low": -0.01003698651005394,
        "holm": 0.6539786991960301,
        "oriented": {
          "GMean": 0.004494829229583774,
          "PRAUC": -0.0012974234150585628,
          "Sensitivity": 0.012644531271104875,
          "ECE": -0.0033681090150963627,
          "Brier": -0.001382718372595862,
          "Brier0": -0.00014566226234497687,
          "Brier1": -0.005613192703689096
        }
      },
      "D": {
        "eligible": false,
        "low": -0.0045010348269861195,
        "holm": 0.29296875,
        "oriented": {
          "GMean": 0.006954634700732321,
          "PRAUC": -0.003337422876880547,
          "Sensitivity": -0.007576740878341703,
          "ECE": -5.004636521450945e-05,
          "Brier": -0.001352817646864013,
          "Brier0": 0.00014136525889052454,
          "Brier1": -0.007540573829603492
        }
      }
    },
    "rule": "42bc13e459d5fbc7b88804fa45f97796668c50da879baf60b96b9608edc08525",
    "evidence": "ce7836545e06f6fa93c9b7740d86dd337b379649fffb5beec2c668006f13700d"
  },
  "formulas": "# \u5171\u540c\u65b9\u6cd5\u4e0e\u6bd4\u8f83\u8fb9\u754c\n\n\u7b97\u6cd5\u4ee5 configs/formal_main_experiment.json \u4e3a\u5b8c\u6574\u53c2\u6570\u8868\uff0cmethod_selection_rule.json \u5b9a\u4e49\u7ec4\u5408\uff0c\u5b9e\u9645\u6267\u884c\u53ea\u7531\u4fee\u8ba2\u5165\u53e3\u53ca\u9879\u76ee\u5185\u6a21\u5757\u8d1f\u8d23\u3002\u6838\u5fc3\u4e0e\u9002\u914d\u65b9\u6cd5\u5747\u65e0\u5916\u6d4b\u8c03\u53c2\u3002\u8bad\u7ec3\u79cd\u5b50 42+\u96f6\u57fa\u91cd\u590d\u53f7\uff0c\u5f00\u53d1 0\u30011\uff0c\u62df\u6b63\u5f0f 0\u20134\u3002\u5916\u6298\u3001\u72ec\u7acb I\u3001Sub/Val \u4ee5 configs/split_manifest.json \u6709\u5e8f\u4f4d\u7f6e\u4e3a\u51c6\u3002\u7ec4\u952e\u8be6 DATA_SOURCES\u3002\u5e38\u89c4\u5916\u5c42 Sub \u7ea6\u4e3a\u5168\u6570\u636e 64%\uff0c\u5185\u5c42\u7ea6 51.2%\uff0c\u5b9e\u9645\u6570\u91cf\u89c1 role_support.csv\u3002\u6bcf\u6b21\u62df\u5408\u8303\u56f4\u91cd\u5efa\u4e2d\u4f4d\u6570\u3001\u4f17\u6570\u3001\u7f29\u653e\u53ca\u7f16\u7801\u3002I \u53ca\u5173\u8054\u7ec4\u4ece\u8be5\u8bc4\u4ef7\u94fe\u5168\u7a0b\u79fb\u9664\uff1b\u72ec\u7acb\u53ea\u9488\u5bf9\u8be5\u94fe\u3002I \u4e5f\u53ef\u80fd\u5728\u5176\u4ed6\u6298\u4f5c\u4e3a\u8bad\u7ec3\u6837\u672c\u3002\n\n1. Sub \u4e94\u6298 OOF\u3002\u5bf9\u76ee\u6807 B\uff0cD=Sub\u2212B\u3002LR \u548c RF \u5728 D \u5185\u4e09\u6298\u5206\u522b\u7528\u4e24\u6298\u62df\u5408\u9884\u5904\u7406\u53ca\u6a21\u578b\u3001\u4e00\u6298\u62df\u5408 sigmoid\uff0c\u4ee5\u4e09\u6210\u5458\u539f\u59cb\u6982\u7387\u5747\u503c\u8bc4\u4ef7 raw\uff0c\u4ee5\u5404\u81ea\u6821\u51c6\u540e\u5747\u503c\u878d\u5408\u3002XGB \u4e0d\u6821\u51c6\u3002\u53e6\u5728 D \u5185\u518d\u505a\u4e94\u6298\u540c\u6d41\u7a0b\u5f97\u5230\u5404\u6559\u5e08 Raw Brier\uff0c\u5f52\u4e00\u5316 (Brier+1e\u22126)^\u22121 \u4e3a w_D\u3002B \u8f6f\u6807\u7b7e\u4e3a w_D \u52a0\u6743\u6821\u51c6\u6808\u3002\u63a8\u7406\u7528\u6574\u4e2a Sub \u7684\u539f\u59cb OOF \u8bef\u5dee\u5b9a\u6743\uff0cSub \u6559\u5e08\u53ea\u62df\u5408\u4e00\u6b21\u5904\u7406 Val \u548c Test\u3002\u6bcf\u94fe (5\u00d7(1+5)+1)\u00d7(3+3+1)=217 \u4e2a\u57fa\u7840\u4f30\u8ba1\u5668\u3001186 \u4e2a sigmoid\u3002\u5386\u53f2\u5bf9\u7167\u5148\u5728\u5408\u6cd5 D \u4e0a\u505a\u516c\u5171\u9884\u5904\u7406\u518d\u4e09\u6298\u6821\u51c6\uff0cGLOBAL \u6743\u91cd\u4e0d\u6392\u9664 B\uff0c\u4e0d\u80fd\u7528\u4f5c\u6700\u7ec8\u8bc1\u636e\u3002\n2. p \u4e3a OOF \u8f6f\u6807\u7b7e\uff0c\u71b5 H \u7528\u88c1\u526a\u81f3 [1e\u22126,1\u22121e\u22126] \u7684\u4e8c\u5143\u81ea\u7136\u5bf9\u6570\u71b5\u9664 log 2\u3002INC=1+H\u00b2\uff0cSAT=1+(1\u2212exp(\u22122H))/(1\u2212exp(\u22122))\uff0cDOWN=2\u2212H\u00b2\uff0cFIXED=2\uff0cMEAN_FIXED=\u8bad\u7ec3 INC \u5747\u503c\uff0cCLASS_ENTROPY \u5bf9\u9884\u6d4b\u4e3a\u5c11\u6570\u7c7b\u7684 H\u00b2 \u9879\u51cf\u534a\uff0c0.5 \u5224\u4e3a\u6b63\uff0c\u652f\u6301\u5e73\u5c40\u4e0d\u51cf\u3002r=y p+(1\u2212y)(1\u2212p)\uff0cell=.05+.45 clip(2r\u22121,0,1)\u3002GLOBAL \u4e3a\u6837\u672c\u5747\u503c\uff0cCONDITIONAL \u4e3a\u6240\u5c5e\u771f\u7c7b\u5747\u503c\uff0cBALANCED \u4e3a\u4e24\u4e2a\u7c7b\u5747\u503c\u7684\u7b97\u672f\u5e73\u5747\uff0cFIXED=.275\u3002\u7f3a\u7c7b\u505c\u6b62\u3002H(p)=H(r) \u4e0d\u63d0\u4f9b\u72ec\u7acb\u8bc1\u636e\u3002\u6559\u5e08\u53ef\u9760\u6027\u4f7f\u7528\u8bad\u7ec3\u6807\u7b7e\u3002\n3. MLP 64/32\uff0cdropout .1\uff0cAdam .01\uff0cweight decay .0001\uff0cbatch 128\uff0c\u81f3\u591a 200 \u8f6e\uff0c\u8bad\u7ec3\u635f\u5931\u6539\u8fdb\u8d85\u8fc7 1e\u22127 \u4fdd\u5b58\uff0c\u8010\u5fc3 30\uff0c\u68af\u5ea6\u8303\u6570\u4e0a\u9650 5\u3002\u76d1\u7763\u4e0e KD \u540c\u7528 (1\u2212.999)/(1\u2212.999^\u7c7b\u6837\u672c\u6570) \u9664\u6837\u672c\u5747\u503c\u3002\u6279\u5e73\u5747 w[(1\u2212\u03bb)BCEWithLogits + \u03bb T\u00b2 KL(Bern(q)||Bern(u))] + .05(s\u2212y)\u00b2 \u7684\u9010\u4f8b\u548c\u9664\u6279\u5927\u5c0f\uff0cBrier \u4e0d\u52a0\u6743\u3002q=sigmoid(logit(p)/T)\uff0cu=sigmoid(z/T)\uff0cs=sigmoid(z)\u3002p\u3001KL \u4e24\u7aef\u5939\u81f3 1e\u22126 \u8fb9\u754c\u3002\u5916\u90e8 \u03bb \u8986\u76d6\u5185\u90e8\u503c\u540e\u9650 [0,.99]\u3002\u68af\u5ea6\u53ca\u9002\u914d\u6587\u732e\u89c1 diagnostic_specification\u3002\u4f20\u7edf KD \u4f7f\u7528 T=2\u3001\u03bb=.7\u3001\u9006\u9891\u7387\u548c\u65e0 Brier\uff0c\u4e0d\u80fd\u5355\u5f52\u56e0\u4e3a\u6e29\u5ea6\u3002\n4. Val \u5019\u9009\u6309 fixed\u3001\u96c6\u6210\u3001LR\u3001RF\u3001XGB\u3001RCF \u679a\u4e3e\u3002fixed=.75s+.25t\u3002Sub \u5c11\u6570\u7c7b >40 \u624d\u52a0\u6559\u5e08\u3002Val \u53cc\u7c7b\u4e14 n\u226560 \u624d\u62df\u5408 StandardScaler \u548c balanced LogisticRegression(C=.25,lbfgs,max_iter=1000)\u3002\u8f93\u5165 s,t\u3001\u4e24 logit \u622a\u81f3 \u00b110\u3001\u4e24\u7f6e\u4fe1\u5ea6 1\u2212H\u3001\u4e24\u504f\u79bb .5 \u7684\u7edd\u5bf9\u503c\u3001\u7edd\u5bf9\u5206\u6b67\u3001\u6559\u5e08\u65b9\u5dee\u3002alpha=clip((\u5934\u8f93\u51fa\u2212s)/(t\u2212s),.50,.95)\uff0c\u5206\u6bcd\u7edd\u5bf9\u503c\u22641e\u22126 \u7528 .50\u3002\u8f93\u51fa s+alpha(t\u2212s)\u3002C0 \u4ec5\u5934\uff0c\u53ef\u7528\u6027\u4e0d\u8db3\u5219 fixed\u3002\u7eaf\u6559\u5e08\u9009\u62e9\u53ea\u7528\u96c6\u6210\u4f5c\u951a\uff0c\u52a0\u5165\u7b26\u5408\u6761\u4ef6\u7684\u5355\u6559\u5e08\uff0c\u6cbf\u7528\u5355\u6559\u5e08 guard \u548c\u4e25\u683c\u6539\u8fdb\uff0c\u672a\u8fbe\u5219\u96c6\u6210\uff0c\u4e0d\u8bad\u7ec3\u5b66\u751f\u3002\u7eaf\u6559\u5e08\u3001\u7eaf\u5b66\u751f\u3001\u56fa\u5b9a\u878d\u5408\u5355\u5019\u9009\u540c\u6837\u4eab\u53d7\u6821\u51c6\u548c\u9608\u503c\u6bd4\u8f83\u3002\n5. \u6bcf\u5019\u9009 RAW \u4e0e logit Platt \u5404\u6309 199 \u70b9 [.01,.99] MCC \u6700\u5927\u7684\u9996\u70b9\uff0c\u2265\u9608\u503c\u4e3a\u6b63\u3002J=MCC+.25(F1+GMean)\u2212.20(ECE+Brier)\u3002Platt \u8d85\u51fa 1e\u221212 \u6216\u843d\u540e\u2264.002 \u4e14 ECE\u3001Brier \u5747\u4e0d\u52a3\u65f6\u91c7\u7528\u3002Identity \u4e0d\u6821\u51c6\uff1bGuarded \u53ea\u7528\u6709\u9650\u6b63\u659c\u7387\uff0c\u5426\u5219\u539f\u503c\u3002\u6559\u5e08\u6c60\u76f8\u5bf9 fixed \u548c\u5f53\u524d\u6700\u4f18\u90fd\u9650 ECE +.04\u3001Brier +.02\uff0c\u4e14\u76f8\u5bf9\u5f53\u524d\u5206\u6570\u4e25\u683c\u63d0\u5347\u3002\u96c6\u6210\u53ef\u5728 J \u5dee\u4e0d\u4f4e\u4e8e \u2212.005\u3001ECE \u4e0d\u589e\u3001Brier \u589e\u5e45\u2264.015 \u4e0b\u66ff\u4ee3\u3002RCF \u8981\u6c42\u76f8\u5bf9 fixed \u5206\u6570\u4e0d\u964d\u4e14 ECE/Brier \u6700\u591a\u589e .03/.015\uff0c\u66ff\u4ee3\u6559\u5e08\u4e5f\u6709\u4e0a\u8ff0 .005 \u5bb9\u5dee\uff1b\u666e\u901a\u66ff\u6362\u4e25\u683c\u66f4\u9ad8\u3002POOL_D \u5b66\u751f\u4ec5\u5728 fixed MCC\u2264.55 \u4e14\u5206\u6570\u548c MCC \u5747\u589e\u2265.05 \u65f6\u5177\u8d44\u683c\u3002\u5176\u4f59\u5e76\u5217\u53ca\u6b21\u5e8f\u89c1 selection.CandidateSelector\u3002Val \u91cd\u7528\u53ef\u5bfc\u81f4\u5185\u90e8\u4e50\u89c2\u6027\u3002\n6. M12-S \u4fdd\u7559\u540c\u4e00 Sub \u5bf9\u8c61\u3002O \u5411\u72ec\u7acb Full \u91cd\u8bad\u6a21\u578b\u8fc1\u79fb Val \u540e\u5904\u7406\u3002M11-CF \u4e94\u8def\u4ece Val \u7b2c k \u6298\u5f00\u59cb\u4f9d\u6b21 S/H/C/R/R\uff0c\u6d4b\u8bd5\u6309 SHA256(dataset|repeat|fold|\u4f4d\u7f6e) mod 5 \u8def\u7531\u3002R \u540c\u4e0a\uff0cC/H \u6bcf\u7c7b\u81f3\u5c11 2\uff0c\u5426\u5219 Identity/.5\uff0cS \u7f3a\u7c7b\u56de fixed\uff0c\u5206\u5c42\u4e0d\u8db3\u505c\u6b62\u3002M12-F \u5bf9\u8bad\u7ec3 OOF \u91c7\u7528\u7b2c 0 \u8def\u518d\u4f5c\u7528\u4e8e Full\uff0c\u4fdd\u7559\u8bad\u7ec3\u89c4\u6a21\u5dee\u5f02\u548c S \u7684\u95f4\u63a5\u4f9d\u8d56\u8b66\u793a\u3002\u5386\u53f2 F \u7684 OOF \u5b50\u5b66\u751f\u4f7f\u7528 GLOBAL\uff1b\u4fee\u8ba2\u654f\u611f\u6027\u53ef\u7edf\u4e00\u91c7\u7528\u5d4c\u5957\u6216 GLOBAL\uff0c\u987b\u6309\u914d\u7f6e\u5355\u5217\u3002\u4efb\u4f55\u654f\u611f\u6027\u5916\u6d4b\u5747\u4e0d\u6539\u53d8\u4e3b\u534f\u8bae\u3002\n",
  "hashes": {
    "analysis_matrix.py": "19eb3872ecb12b11b36b841dd81c5afe571e7b44a8ea8ec994dd3cf76f63a4ce",
    "baselines.py": "7cc12efc5e3e797266ac0a930e15d53a7526a5752d45cd4418a3f33a1330c1ee",
    "core.py": "ad154bda1cfb5a7e70383cde9fef12b03350248bf2c071b65907d091f8dedb34",
    "development.py": "9f44b8705e80e354f5e7bcba8c36ff7548e464dc251c405e92e6bca357ea5dba",
    "diagnostics_extra.py": "1f3826d5b6aa1ff5fb1849b2be7530a6fdc505f1f697e68475a246d9d050c6d8",
    "ESTD_KD_RCF_SCIENTIFIC_REPORTS_FINAL_REVISED.py": "fc1298156f7db3249c664cfc86a785baf39f0c4a5e7200496eb1a6e6456f8fd8",
    "formal_plan.py": "6d0d6ed172abdb4f7502f7a8be532a8d99d1c5453dffbaf05ba9998291b549b0",
    "learning.py": "53088c8a479249cf4d01ba4fd0e5a45bab65745c46cc4867311c1deb7a0c0263",
    "protocol.py": "68f6eb7c003d2f984bd0766a3021c6cee65be02fe888e9fa300102a541c1e5ea",
    "selection.py": "ae43e5dd795a572fbdc0fa1578b7bdc658a6c12e4e632f3e7e8cc3d45d54c12f",
    "splits.py": "f523d6a955b493b6dea30ad7e7ec813ed0d8dbb5cc9d395a3aa15579329b2d04",
    "configs/formal_main_experiment.json": "22f25ed7309472f4ee6fef3913a0047f729a25a17a9fb048afa30dde5d934495",
    "configs/input_hashes.csv": "3056a6cc78a690422f4872ce2df23933c7acf5093b42e1fdd0d8e526808424d4",
    "configs/split_manifest.json": "bade22872e6e3c58d5014dadc8c514839be19745e445c1543d8f03b90c44ddf6",
    "method_selection_rule.json": "42bc13e459d5fbc7b88804fa45f97796668c50da879baf60b96b9608edc08525",
    "requirements.txt": "26250378734edee656c97484ee30617a06270cc1b07b73716d8d983dd63e3a1c",
    "reports/03_final_method_definition.md": "8d8655434c8d94fb16bfd036f04adc5c28351e688a6312f00612413efb02dbc6"
  },
  "configuration_hash": "6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a"
}
```
