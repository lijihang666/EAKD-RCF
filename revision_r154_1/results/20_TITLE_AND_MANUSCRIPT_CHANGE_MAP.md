# 20_TITLE_AND_MANUSCRIPT_CHANGE_MAP — Title Revision, Terminology Alignment, and Manuscript Change Map (P5 / R1-m01)

Generated: 2026-12-21 (R1.5.4.1)
Status: **DRAFT_FOR_AUTHOR_REVIEW** (Original submitted manuscript `EAKD_RCF_Revised.docx` has NOT been overwritten; no submission has been made.)

---

## 1. Code-Verified Selection Behavior (Ground Truth from `selection.py` & Core 225 Folds)

In `R145_resume_E/selection.py` (`CandidateSelector.select` and `post()`), the RCF module performs **three sequential operations** on the validation split (`Val`):
1. **Candidate generation**:
   - Always constructs `fixed = 0.75 * p_student + 0.25 * p_teacher_ensemble`.
   - Fits the 10-dimensional dynamic fusion head (`rcf`, clipping teacher weight `alpha in [0.50, 0.95]`) whenever `len(Val) >= 60` and both classes are present in `Val`.
   - Adds teacher-related candidates (`teacher` weighted ensemble + `teacher_pool:LR`, `teacher_pool:RF`, `teacher_pool:XGB`) whenever the sub-training minority count satisfies `min(bincount(y_sub)) > 40`.
2. **Per-candidate post-calibration and threshold selection**:
   - Each candidate undergoes paired RAW vs Platt calibration and 199-point MCC grid search (`[0.01, 0.99]`) on `Val`.
3. **Reliability-constrained validation selection (`fixed` anchor with guard/tie tolerances)**:
   - Any non-anchor candidate must beat `fixed` under the balanced composite score plus ECE/Brier guard tolerances (`rcf_dynamic_ece_tol = 0.03`, `rcf_dynamic_brier_tol = 0.015`, `rcf_teacher_pool_ece_tol = 0.04`, `rcf_teacher_pool_brier_tol = 0.02`, tie tolerance `0.005`).
- **Observed empirical selection distribution across the 225 core outer folds (9 datasets × 5 repeats × 5 folds)**:
  - Fixed fusion (`fixed`): **74 / 225 (32.89%)**
  - Dynamic fusion (`rcf`): **35 / 225 (15.56%)**
  - Direct teacher output (**116 / 225 = 51.56%**): `teacher_pool:LR` (39), `teacher_pool:RF` (28), `teacher_pool:XGB` (22), weighted `teacher` ensemble (27).
- **Implication for Reviewer 1 Minor Comment 1 (`R1-m01`)**: Reviewer 1's critique is scientifically accurate. Calling the module only "reliable candidate fusion" understates that **51.56%** of core folds select a teacher-only candidate rather than fusing student and teacher probabilities, and "reliable" refers to the *validation-side reliability-constrained selection design*, not a universal mathematical guarantee of calibration or superiority on every dataset.

---

## 2. Title Comparison & Recommendation

| Option | English Title | Chinese Title | Pros & Alignment | Recommendation |
|---|---|---|---|---|
| **Original (Submitted)** | *Entropy-driven adaptive knowledge distillation with reliable candidate fusion for imbalanced binary classification* | 面向不平衡二分类的熵驱动自适应知识蒸馏与可靠候选融合方法 | Retains original phrasing, but triggers `R1-m01` because >50% of core folds select a teacher candidate rather than outputting a fused probability. | Replace |
| **Option 1 (Recommended — Minimal Revision)** | **Entropy-driven adaptive knowledge distillation with reliable candidate fusion and selection for imbalanced binary classification** | **面向不平衡二分类的熵驱动自适应知识蒸馏与可靠候选融合及选择方法** | Directly answers `R1-m01` with a two-word surgical addition (`and selection`), preserves exact continuity with `EAKD-RCF`, config `Final-A`, historical tables, and GitHub repository name `EAKD-RCF`. | **RECOMMENDED (Primary)** |
| **Option 2 (Alternative — Constraint-Emphasizing)** | *Entropy-driven adaptive knowledge distillation with candidate fusion and reliability-constrained selection for imbalanced binary classification* | 面向不平衡二分类的熵驱动自适应知识蒸馏及可靠性约束下的候选融合与选择方法 | Explicitly qualifies "reliability-constrained selection" in the title itself, removing any ambiguity that "reliable" implies a formal guarantee; slightly longer and shifts word order. | Optional Alternative |

### Terminology Preservation & Mapping Rule
- **Keep method acronym `EAKD-RCF`**, frozen configuration ID `Final-A`, code identifiers, historical result keys, and repository name `EAKD-RCF` unchanged (do NOT mutate core code or break traceability to `v1.0.0-scirep-submission` / `R145_resume_E`).
- **Explicit operational definition added in Abstract & Methods**:
  > *"Here, the RCF module denotes **reliable candidate fusion and selection**: it generates fixed-fusion (`0.75 s + 0.25 t`), dynamic 10-feature fusion (`alpha in [0.50, 0.95]`), and support-gated teacher candidates, and applies validation-side reliability-constrained selection (subject to ECE/Brier guards) that may output either a fused predictor or a direct teacher predictor. The term 'reliable' denotes this guard-constrained selection design rather than a universal guarantee of improved calibration or accuracy."*

---

## 3. Point-by-Point Draft Response for `R1-m01`

### English Draft (`R1-m01`)
> **Reviewer 1 (Minor Comment 1 — Title):** *Consider whether the term "reliable candidate fusion" accurately describes a mechanism that also selects teacher-related predictions rather than always performing fusion.*
>
> **Response:** We thank the reviewer for this precise and constructive observation. Our audit of the 225 formal outer folds across the 9 core datasets confirms that the post-distillation module outputs a fused predictor in 109/225 folds (74 fixed fusion `0.75 s + 0.25 t` and 35 dynamic RCF fusion) and directly selects a teacher-related predictor in 116/225 folds (51.56%: 39 LR, 28 RF, 22 XGBoost, and 27 weighted teacher ensemble). Calling the mechanism solely "candidate fusion" therefore omits the selection step.
>
> Accordingly, we propose revising the manuscript title to: **"Entropy-driven adaptive knowledge distillation with reliable candidate fusion and selection for imbalanced binary classification"** (while retaining the established acronym `EAKD-RCF` and repository name for continuity with code and tables). In the Abstract, Methods (Section on RCF formulation), Algorithm/Framework figure, Discussion, and Conclusion, we now explicitly define RCF as a combined candidate-fusion and validation-side reliability-constrained selection mechanism that can fall back to direct teacher outputs, and clarify that "reliable" describes the ECE/Brier-guarded selection rule rather than a universal guarantee.

### 中文对照拟答 (`R1-m01`)
> **审稿人 1（次要意见 1 — 题名）：** 建议考虑“reliable candidate fusion（可靠候选融合）”是否准确描述了一个不仅做融合、还会直接选择教师预测的机制。
>
> **回复：** 感谢审稿人的准确指正。经核查核心 9 个数据集的 225 个正式外折结果，蒸馏后模块在 109/225 折输出融合预测（固定融合 74 折、动态 RCF 融合 35 折），而在 116/225 折（51.56%）直接选择了教师候选（LR 39 折、RF 28 折、XGBoost 22 折、教师集成 27 折）。仅称“候选融合”确实未能涵盖验证侧候选选择机制。
>
> 因此，建议将论文英文题目微调为：**"Entropy-driven adaptive knowledge distillation with reliable candidate fusion and selection for imbalanced binary classification"**（中文对应：《面向不平衡二分类的熵驱动自适应知识蒸馏与可靠候选融合及选择方法》），同时保留已有方法简称 `EAKD-RCF`、代码配置标识与仓库名称以保持可追溯性。并在摘要、方法、框架图、讨论与结论中统一界定：RCF 包含候选生成、固定/动态融合与基于 ECE/Brier 守卫约束的验证侧选择，最终可能直接输出教师；“可靠”指约束型选择设计，而非对任意数据集的普遍保证。

---

## 4. Section-by-Section Manuscript Revision Map (Draft Locations — Author to Apply to Clean `.docx`)

| Manuscript Section | Anchor / Target Element | Planned Concrete Revision | Linked Reviewer IDs |
|---|---|---|---|
| **Title** | Document Title | Change `reliable candidate fusion` -> `reliable candidate fusion and selection`. | `R1-m01` |
| **Abstract** | Summary of method & results | Define RCF as fusion + validation-side reliability-constrained selection; replace any "outperforms all baselines" claim with exact 9-dataset macro means (`MCC 0.6123`, `Brier 0.1037`), note `Conventional KD + RCF` reaches `0.6187`, Holm-adjusted pairwise `p >= 0.7422`, and summarize the two external benchmarks (`Mammography_OpenML`, `Abalone19_KEEL`). | `ED-01`, `R1-M05`, `R1-M09`, `R1-m01`, `R1-m02` |
| **Introduction** | Contributions & novelty table | Insert explicit methodological comparison table distinguishing EAKD-RCF from Yang-ATD, CalibKD, BKD, CBD, UMKD-UDD, Stacking; frame contribution honestly as an integrated validation-guarded distillation-and-selection framework rather than claiming a standalone breakthrough per component. | `R1-M01`, `R1-M04` |
| **Methods — Teachers & Calibration** | Eq. (1)–(2), M13 OOF | Document exact Scheme A / M13 protocol: LR/RF use nested target-excluded 3-fold sigmoid Platt calibration, XGBoost is `RAW_BY_DESIGN`; teacher weights use raw nested OOF Brier `1/(Brier + 1e-6)` while soft targets use calibrated probabilities; disclose M12-S vs M12-O/M12-F/M11-CF sensitivity and Val reuse limitation. | `R1-M02`, `R1-M11`, `R1-M12`, `R1-M13` |
| **Methods — Loss, Temperature, Reliability** | Eq. (3)–(7), gradients | Provide exact formulas `T = 1 + H^2`, `r = y p + (1-y)(1-p)`, `ell = 0.05 + 0.45 clip((r-0.5)/0.5, 0, 1)`, `lambda = mean(ell)`, Effective Number `beta = 0.999`, `mu_brier = 0.05`; note mathematical coupling between `H` and `r` (both functions of `p`); report real batch autograd gradient decomposition. | `R1-M02`, `R1-M03`, `R1-M04`, `R1-M14`, `R1-M15` |
| **Methods — RCF Module** | Candidate pool, guards, fallbacks | Explicitly define candidate pool (`fixed`, `rcf`, `teacher`, `teacher_pool:{LR,RF,XGB}`), `Val >= 60` head threshold, `Sub min class > 40` teacher-pool threshold, `alpha in [0.50, 0.95]`, exact ECE/Brier guard & tie tolerances, 199-point MCC threshold grid `[0.01, 0.99]`. | `R1-M06`, `R1-m01`, `R1-m14` |
| **Methods — Datasets & External Validation** | Table 1 (Dataset Profile) | Update BCWO to fixed `699 × 9` (`458/241`, `16` missing, grouped by `645` unique case IDs, not claiming patient-level independence); add external section for `Mammography_OpenML` (OpenML 310, `11,183 × 6`, `IR=42.01`, M-A 25-fold group-isolated protocol) and `Abalone19_KEEL` (`4,174 × 8`, `IR=129.44`, 25-fold stratified, UCI CC BY 4.0 derivation). | `R1-M10`, `R1-E06`, `R1-E15`, `R2-C01` |
| **Results — Main 20-Method Comparison & 9-Control Attribution** | Tables 2–3, Fig. 4, 7 | Keep pre-specified 20-method main table (`Final-A` MCC `0.612250` #1 vs `Stacking` `0.611491`, Holm `p >= 0.7422`) AND separate 9-control attribution table explicitly showing `Conventional KD + RCF` (`0.618654`), `teacher_only` (`0.611073`), `noKD_RCF` (`0.604349`), `ensemble` (`0.606833`), 2×2 RCF×KD attribution (`+0.021828`, `+0.026815`, DiD `+0.004986`), and exact 225-fold selection breakdown (116 teacher / 74 fixed / 35 RCF). | `ED-01`, `R1-M05`, `R1-M07`, `R1-M08`, `R1-M09`, `R1-E01`–`E03`, `R2-C02` |
| **Results — Factorial Ablation, Temp/Rel, Calibration, IR, External, Cost** | Tables 4–15, Figs. 2–15 | Report 2×2×2 factorial effects (all 95% CIs cross zero; `noBrier` weakens MCC slightly but Brier nearly flat), 6 temperature & 4 reliability variants, full calibration metrics (`ECE, Brier, Brier0/1, NLL eps=1e-8, BSS, AP`), EXP09 + reviewer IR strata & leave-Sick-out, controlled-IR (including Sick 100:1 negative result), full Mammography M-A & Abalone19 results + AB01–AB05 failure attribution + G0/G1/G2 gate sensitivity, and full training/shared/deployment cost & baseline fairness table. | `R1-M10`, `R1-M15`–`M19`, `R1-E04`–`E15`, `R2-C01` |
| **Discussion & Limitations** | Dedicated Limitations subsection | Explicitly state: (1) lack of Holm-corrected pairwise significance across 9 datasets; (2) `Conventional KD + RCF` slightly higher macro MCC than `Final-A`; (3) 51.56% direct teacher selection limits student-only deployment savings; (4) BCWO duplicate IDs & Mammography lack of patient IDs preclude patient-level independence claims; (5) Abalone19 extreme-minority failure (`32` positives) & non-high-dimensional tabular scope; (6) historical R145 PyTorch student weight/RNG archive boundary (`REPRO_LIMITED_EVIDENCE`). | `ED-01`, `R1-M07`, `R1-M09`, `R1-M10`, `R1-M20`, `R1-m23`, `R1-m24` |
| **Code & Data Availability** | Final section | Link versioned GitHub repository (`https://github.com/lijihang666/EAKD-RCF`), pinned `requirements_lock.txt`, clean-dir reproduction script, UCI Abalone CC BY 4.0 conversion script + attribution (`10.24432/C55C7W`), OpenML 310 download script; note **Zenodo DOI pending author minting**. | `ED-02`, `R1-M20`, `R1-m25` |
