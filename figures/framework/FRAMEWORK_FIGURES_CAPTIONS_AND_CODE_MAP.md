# Framework Figures (Fig-Framework-01 to 03) — Bilingual Captions & Code-Mechanism Mapping

All three framework figures were generated from `src/p4_generate_framework_figures.py` using Times New Roman typography and the original manuscript's soft pastel visual palette. Each figure is delivered in four synchronized formats: `.svg` (vector), `.pdf` (vector), `.png` (600 dpi), and `.pptx` (natively editable DrawingML shapes & text).

---

## Fig-Framework-01 (Proposed Main Fig. 1)
- **Files**: `Fig-Framework-01.svg`, `Fig-Framework-01.pdf`, `Fig-Framework-01.png` (600 dpi), `Fig-Framework-01.pptx` (editable)
- **English Caption**:
  **Fig. 1. Overall experimental pipeline and strict train/validation/test data-isolation protocol of EAKD-RCF (Final-A: M12-S & M13).** Each dataset undergoes 5×5 repeated stratified cross-validation (seeds 42–46; external `Mammography_OpenML` uses pre-locked `M-A` `balanced_group_kfold` with 100% identical-feature group isolation while keeping the nine core datasets untouched). Within every outer training fold $D_{\text{train}}$, an inner 80/20 split separates $D_{\text{sub}}$ (preprocessing fitting, M13 target-excluded 5-fold inner OOF teacher generation, and EAKD student training) from $D_{\text{val}}$ (candidate calibration, threshold search, and guarded RCF selection). Under protocol M12-S, the exact $D_{\text{sub}}$-trained models predict on both $D_{\text{val}}$ and $D_{\text{test}}$ without a mismatched full-train refit; outer test labels $y_{\text{test}}$ remain completely isolated until final metric computation (perturbation check `0.00e+00`).
- **中文图注**:
  **图1. EAKD-RCF（Final-A：M12-S 与 M13 协议）整体实验流程与严格训练/验证/测试数据隔离机制。** 各数据集采用 5 次重复×5 折外层分层交叉验证（随机种子 42–46；外部集 `Mammography_OpenML` 在保持核心九集协议不变的前提下单独采用预锁定 `M-A` 分组分层划分以保证同特征组 100% 隔离）。在每个外层训练集 $D_{\text{train}}$ 内部再按 80/20 划分为 $D_{\text{sub}}$（严格拟合预处理、执行 M13 目标折排除式 5 折内部 OOF 教师生成与 EAKD 学生训练）和 $D_{\text{val}}$（候选概率校准、阈值搜索与带约束 RCF 选择）。依据 M12-S 协议，同一批在 $D_{\text{sub}}$ 上训练的基模型同时预测 $D_{\text{val}}$ 与外层测试集 $D_{\text{test}}$，消除全训练集重训导致的分布失配；外层测试标签 $y_{\text{test}}$ 绝不参与训练、校准或候选选择（标签扰动验收差异 `0.00e+00`）。
- **Code Mapping**:
  - Outer CV & Sub/Val split: `R145_resume_E/splits.py` (`make_splits`, seeds 42–46); External M-A: `R154_1_External_Validation/src/external_m_protocol.py`.
  - Fit-on-Sub preprocessing: `R145_resume_E/core.py` (`fit_preprocessor`, `transform_preprocessor`).
  - M12-S unified evaluation: `R145_resume_E/protocol.py`.
  - Metric sanitization (`eps=1e-8`): `R145_resume_E/core.py` L601–705.

---

## Fig-Framework-02 (Proposed Main Fig. 2)
- **Files**: `Fig-Framework-02.svg`, `Fig-Framework-02.pdf`, `Fig-Framework-02.png` (600 dpi), `Fig-Framework-02.pptx` (editable)
- **English Caption**:
  **Fig. 2. Entropy-driven adaptive knowledge distillation (EAKD) architecture and frozen mathematical formulation.** Inside $D_{\text{sub}}$, heterogeneous teachers (LR and RF with 3-fold inner sigmoid Platt calibration; XGBoost kept `RAW_BY_DESIGN`) generate leak-free OOF probabilities under M13 target-fold exclusion ($D_{\text{sub}} \backslash D_k$) and are aggregated via inverse raw-Brier weights $w_m \propto (\text{Brier}_{\text{raw},m} + 10^{-6})^{-1}$. Teacher binary entropy $H_i \in [0,1]$ governs sample-specific smoothing temperature $T_i = 1 + H_i^2 \in [1,2]$, whereas true-class reliability $r_i = y_i p_i^T + (1-y_i)(1-p_i^T)$ yields a **fold-level global scalar** distillation strength $\bar{\lambda} = \text{mean}(\ell_i) \in [0.05, 0.50]$ broadcast across all $D_{\text{sub}}$ samples (not a per-sample $\lambda_i$ weight). The student MLP (`Input(d) -> Hidden 1 (64) -> ReLU -> Dropout(0.1) -> Hidden 2 (32) -> ReLU -> Dropout(0.1) -> Output (1) -> Sigmoid`) is optimized with Effective-Number class weights ($\beta=0.999$) applied to both supervised BCE and $T_i^2 D_{\text{KL}}$ terms plus an auxiliary Brier penalty ($\mu_B = 0.05$).
- **中文图注**:
  **图2. 熵驱动自适应知识蒸馏（EAKD）架构与冻结数学机制。** 在 $D_{\text{sub}}$ 内部，异构教师池（LR 与 RF 经 3 折内部 Platt 校准，XGBoost 按设计保持原始概率 `RAW_BY_DESIGN`）在 M13 目标折排除式 5 折嵌套 OOF 下生成无泄漏预测，并按原始 Brier 倒数权重 $w_m \propto (\text{Brier}_{\text{raw},m} + 10^{-6})^{-1}$ 聚合为统一软目标 $p_i^T$。归一化二元熵 $H_i \in [0,1]$ 控制动态温度 $T_i = 1 + H_i^2 \in [1,2]$；真类可靠性 $r_i = y_i p_i^T + (1-y_i)(1-p_i^T)$ 经截断映射后取全折均值，形成**折级全局标量**蒸馏强度 $\bar{\lambda} = \text{mean}(\ell_i) \in [0.05, 0.50]$ 并广播至所有训练样本（明确非逐样本 $\lambda_i$）。学生 MLP（64→32→1，含 ReLU 与 Dropout 0.1）采用有效样本数类别权重（$\beta=0.999$，同时作用于硬标签 BCE 与 $T_i^2 D_{\text{KL}}$ 项）及辅助 Brier 正则（$\mu_B=0.05$）联合优化。
- **Code Mapping**:
  - M13 teacher OOF, Platt calibration, raw-Brier weights: `R145_resume_E/learning.py` L45–88.
  - Dynamic temperature $T_i = 1 + H_i^2$ & global fold scalar $\bar{\lambda}$: `R145_resume_E/learning.py` L90–135.
  - Student MLP (`64-32`) & EN-weighted BCE+KL+Brier loss: `R145_resume_E/learning.py` & `core.py`.

---

## Fig-Framework-03 (Proposed Main Fig. 3)
- **Files**: `Fig-Framework-03.svg`, `Fig-Framework-03.pdf`, `Fig-Framework-03.png` (600 dpi), `Fig-Framework-03.pptx` (editable)
- **English Caption**:
  **Fig. 3. Reliable candidate fusion and selection (RCF) module distinguishing validation-stage selection flow (solid arrows) from outer-test deployment inference flow (dashed red arrows).** From the frozen $D_{\text{sub}}$ student MLP (corrected `64 -> 32 -> 1` architecture) and heterogeneous teachers, RCF constructs up to six candidates: always-eligible fixed fusion (`0.75 p^S + 0.25 p^T`, selected in 74/225 core folds, 32.89%), dynamic 10-feature fusion (`alpha(x) in [0.50, 0.95]`, gated on $|D_{\text{val}}| \geq 60$ and two classes; 35/225, 15.56%), and support-gated direct teacher candidates (weighted ensemble 27, LR 39, RF 28, XGB 22; gated on $\min(\text{bincount}(y_{\text{sub}})) > 40$; total 116/225 = 51.56%). Each eligible candidate is evaluated in RAW and inner-CV Platt forms over a 199-point MCC threshold grid ($\tau \in [0.01, 0.99]$) subject to calibration guards ($\Delta\text{ECE} \leq 0.03/0.04$, $\Delta\text{Brier} \leq 0.015/0.020$, tie tolerance `0.005`, fallback to `fixed`). At deployment, Path A executes fused inference (48.44%), whereas Path B outputs the selected teacher directly without invoking the student MLP (51.56%).
- **中文图注**:
  **图3. 可靠候选融合与选择（RCF）模块架构图（实线表示验证期校准与选择流，红色虚线表示测试期部署推理流）。** 基于 $D_{\text{sub}}$ 冻结学生 MLP（已修正为 64→32→1 隐藏层标注）与异构教师池，RCF 构建最多 6 个候选：恒定可用的固定融合（`0.75 p^S + 0.25 p^T`，核心 225 折获选 74 次，32.89%）、动态 10 特征可靠性融合（$\alpha(x) \in [0.50, 0.95]$，门槛 $|D_{\text{val}}| \geq 60$ 且含双类，获选 35 次，15.56%）以及受少数类支持度门槛（$\min(\text{bincount}(y_{\text{sub}})) > 40$）控制的直接教师候选（集成 27、LR 39、RF 28、XGB 22，合计 116/225 = 51.56%）。所有合格候选均在 $D_{\text{val}}$ 上成对评估 RAW 与内部 Platt 校准及 199 点 MCC 阈值网格，并接受 ECE/Brier 校准约束与 `0.005` 平局容差（不满足时回退至固定融合）。测试推理期清晰分为路径 A（学生+教师融合输出，48.44%）与路径 B（直接教师输出、推理期无需调用学生模型，51.56%）。
- **Code Mapping**:
  - Candidate pool, support gates, 10-feature dynamic RCF head, ECE/Brier guards, fallback & tie tolerance: `R145_resume_E/selection.py`.
  - Exact 225-fold selection frequencies: `R153_Independent_Audit/publication/T10.csv` & `formal/folds.csv`.
