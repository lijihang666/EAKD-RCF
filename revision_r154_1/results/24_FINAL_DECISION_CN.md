# 24_FINAL_DECISION_CN — R1.5.4.1 外部数据集完整验证、机制归因与返修收尾最终报告

## 一、六项核心状态判定

- **FINAL_A_FROZEN**: `CONFIRMED`（正式主算法冻结为 Final-A，核心 9 集 9,225 方法折与原始冻结代码/历史树均零改动）
- **DATA_ACQUIRED_OR_EXACT_BLOCKED**: `DATA_ACQUIRED_VERIFIED`（Mammography_OpenML OpenML d/310、Abalone19_KEEL cod=115 完整集与官方 5 折、UCI 原始 Abalone CC BY 4.0 DOI 10.24432/C55C7W 全部实网下载并哈希核验通过；UCI→KEEL 转换脚本精确 0 误差复现 4,174 行，并证伪“通用去重等价”假设）
- **MAMMOGRAPHY_COMPLETE_OR_EXACT_PARTIAL**: `MAMMOGRAPHY_COMPLETE`（锁定组隔离 M-A 协议，25 折 × 27 方法 = 675/675 有效验证，25/25 教师对象，测试标签扰动 0 偏差）
- **ABALONE_COMPLETE_OR_EXACT_PARTIAL**: `ABALONE_COMPLETE`（原 5×5 协议 675/675 全部核验通过，与 R153 T11 最大差 ≤1e-12，重新下载代表折 11 方法从头重训与历史 R145 差异为 0.00e+00）
- **SUPPORT_DIAGNOSTICS_COMPLETE_OR_EXACT_PARTIAL**: `SUPPORT_DIAGNOSTICS_COMPLETE`（Abalone19 AB01–AB05、两外部集校准×阈值 2×2、G0/G1/G2 门槛敏感性、核心 9 集 2×2 归因与 IR/规模分层、27 方法成本/公平性审计及三集实测全部完成）
- **REVIEWER_DRAFT_AND_RELEASE_READY_OR_EXACT_GAPS**: `REVIEWER_DRAFT_AND_CODE_READY_AUTHOR_ADMIN_PENDING`（66 条中英文拟答、题名修订映射、干净目录四集真实训练复现与三类 ZIP 校验全部完成；Zenodo DOI、编辑部延期/投稿及清洁 Word 终稿仍待作者处理）

## 二、两个外部数据集完整核验结果（独立于核心 9 集主表）

### 1. Mammography_OpenML（OpenML ID 310，n=11,183，6 特征，260 正例，IR=42.01）
- **数据与分组**：7,848 个唯一特征组，3 个非单行组，最大组 `g=0` 含 3,329 行（3,322 负 + 7 正，唯一标签冲突组）。无患者 ID，不宣称患者级独立。
- **协议诊断与锁定**：原始 `StratifiedGroupKFold` 25 折仅 `8/25` 完整通过嵌套支持（`outer_ok=24/25`，`subval_ok=20/25`），根源在于贪心总样本均衡导致含 3,329 行大组时其他折丢失正类。零训练前按最小偏离原则锁定 **M-A** 协议（确定性类别均衡分组分配器 `balanced_group_kfold`，保持 5×5 外折、80/20 Sub/Val、5 折 M13 OOF、3 折校准、5 折 Stacking，100% 保持同特征组完整，25/25 折全部合法）。
- **27 方法核心表现（25 折均值 ± 折间 SD；注：单数据集 25 折相关，仅作描述性统计）**：
  - **Final-A (EAKD-RCF)**：MCC = **0.6012 ± 0.2202**（排第 **10/27**），AP = **0.7657**，AUC = **0.9554**，F1 = **0.5920**，ECE = **0.0321**，Brier = **0.0272**，Brier1 = **0.3026**。
  - **最强方法（ensemble）**：MCC = 0.6323，AP = 0.7715，Brier = 0.0149。
  - 关键对照：`KD_RCF` MCC=0.6035、`noKD_RCF` MCC=0.6199、`teacher_only` MCC=0.6186、`ensemble` MCC=0.6323、`Stacking` MCC=0.6118、`CBD` MCC=0.5827、`XGBoost` MCC=0.6315。

### 2. Abalone19_KEEL（KEEL cod=115 / UCI CC BY 4.0，n=4,174，8 特征，32 正例，IR=129.44）
- **数据与许可**：UCI 原始 `abalone.data`（4,177 行，CC BY 4.0，DOI `10.24432/C55C7W`）含 **0 条重复行**；KEEL `abalone19.dat`（4,174 行）精确剔除了 UCI 0-based 索引 `[716, 805, 4176]` 三条非重复负例。已提供确定性重建脚本并 0 误差验证，且重下载代表折 `r0f0` 11 方法重训与 R145 历史检查点差异为 `0.00e+00`。
- **27 方法核心表现（25 折均值 ± SD）**：
  - **Final-A (EAKD-RCF)**：MCC = **0.0407 ± 0.0470**（排第 **24/27**），AP = **0.0408**，AUC = **0.7564**，Brier = **0.0096**，Brier1 = **0.9124**。
  - **最强方法（Stacking）**：MCC = 0.0827，AP = 0.0411；`KD_RCF` MCC=0.0692，`LR` MCC=0.0733，`ensemble/teacher_only` MCC=0.0453。
- **失败归因（AB01–AB05）**：全集仅 32 正例，导致 Sub 仅 20–21 正例（全部 25 折 `allow_teacher_pool = (min<=40) = False`，教师单模型候选关闭，仅保留 `fixed` 与 `rcf` 头，同时 `teacher_only` 退化为与 `ensemble` 相同），Val 仅 5–6 正例、Test 仅 6–7 正例；基础教师本身排序极弱（加权教师集成 AP 仅约 0.048、Brier1 高达约 0.90+），在极端少数类稀疏下 Val 阈值优化与 Platt 校准方差极大。

## 三、支持门槛敏感性诊断（G0 冻结 vs G1/G2 探索性诊断，EXPLORATORY_ONLY）

| 数据集 | 方法 | 门槛方案 | MCC | AP | Brier | Brier1 | Recall |
|---|---|---|---:|---:|---:|---:|---:|
| Abalone19_KEEL | A | G0_frozen_gt40 | 0.0407 | 0.0408 | 0.0096 | 0.9124 | 0.2486 |
| Abalone19_KEEL | A | G1_teacher_pool_open | 0.0383 | 0.0398 | 0.0088 | 0.9458 | 0.1771 |
| Abalone19_KEEL | A | G2_guarded_platt_open | 0.0465 | 0.0412 | 0.0076 | 0.9730 | 0.2133 |
| Abalone19_KEEL | KD_RCF | G0_frozen_gt40 | 0.0692 | 0.0395 | 0.0078 | 0.9413 | 0.3905 |
| Abalone19_KEEL | KD_RCF | G1_teacher_pool_open | 0.0526 | 0.0370 | 0.0078 | 0.9592 | 0.2648 |
| Abalone19_KEEL | KD_RCF | G2_guarded_platt_open | 0.0555 | 0.0383 | 0.0076 | 0.9712 | 0.2438 |
| Abalone19_KEEL | noKD_RCF | G0_frozen_gt40 | 0.0439 | 0.0452 | 0.0105 | 0.9073 | 0.1933 |
| Abalone19_KEEL | noKD_RCF | G1_teacher_pool_open | 0.0569 | 0.0475 | 0.0086 | 0.9460 | 0.2133 |
| Abalone19_KEEL | noKD_RCF | G2_guarded_platt_open | 0.0579 | 0.0480 | 0.0076 | 0.9714 | 0.2190 |
| Abalone19_KEEL | teacher_only | G0_frozen_gt40 | 0.0453 | 0.0483 | 0.0077 | 0.9721 | 0.1200 |
| Abalone19_KEEL | teacher_only | G1_teacher_pool_open | 0.0628 | 0.0454 | 0.0077 | 0.9724 | 0.2800 |
| Abalone19_KEEL | teacher_only | G2_guarded_platt_open | 0.0583 | 0.0446 | 0.0076 | 0.9739 | 0.2648 |
| Mammography_OpenML | A | G0_frozen_gt40 | 0.6012 | 0.7657 | 0.0272 | 0.3026 | 0.7038 |
| Mammography_OpenML | A | G1_teacher_pool_open | 0.6012 | 0.7657 | 0.0272 | 0.3026 | 0.7038 |
| Mammography_OpenML | A | G2_guarded_platt_open | 0.5995 | 0.7653 | 0.0270 | 0.3096 | 0.7046 |
| Mammography_OpenML | KD_RCF | G0_frozen_gt40 | 0.6035 | 0.7617 | 0.0188 | 0.3206 | 0.6985 |
| Mammography_OpenML | KD_RCF | G1_teacher_pool_open | 0.6035 | 0.7617 | 0.0188 | 0.3206 | 0.6985 |
| Mammography_OpenML | KD_RCF | G2_guarded_platt_open | 0.6053 | 0.7608 | 0.0203 | 0.3142 | 0.6985 |
| Mammography_OpenML | noKD_RCF | G0_frozen_gt40 | 0.6199 | 0.7611 | 0.0200 | 0.3224 | 0.7031 |
| Mammography_OpenML | noKD_RCF | G1_teacher_pool_open | 0.6199 | 0.7611 | 0.0200 | 0.3224 | 0.7031 |
| Mammography_OpenML | noKD_RCF | G2_guarded_platt_open | 0.6210 | 0.7717 | 0.0220 | 0.3058 | 0.7038 |
| Mammography_OpenML | teacher_only | G0_frozen_gt40 | 0.6186 | 0.7548 | 0.0149 | 0.3341 | 0.6946 |
| Mammography_OpenML | teacher_only | G1_teacher_pool_open | 0.6186 | 0.7548 | 0.0149 | 0.3341 | 0.6946 |
| Mammography_OpenML | teacher_only | G2_guarded_platt_open | 0.6241 | 0.7652 | 0.0158 | 0.3184 | 0.6954 |

> 严格声明：G1 与 G2 均标为 `EXPLORATORY_ONLY`，不用于替换冻结的 `Final-A`。

## 四、核心 9 集归因、IR 分层、成本与题名修订要点
- **2×2 归因（`16_ATTRIBUTION_2x2_EFFECTS.csv`）**：EAKD 学生相对监督 MLP 全部 9 集提升（`+0.021918`，9W/0L，未校正 p=0.0039）；RCF 在 EAKD 下增量 `+0.026815`、传统 KD 下 `+0.021828`，差中之差 `+0.004986`（95% CI 跨零，不显著）；`KD_RCF`（0.618654）仍略高于 `A`（0.612250）。
- **IR 与受控 IR（`15_CORE_IR_AND_SIZE_STRATIFIED_ANALYSIS.csv`）**：核心 9 集仅 Sick 属 `IR>=10`；去 Sick 后对 CBD 优势收窄；受控 IR 保留 Sick 100:1 教师集成强于 A 的负向结果及 40 项不可行 NA。
- **成本与公平性（`17_COST_AND_FAIRNESS_AUDIT.csv`）**：已补齐全部 27 方法的独立/共享教师训练耗时与三集实测基准，如实披露 M13 嵌套教师开销及 51.56% 教师直选下的部署边界。
- **题名修订（`20_TITLE_AND_MANUSCRIPT_CHANGE_MAP.md`）**：推荐最小修订题名 *Entropy-driven adaptive knowledge distillation with reliable candidate fusion and selection for imbalanced binary classification*（保留 EAKD-RCF 简称）。
- **干净目录复现（`21_REPRODUCTION_REPORT.md`）**：从便携代码包解压至空目录，完成 WDBC、Hepatitis、Abalone19_KEEL、Mammography_OpenML 四集从头真实训练与外测标签扰动检验，均达 `0.00e+00` 偏差。

## 五、不能回答的问题与未关闭局限
1. 两个外部数据集特征维度分别为 6 与 8，仍不能代表高维组学/多领域表格场景；
2. BCWO 含重复病例 ID、Mammography_OpenML 缺乏患者 ID，均不能宣称患者级独立外部验证；
3. 核心 9 集 20 项主比较 Holm 校正后最小 p=0.7422，不宣称任何成对统计显著领先；
4. Zenodo 永久 DOI、编辑部延期/投稿确认及清洁修订稿 Word 终稿仍须作者亲自完成。
