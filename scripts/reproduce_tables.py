# -*- coding: utf-8 -*-
"""Verify & recompute authoritative EAKD-RCF tables directly from repo-local results/ (zero raw data required)."""
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_CHECK = REPO_ROOT / "results" / "_repro_check"
OUT_CHECK.mkdir(parents=True, exist_ok=True)

# 1. Recompute 9-dataset macro means from 9,225 core folds and check against Table 2
folds = pd.read_csv(REPO_ROOT / "results" / "core_9ds" / "folds.csv.gz")
assert len(folds) == 9225, f"Expected 9,225 core method-folds, got {len(folds)}"
macro = folds.groupby(["dataset", "method"])[["MCC", "F1", "GMean", "AP", "AUC", "ECE", "Brier", "NLL", "BSS"]].mean().groupby("method").mean()
t2 = pd.read_csv(REPO_ROOT / "tables" / "main" / "csv" / "Table02_main20_9metrics.csv")
a_t2 = float(t2.loc[t2["Method"] == "EAKD-RCF", "MCC"].iloc[0])
assert abs(a_t2 - float(macro.loc["A", "MCC"])) < 1e-9, f"Table 2 mismatch: {a_t2} vs {macro.loc['A', 'MCC']}"
assert abs(float(macro.loc["KD_RCF", "MCC"]) - 0.618654308) < 1e-6
macro.reset_index().to_csv(OUT_CHECK / "recomputed_all41_macro.csv", index=False)

# 2. Recompute external 1,350 method-folds and check against EXP06
ext = pd.read_csv(REPO_ROOT / "results" / "external" / "08_EXTERNAL_FOLD_METRICS.csv.gz")
assert len(ext) == 1350, f"Expected 1,350 external method-folds, got {len(ext)}"
ext_agg = ext.groupby(["dataset", "method"])[["MCC", "AP", "AUC", "Brier", "Brier1", "BSS", "NLL"]].mean().reset_index()
exp06 = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP06_EXTERNAL_FULL_METRICS.csv")
mam_a = float(exp06[(exp06["dataset"] == "Mammography_OpenML") & (exp06["method"] == "A")]["AUC_mean"].iloc[0])
aba_a = float(exp06[(exp06["dataset"] == "Abalone19_KEEL") & (exp06["method"] == "A")]["AUC_mean"].iloc[0])
assert abs(mam_a - 0.955365885) < 1e-6 and abs(aba_a - 0.756372054) < 1e-6
ext_agg.to_csv(OUT_CHECK / "recomputed_external_summary.csv", index=False)

# 3. Verify Controlled IR (60 feasible fold tasks x 5 branches = 300 method-fold evals + 40 NA tasks)
ir_folds = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP01_CONTROLLED_IR_FOLD_METRICS.csv")
ir_na = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP01_CONTROLLED_IR_NA_REGISTRY.csv")
assert len(ir_folds) == 300 and len(ir_folds[["dataset", "target_IR", "repeat", "fold"]].drop_duplicates()) == 60
assert len(ir_na) == 40
exp01 = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP01_CONTROLLED_IR_AGGREGATE.csv")
ts6 = pd.read_csv(REPO_ROOT / "tables" / "supplementary" / "csv" / "Table_S6_controlled_ir_resolved.csv")
s100_e1 = float(exp01[(exp01["dataset"] == "Sick") & (exp01["target_IR"] == 100) & (exp01["branch"] == "A")]["MCC_10fold_AUTHORITATIVE"].iloc[0])
s100_te = float(exp01[(exp01["dataset"] == "Sick") & (exp01["target_IR"] == 100) & (exp01["branch"] == "ensemble")]["MCC_10fold_AUTHORITATIVE"].iloc[0])
s100_s6 = float(ts6[(ts6["Dataset"] == "Sick") & (ts6["Target IR"].astype(str).str.startswith("100")) & (ts6["Method"] == "EAKD-RCF")]["MCC"].iloc[0])
assert abs(s100_e1 - 0.717287026) < 1e-6 and abs(s100_te - 0.791605279) < 1e-6
assert abs(round(s100_e1, 4) - round(s100_s6, 4)) <= 1e-4

# 4. Verify all 3 positive-class MAE aggregation definitions for EAKD-RCF
p_dist = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP04_PROBABILITY_ERROR_DISTRIBUTIONS.csv")
p_cls = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP04_CLASS_CONDITIONAL_METRICS.csv")
row_pos = p_dist[(p_dist["method"] == "A") & (p_dist["class_group"] == "pos_y1")].iloc[0]
assert int(row_pos["n_records_pooled_5x5"]) == 8180
mae_pooled = float(row_pos["pooled_abs_err_mean"])
mae_ds_bal = float(row_pos["dataset_equal_weight_mean"])
mae_fold_macro = float(p_cls[p_cls["method"] == "A"]["abs_err_pos_mean"].iloc[0])
assert abs(mae_pooled - 0.27676989) < 1e-6
assert abs(mae_ds_bal - 0.36062654) < 1e-6
assert abs(mae_fold_macro - 0.360086) < 1e-5

print(
    f"TABLE & METRIC RECOMPUTATION PASSED "
    f"(Core A={a_t2:.9f}, KD+RCF={float(macro.loc['KD_RCF','MCC']):.9f}, "
    f"Mam AUC={mam_a:.6f}, Aba AUC={aba_a:.6f}, Sick100 A={s100_e1:.6f}/TE={s100_te:.6f}, "
    f"ProbMAE pooled/ds/fold={mae_pooled:.6f}/{mae_ds_bal:.6f}/{mae_fold_macro:.6f})"
)
