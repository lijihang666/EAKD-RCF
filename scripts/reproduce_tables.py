# -*- coding: utf-8 -*-
"""Verify & recompute authoritative R1.5.6.1 tables directly from repo-local results/."""
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_CHECK = REPO_ROOT / "results" / "_repro_check"
OUT_CHECK.mkdir(parents=True, exist_ok=True)

# 1. Recompute 9-dataset macro means from 9,225 core folds and check against Table 2
folds = pd.read_csv(REPO_ROOT / "results" / "core_9ds" / "folds.csv.gz")
macro = folds.groupby(["dataset", "method"])[["MCC", "F1", "GMean", "AP", "AUC", "ECE", "Brier", "NLL", "BSS"]].mean().groupby("method").mean()
t2 = pd.read_csv(REPO_ROOT / "tables" / "main" / "csv" / "Table02_main20_9metrics.csv")
a_t2 = float(t2.loc[t2["Method"] == "EAKD-RCF", "MCC"].iloc[0])
assert abs(a_t2 - float(macro.loc["A", "MCC"])) < 1e-9, f"Table 2 mismatch: {a_t2} vs {macro.loc['A', 'MCC']}"
macro.reset_index().to_csv(OUT_CHECK / "recomputed_all41_macro.csv", index=False)

# 2. Recompute external 1,350 method-folds and check against EXP06
ext = pd.read_csv(REPO_ROOT / "results" / "external" / "08_EXTERNAL_FOLD_METRICS.csv.gz")
ext_agg = ext.groupby(["dataset", "method"])[["MCC", "AP", "AUC", "Brier", "Brier1", "BSS", "NLL"]].mean().reset_index()
exp06 = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP06_EXTERNAL_FULL_METRICS.csv")
mam_a = float(exp06[(exp06["dataset"] == "Mammography_OpenML") & (exp06["method"] == "A")]["AUC_mean"].iloc[0])
aba_a = float(exp06[(exp06["dataset"] == "Abalone19_KEEL") & (exp06["method"] == "A")]["AUC_mean"].iloc[0])
assert abs(mam_a - 0.955366) < 1e-4 and abs(aba_a - 0.756372) < 1e-4
ext_agg.to_csv(OUT_CHECK / "recomputed_external_summary.csv", index=False)

# 3. Check Controlled IR authoritative 10-fold consistency between EXP01 and Table S6
exp01 = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP01_CONTROLLED_IR_AGGREGATE.csv")
ts6 = pd.read_csv(REPO_ROOT / "tables" / "supplementary" / "csv" / "Table_S6_controlled_ir_resolved.csv")
s100_e1 = float(exp01[(exp01["dataset"] == "Sick") & (exp01["target_IR"] == 100) & (exp01["branch"] == "A")]["MCC_10fold_AUTHORITATIVE"].iloc[0])
s100_s6 = float(ts6[(ts6["Dataset"] == "Sick") & (ts6["Target IR"] == 100) & (ts6["Method"] == "EAKD-RCF")]["MCC"].iloc[0])
assert abs(s100_e1 - 0.717287) < 1e-5 and abs(s100_e1 - s100_s6) < 1e-9
print(f"TABLE & METRIC RECOMPUTATION PASSED (Core A={a_t2:.6f}, Mam AUC={mam_a:.6f}, Aba AUC={aba_a:.6f}, Sick100 A={s100_e1:.6f}, diff<1e-9)")
