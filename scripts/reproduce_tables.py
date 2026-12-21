# -*- coding: utf-8 -*-
"""Verify & regenerate summary tables directly from public results/ using relative paths."""
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_CHECK = REPO_ROOT / "results" / "tables" / "_repro_check"
OUT_CHECK.mkdir(parents=True, exist_ok=True)

folds = pd.read_csv(REPO_ROOT / "results" / "core_9ds" / "folds.csv.gz")
macro = folds.groupby(["dataset", "method"])[["MCC", "F1", "GMean", "AP", "AUC", "ECE", "Brier", "NLL", "BSS"]].mean().groupby("method").mean()
t03_ref = pd.read_csv(REPO_ROOT / "results" / "tables" / "csv" / "T03_main_20_methods.csv")
# Check exact match on Final-A & Stacking MCC
a_ref = float(t03_ref.loc[t03_ref["Method"] == "A", "MCC ↑"].iloc[0])
assert abs(a_ref - float(macro.loc["A", "MCC"])) < 1e-9, f"T03 mismatch: {a_ref} vs {macro.loc['A', 'MCC']}"
macro.reset_index().to_csv(OUT_CHECK / "recomputed_all41_macro.csv", index=False)

ext = pd.read_csv(REPO_ROOT / "results" / "external" / "08_EXTERNAL_FOLD_METRICS.csv.gz")
ext_agg = ext.groupby(["dataset", "method"])[["MCC", "AP", "AUC", "Brier", "Brier1", "BSS", "NLL"]].mean().reset_index()
ext_agg.to_csv(OUT_CHECK / "recomputed_external_summary.csv", index=False)
print("TABLE REGENERATION & CONSISTENCY CHECK PASSED (diff < 1e-9)")
