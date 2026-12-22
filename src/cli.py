# -*- coding: utf-8 -*-
"""
Unified Public CLI for EAKD-RCF (Final-A) Reproducibility Release.
Supports relative cross-platform paths with ZERO hardcoded author paths.
"""
import os
for _env in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"]:
    os.environ[_env] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys
import json
import gzip
import time
import pickle
import argparse
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, matthews_corrcoef

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "src" / "frozen_core" / "runner"
EXT_DIR = REPO_ROOT / "src" / "external"


def _add_paths():
    for p in [str(RUNNER_DIR), str(EXT_DIR), str(REPO_ROOT / "src")]:
        if p not in sys.path:
            sys.path.insert(0, p)


def cmd_check_env(_args):
    _add_paths()
    pkgs = ["numpy", "scipy", "pandas", "sklearn", "torch", "xgboost", "imblearn", "matplotlib", "openpyxl"]
    print("=== 1. Package & Version Check ===")
    for p in pkgs:
        m = importlib.import_module(p)
        print(f"  {p:12s}: {getattr(m, '__version__', 'OK')}")
    print("=== 2. Frozen Core Module Import & seal() Verification ===")
    old_cwd = os.getcwd()
    try:
        os.chdir(str(RUNNER_DIR))
        import run_final_all as rfa
        seal_info = rfa.seal()
    finally:
        os.chdir(old_cwd)
    print(f"  seal() PASSED | parent_hash={seal_info['parent']} | methods={len(seal_info['methods'])} | approved={seal_info['approved']}")
    assert seal_info["parent"] == "6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a"
    assert seal_info["approved"] is True
    return True


def cmd_enumerate_tasks(_args):
    _add_paths()
    import run_final_all as rfa
    sm = json.loads((REPO_ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    datasets = sorted(sm.keys())
    n_folds = 25
    n_methods = len(rfa.keys) + len(rfa.bn)
    ext_reg = pd.read_csv(REPO_ROOT / "results" / "external" / "07_EXTERNAL_TASK_REGISTRY.csv")
    ext_methods = ext_reg[ext_reg["method"] != "teacher"] if "method" in ext_reg.columns else ext_reg
    summary = {
        "core_datasets": len(datasets),
        "core_folds_per_dataset": n_folds,
        "core_unique_configs": n_methods,
        "core_method_evals": len(datasets) * n_folds * n_methods,
        "core_teachers": len(datasets) * n_folds,
        "supplement_scheduled_tasks": 1310,
        "external_mammography_evals": int((ext_methods["dataset"] == "Mammography_OpenML").sum()),
        "external_abalone19_evals": int((ext_methods["dataset"] == "Abalone19_KEEL").sum()),
        "external_teachers": 50,
    }
    print("=== Formal, Supplement & External Task Enumeration ===")
    for k, v in summary.items():
        print(f"  {k:30s}: {v}")
    assert summary["core_datasets"] == 9
    assert summary["core_unique_configs"] == 41
    assert summary["core_method_evals"] == 9225
    assert summary["external_mammography_evals"] == 675
    assert summary["external_abalone19_evals"] == 675
    return summary


def run_representative_fold(dataset: str, data_dir: Path, methods: list, repeat: int = 0, fold: int = 0,
                            perturb_test_labels: bool = False):
    _add_paths()
    if dataset in ("Mammography_OpenML", "Abalone19_KEEL"):
        return run_external_fold(dataset, data_dir, methods, repeat=repeat, fold=fold, perturb_test_labels=perturb_test_labels)

    old_cwd = os.getcwd()
    try:
        os.chdir(str(RUNNER_DIR))
        import core as F
        import formal_plan as fp
        import baselines145 as bl
        import run_final_all as rfa

        X, y, ids, g, q = fp.data(dataset, data_dir, repeat, fold)
        u, v, b = q["sub"], q["val"], q["test"]
        y_true_test = y[b].copy()
        y_work = y.copy()
        y_work[b] = (1 - y_true_test) if perturb_test_labels else -1
        c = fp.config(repeat)
        tr = fp.Teachers(X, y_work, g, c)
        t = tr.run(u, np.r_[v, b], True)
        results = {}
        for k in methods:
            if k in rfa.bn:
                res = bl.run(k, c, X, y_work, g, ids, u, v, b, t)
                prob, th = res["prob"], res["threshold"]
            else:
                key = {"noKD_RCF": "supervised", "KD_RCF": "KD", "student": "A", "fixed": "A"}.get(k, k)
                pool = k if k in ["student", "fixed", "ensemble", "teacher_only"] else "student" if k in ["KD", "supervised"] else "C0" if k.isdigit() and k.endswith("0") else "full"
                m = None
                if pool not in ["ensemble", "teacher_only"]:
                    m, _info = fp.student(c, X, y_work, t, key)
                z = fp.stage(X, m, t, v)
                test = fp.stage(X, m, t, b)
                prob, th, lg, _obj = fp.post(fp.runner(c), y_work[v], z, test, min(np.bincount(y_work[u])) > 40, pool=pool)
            prob_s = F.sanitize_probabilities(np.asarray(prob, dtype=float), eps=1e-8)
            pred = (prob_s >= th).astype(int)
            results[k] = {
                "prob": prob_s,
                "threshold": float(th),
                "MCC": float(matthews_corrcoef(y_true_test, pred)),
                "AUC": float(roc_auc_score(y_true_test, prob_s)),
                "AP": float(average_precision_score(y_true_test, prob_s)),
                "Brier": float(brier_score_loss(y_true_test, prob_s)),
            }
        return results
    finally:
        os.chdir(old_cwd)


def run_external_fold(dataset: str, ext_data_dir: Path, methods: list, repeat: int = 0, fold: int = 0,
                      perturb_test_labels: bool = False):
    _add_paths()
    old_cwd = os.getcwd()
    try:
        os.chdir(str(RUNNER_DIR))
        import core as F
        import formal_plan as fp
        import baselines145 as bl
        import run_final_all as rfa

        if dataset == "Mammography_OpenML":
            cand_files = [
                ext_data_dir / "Mammography_OpenML310" / "mammography_openml_310_fresh.csv",
                ext_data_dir / "Mammography_OpenML.csv",
            ]
            fp_csv = next((p for p in cand_files if p.exists()), None)
            assert fp_csv is not None, f"Mammography CSV not found in {ext_data_dir}"
            df = pd.read_csv(fp_csv)
            y_col = "target" if "target" in df.columns else df.columns[-1]
            y = df[y_col].astype(int).to_numpy() if df[y_col].dtype.kind in "iu" else (df[y_col].astype(str).isin(["1", "positive", "'1'"])).astype(int).to_numpy()
            X = df.drop(columns=[y_col]).copy()
            # Identical-feature group IDs (matching M-A lock)
            g = pd.util.hash_pandas_object(X, index=False).factorize()[0]
            splits_list = json.loads((REPO_ROOT / "configs" / "mammography_locked_splits.json").read_text(encoding="utf-8"))
        else:
            cand_files = [
                ext_data_dir / "Abalone19_KEEL115" / "abalone19_keel_115_fresh.csv",
                ext_data_dir / "UCI_Abalone_1" / "abalone19_reconstructed_from_uci.csv",
                ext_data_dir / "Abalone19_KEEL_from_UCI.csv",
            ]
            fp_csv = next((p for p in cand_files if p.exists()), None)
            assert fp_csv is not None, f"Abalone19 CSV not found in {ext_data_dir}"
            df = pd.read_csv(fp_csv)
            y_col = "target" if "target" in df.columns else df.columns[-1]
            y = df[y_col].astype(int).to_numpy() if df[y_col].dtype.kind in "iu" else (df[y_col].astype(str).str.strip().isin(["1", "positive"])).astype(int).to_numpy()
            X = df.drop(columns=[y_col]).copy()
            g = np.arange(len(y))
            splits_list = json.loads((REPO_ROOT / "configs" / "abalone19_locked_splits.json").read_text(encoding="utf-8"))

        sp = next(s for s in splits_list if int(s["repeat"]) == repeat and int(s["fold"]) == fold)
        u = np.asarray(sp["sub"], dtype=int)
        v = np.asarray(sp["val"], dtype=int)
        b = np.asarray(sp["test"], dtype=int)
        ids = np.arange(len(y))
        y_true_test = y[b].copy()
        y_work = y.copy()
        y_work[b] = (1 - y_true_test) if perturb_test_labels else -1
        c = fp.config(repeat)
        tr = fp.Teachers(X, y_work, g, c)
        t = tr.run(u, np.r_[v, b], True)
        results = {}
        for k in methods:
            if k in rfa.bn:
                res = bl.run(k, c, X, y_work, g, ids, u, v, b, t)
                prob, th = res["prob"], res["threshold"]
            else:
                key = {"noKD_RCF": "supervised", "KD_RCF": "KD", "student": "A", "fixed": "A"}.get(k, k)
                pool = k if k in ["student", "fixed", "ensemble", "teacher_only"] else "student" if k in ["KD", "supervised"] else "full"
                m = None
                if pool not in ["ensemble", "teacher_only"]:
                    m, _info = fp.student(c, X, y_work, t, key)
                z = fp.stage(X, m, t, v)
                test = fp.stage(X, m, t, b)
                prob, th, lg, _obj = fp.post(fp.runner(c), y_work[v], z, test, min(np.bincount(y_work[u])) > 40, pool=pool)
            prob_s = F.sanitize_probabilities(np.asarray(prob, dtype=float), eps=1e-8)
            pred = (prob_s >= th).astype(int)
            results[k] = {
                "prob": prob_s,
                "threshold": float(th),
                "MCC": float(matthews_corrcoef(y_true_test, pred)),
                "AUC": float(roc_auc_score(y_true_test, prob_s)),
                "AP": float(average_precision_score(y_true_test, prob_s)),
                "Brier": float(brier_score_loss(y_true_test, prob_s)),
            }
        return results
    finally:
        os.chdir(old_cwd)


def cmd_export_and_stats(_args):
    folds = pd.read_csv(REPO_ROOT / "results" / "core_9ds" / "folds.csv.gz")
    macro = folds.groupby(["dataset", "method"])[["MCC", "F1", "GMean", "AP", "AUC", "ECE", "Brier", "NLL", "BSS"]].mean().groupby("method").mean()
    ext = pd.read_csv(REPO_ROOT / "results" / "external" / "08_EXTERNAL_FOLD_METRICS.csv.gz")
    ext_m = ext.groupby(["dataset", "method"])[["MCC", "AP", "AUC", "Brier", "Brier1", "NLL"]].mean()
    print("=== Recomputed Authoritative Metrics from Public Results ===")
    print(f"  Core 9-DS Final-A : MCC={macro.loc['A','MCC']:.9f}, AP={macro.loc['A','AP']:.6f}, AUC={macro.loc['A','AUC']:.6f}, Brier={macro.loc['A','Brier']:.6f}, NLL={macro.loc['A','NLL']:.6f}")
    print(f"  Core 9-DS KD_RCF  : MCC={macro.loc['KD_RCF','MCC']:.9f}")
    print(f"  Mammography A     : MCC={ext_m.loc[('Mammography_OpenML','A'),'MCC']:.6f}, AUC={ext_m.loc[('Mammography_OpenML','A'),'AUC']:.6f}, AP={ext_m.loc[('Mammography_OpenML','A'),'AP']:.6f}")
    print(f"  Abalone19 A       : MCC={ext_m.loc[('Abalone19_KEEL','A'),'MCC']:.6f}, AUC={ext_m.loc[('Abalone19_KEEL','A'),'AUC']:.6f}, AP={ext_m.loc[('Abalone19_KEEL','A'),'AP']:.6f}")
    assert abs(macro.loc["A", "MCC"] - 0.612250435) < 1e-6
    assert abs(macro.loc["KD_RCF", "MCC"] - 0.618654308) < 1e-6
    assert abs(ext_m.loc[("Abalone19_KEEL", "A"), "AUC"] - 0.756372) < 1e-5
    assert abs(ext_m.loc[("Mammography_OpenML", "A"), "AUC"] - 0.955366) < 1e-5
    print("  METRIC CONSISTENCY CHECK PASSED (0 discrepancies)")


def main():
    ap = argparse.ArgumentParser(description="EAKD-RCF Final-A Public Reproducibility CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-env")
    sub.add_parser("enumerate-tasks")
    p_smoke = sub.add_parser("run-smoke")
    p_smoke.add_argument("--dataset", required=True)
    p_smoke.add_argument("--data-dir", type=Path, required=True)
    p_smoke.add_argument("--methods", nargs="+", default=["A", "KD_RCF", "teacher_only", "LR"])
    p_smoke.add_argument("--repeat", type=int, default=0)
    p_smoke.add_argument("--fold", type=int, default=0)
    p_smoke.add_argument("--check-perturbation", action="store_true")
    sub.add_parser("export-and-stats")
    args = ap.parse_args()
    if args.cmd == "check-env":
        cmd_check_env(args)
    elif args.cmd == "enumerate-tasks":
        cmd_enumerate_tasks(args)
    elif args.cmd == "run-smoke":
        res = run_representative_fold(args.dataset, args.data_dir, args.methods, args.repeat, args.fold, False)
        for m, v in res.items():
            print(f"  [{args.dataset} r{args.repeat}f{args.fold}] {m:14s}: MCC={v['MCC']:.6f}, AUC={v['AUC']:.6f}, AP={v['AP']:.6f}, Brier={v['Brier']:.6f}, th={v['threshold']:.4f}")
        if args.check_perturbation:
            res_p = run_representative_fold(args.dataset, args.data_dir, ["A"], args.repeat, args.fold, True)
            diff = float(np.max(np.abs(res["A"]["prob"] - res_p["A"]["prob"])))
            print(f"  [PERTURBATION CHECK] max |prob - prob_perturbed| = {diff:.2e}")
            assert diff == 0.0, f"Test label leakage detected: {diff}"
    elif args.cmd == "export-and-stats":
        cmd_export_and_stats(args)


if __name__ == "__main__":
    main()
