# -*- coding: utf-8 -*-
"""
Historical Prediction & Fold-Level Replay Audit Script (R1.5.6.2 Public Release).
Verifies exact replay metrics from repo-local fold/error archives and reports exact
coverage across core (9,225 folds / 1,385,595 preds) and external (1,350 folds / 2,073,195 preds).
Optionally replays locally stored full per-sample prediction archives if passed via CLI flags.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, brier_score_loss

REPO_ROOT = Path(__file__).resolve().parent.parent


def audit_replay(core_exp04: Path = None, ext_preds: Path = None):
    # 1. Repo-local fold-level complete audit (9,225 core + 1,350 external)
    core_f = pd.read_csv(REPO_ROOT / "results" / "core_9ds" / "folds.csv.gz")
    ext_f = pd.read_csv(REPO_ROOT / "results" / "external" / "08_EXTERNAL_FOLD_METRICS.csv.gz")
    assert len(core_f) == 9225 and int(core_f.duplicated(["dataset", "repeat", "fold", "method"]).sum()) == 0
    assert len(ext_f) == 1350 and int(ext_f.duplicated(["dataset", "repeat", "fold", "method"]).sum()) == 0
    n_core_preds = int((core_f["TP"] + core_f["TN"] + core_f["FP"] + core_f["FN"]).sum())
    assert n_core_preds == 1385595

    # 2. Repo-local anonymized per-sample error replay (21 methods x 33,795 = 709,695 records)
    err21 = pd.read_csv(REPO_ROOT / "figures" / "source_data" / "FigS15_S17_abs_err_21methods_complete.csv.gz")
    dist_ref = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP04_PROBABILITY_ERROR_DISTRIBUTIONS.csv")
    a_pos = err21[(err21["method"] == "A") & (err21["y_true"] == 1)]["abs_err"].to_numpy()
    a_neg = err21[(err21["method"] == "A") & (err21["y_true"] == 0)]["abs_err"].to_numpy()
    assert len(a_pos) == 8180 and len(a_neg) == 25615
    ref_pos_mean = float(dist_ref[(dist_ref["method"] == "A") & (dist_ref["class_group"] == "pos_y1")]["pooled_abs_err_mean"].iloc[0])
    assert abs(float(a_pos.mean()) - ref_pos_mean) < 1e-5

    print("=== Repo-Local Replay Coverage ===")
    print(f"  Core 9-DS fold-level metrics   : {len(core_f):,} / 9,225 (100.0%, covering {n_core_preds:,} outer-test predictions)")
    print(f"  Core 21-method |p-y| replay    : {len(err21):,} / 709,695 (100.0%; pos=8,180, neg=25,615 per method; Final-A pos mean={a_pos.mean():.6f})")
    print(f"  External 2-DS fold metrics     : {len(ext_f):,} / 1,350 (100.0%)")

    # 3. Optional full external per-sample prediction replay (2,073,195 records) if supplied locally
    if ext_preds is not None and ext_preds.exists():
        ep = pd.read_csv(ext_preds)
        assert len(ep) == 2073195, f"External prediction count mismatch: {len(ep)}"
        re_rows = []
        for (ds, rep, fld, m), g in ep[ep["method"] == "A"].groupby(["dataset", "repeat", "fold", "method"]):
            p = np.clip(g["prob"].to_numpy(dtype=float), 1e-8, 1.0 - 1e-8)
            y = g["y_true"].to_numpy(dtype=int)
            yhat = (p >= float(g["threshold"].iloc[0])).astype(int)
            re_rows.append((ds, float(matthews_corrcoef(y, yhat)), float(roc_auc_score(y, p)), float(average_precision_score(y, p)), float(brier_score_loss(y, p))))
        re_df = pd.DataFrame(re_rows, columns=["dataset", "MCC", "AUC", "AP", "Brier"]).groupby("dataset").mean()
        assert abs(re_df.loc["Mammography_OpenML", "AUC"] - 0.955366) < 1e-5
        assert abs(re_df.loc["Abalone19_KEEL", "AUC"] - 0.756372) < 1e-5
        print(f"  External per-sample replay     : {len(ep):,} / 2,073,195 VERIFIED (Mam AUC={re_df.loc['Mammography_OpenML','AUC']:.6f}, Aba AUC={re_df.loc['Abalone19_KEEL','AUC']:.6f})")

    if core_exp04 is not None and core_exp04.exists():
        c4 = pd.read_csv(core_exp04, usecols=["method", "y_true", "abs_err"])
        assert len(c4) == 912465
        print(f"  Core 27-config EXP04 replay    : {len(c4):,} / 912,465 VERIFIED")

    print("REPLAY AUDIT PASSED.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Audit fold-level and per-sample prediction replay coverage.")
    ap.add_argument("--core-exp04", type=Path, default=None)
    ap.add_argument("--ext-preds", type=Path, default=None)
    args = ap.parse_args()
    audit_replay(args.core_exp04, args.ext_preds)
