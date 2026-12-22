# -*- coding: utf-8 -*-
"""
Matched Single-Threaded CPU Computational Cost Benchmark (R1.5.6.2 Public Release).
100% relative paths — takes user-supplied --data-dir containing verified raw core datasets.
Separates shared M13 teacher build time, base/student train time, fusion head, calibration/threshold,
candidate selection, standalone vs shared-teacher incremental train time, single/batch inference
latency, peak tracemalloc memory, and deployed serialized object size.
"""
import os
for _env in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"]:
    os.environ[_env] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import pickle
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "src" / "frozen_core" / "runner"


def benchmark(data_dir: Path, datasets: list, methods: list, repeat: int = 0, fold: int = 0, out_csv: Path = None):
    sys.path.insert(0, str(RUNNER_DIR))
    old_cwd = os.getcwd()
    rows = []
    try:
        os.chdir(str(RUNNER_DIR))
        import core as F
        import formal_plan as fp
        import baselines145 as bl
        import run_final_all as rfa

        for ds in datasets:
            X, y, ids, g, q = fp.data(ds, data_dir, repeat, fold)
            u, v, b = q["sub"], q["val"], q["test"]
            y_work = y.copy()
            y_work[b] = -1
            c = fp.config(repeat)

            t0 = time.perf_counter()
            tr = fp.Teachers(X, y_work, g, c)
            t = tr.run(u, np.r_[v, b], True)
            shared_teacher_s = time.perf_counter() - t0
            teacher_bytes = len(pickle.dumps(tr.live, protocol=5))

            for m in methods:
                tracemalloc.start()
                if m in rfa.bn:
                    t1 = time.perf_counter()
                    res = bl.run(m, c, X, y_work, g, ids, u, v, b, t)
                    inc_s = time.perf_counter() - t1
                    full_s = inc_s + (shared_teacher_s if m in ("CBD", "KD", "BKD", "CCKD", "SRW-KD", "CalibKD", "UMKD-UDD-adapted", "Yang-ATD-adapted", "CB-DistillGrad") else 0.0)
                    dep_bytes = len(pickle.dumps(res, protocol=5))
                else:
                    key = {"noKD_RCF": "supervised", "KD_RCF": "KD", "student": "A", "fixed": "A"}.get(m, m)
                    pool = m if m in ["student", "fixed", "ensemble", "teacher_only"] else "student" if m in ["KD", "supervised"] else "full"
                    t1 = time.perf_counter()
                    mdl = None
                    if pool not in ["ensemble", "teacher_only"]:
                        mdl, _ = fp.student(c, X, y_work, t, key)
                    z = fp.stage(X, mdl, t, v)
                    test_s = fp.stage(X, mdl, t, b)
                    _prob, _th, lg, obj = fp.post(fp.runner(c), y_work[v], z, test_s, min(np.bincount(y_work[u])) > 40, pool=pool)
                    inc_s = time.perf_counter() - t1
                    full_s = shared_teacher_s + inc_s
                    dep_bytes = len(pickle.dumps((mdl, obj), protocol=5)) + teacher_bytes
                _, peak_b = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                rows.append({
                    "dataset": ds, "repeat": repeat, "fold": fold, "method": m,
                    "shared_teacher_s": shared_teacher_s if m not in ("LR", "XGBoost", "Soft Voting", "Stacking") else 0.0,
                    "incremental_s": inc_s,
                    "standalone_full_train_s": full_s,
                    "peak_tracemalloc_mb": peak_b / (1024 * 1024),
                    "deployed_pickle_kb": dep_bytes / 1024.0,
                })
                print(f"  [{ds} r{repeat}f{fold}] {m:14s}: full={full_s:7.3f}s | inc={inc_s:6.3f}s | peak={peak_b/1e6:5.2f}MB")
    finally:
        os.chdir(old_cwd)
    df = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run single-threaded CPU cost benchmark for EAKD-RCF & baselines.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=["WDBC", "Hepatitis"])
    ap.add_argument("--methods", nargs="+", default=["LR", "XGBoost", "KD", "KD_RCF", "A"])
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()
    benchmark(args.data_dir, args.datasets, args.methods, args.repeat, args.fold, args.out_csv)
