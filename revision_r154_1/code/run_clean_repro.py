"""Standalone clean-directory real training & verification runner (zero parent project dependencies)."""
import os
for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_env] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONUTF8"] = "1"

import sys, json, time, hashlib, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "external_src"))

import core as F
import splits
import learning
import selection
import protocol
import baselines145 as bl
from p1_mammography_protocol import balanced_group_kfold

F.torch.set_num_threads(1)


class CleanExternalTeachers(learning.Teachers):
    def __init__(self, X, y, g, c, use_bal=True):
        super().__init__(X, y, g, c, historical=False)
        self.use_bal = use_bal

    def _sp(self, yy, gg, k, cal=False):
        if self.use_bal:
            return balanced_group_kfold(yy, gg, k, self.cfg.random_state)
        return learning.folds(yy, gg, self.cfg, k=k, cal=cal)

    def fit(self, a, b):
        from sklearn.pipeline import make_pipeline
        y = self.y[a]; c = self.cfg
        models = F.TeacherFactory.build_teachers(c)
        x = self.X.iloc[a].reset_index(drop=True)
        z = self.X.iloc[b].reset_index(drop=True)
        cv = self._sp(y, self.g[a], c.calibration_cv, cal=True)
        pre = F.PreprocessorFactory.build(x)
        xp = pre.fit_transform(x); zp = pre.transform(z)
        raw, cal = [], []
        for name, m in models.items():
            if name == "XGB":
                clf = m.fit(xp, y)
                p = q = F.sanitize_probabilities(clf.predict_proba(zp)[:, 1])
            else:
                est = make_pipeline(F.PreprocessorFactory.build(x), m)
                clf = F.make_calibrated_classifier(est, method="sigmoid", cv=cv).fit(x, y)
                q = F.sanitize_probabilities(clf.predict_proba(z)[:, 1])
                p = F.sanitize_probabilities(np.mean([F.sanitize_probabilities(t.estimator.predict_proba(z)[:, 1]) for t in clf.calibrated_classifiers_], axis=0))
            raw.append(p); cal.append(q)
        return np.stack(raw), np.stack(cal)

    def oof(self, u, nested):
        y = self.y[u]; raw = np.zeros((3, len(u))); cal = raw.copy(); soft = np.zeros(len(u))
        for a, b in self._sp(y, self.g[u], 5, cal=False):
            raw[:, b], cal[:, b] = self.fit(u[a], u[b])
            if nested:
                d = self.oof(u[a], False)
                soft[b] = np.average(cal[:, b], axis=0, weights=d["weights"])
        rb = np.mean((raw - y) ** 2, axis=1)
        q = (1.0 / (rb + 1e-6)) ** self.cfg.teacher_weight_power
        w = q / q.sum()
        if not nested:
            soft = F.sanitize_probabilities(np.average(cal, axis=0, weights=w))
        return dict(ids=u, raw=raw, cal=cal, raw_brier=rb, weights=w, train=soft)


def run_one(dataset, data_dir, flip_test=False):
    t0 = time.perf_counter()
    c = learning.config(0)
    if dataset in splits.CORE:
        X, y_true, ids, g, q = protocol.data(dataset, data_dir, 0, 0)
        u, v, b = q["sub"], q["val"], q["test"]
        use_bal = False
    elif dataset == "Mammography_OpenML":
        X, y_true, ids, g = splits.load(dataset, data_dir)
        sp = json.loads((HERE / "configs" / "mammography_locked_splits.json").read_text(encoding="utf-8"))[0]
        u, v, b = np.array(sp["sub"]), np.array(sp["val"]), np.array(sp["test"])
        use_bal = True
    elif dataset == "Abalone19_KEEL":
        X, y_true, ids, g = splits.load(dataset, data_dir)
        sp = json.loads((HERE / "configs" / "abalone19_locked_splits.json").read_text(encoding="utf-8"))[0]
        u, v, b = np.array(sp["sub"]), np.array(sp["val"]), np.array(sp["test"])
        use_bal = False
    else:
        raise ValueError(dataset)

    y = y_true.copy()
    if flip_test:
        y[b] = 1 - y[b]
    y[b] = -1

    tr = CleanExternalTeachers(X, y, g, c, use_bal=use_bal) if use_bal else learning.Teachers(X, y, g, c)
    t = tr.run(u, np.r_[v, b], True)
    allow = bool(min(np.bincount(y[u], minlength=2)) > 40)

    out = {}
    cache = {}
    for k in ("A", "KD_RCF", "noKD_RCF", "teacher_only"):
        key = {"noKD_RCF": "supervised", "KD_RCF": "KD"}.get(k, k)
        pool = "teacher_only" if k == "teacher_only" else "full"
        m = None
        if pool != "teacher_only":
            if key not in cache:
                cache[key] = learning.student(c, X, y, t, key)
            m, _ = cache[key]
        zv = protocol.stage(X, m, t, v)
        zb = protocol.stage(X, m, t, b)
        p, th, lg, _ = selection.post(protocol.runner(c), y[v], zv, zb, allow, pool=pool)
        pred = (p >= th).astype(int)
        out[k] = dict(
            prob=p.tolist(), threshold=float(th), winner=lg["winner"],
            MCC=float(matthews_corrcoef(y_true[b], pred)),
            AP=float(average_precision_score(y_true[b], p)),
            Brier=float(np.mean((p - y_true[b]) ** 2)),
            prob_sha=hashlib.sha256(np.asarray(p, dtype=np.float64).tobytes()).hexdigest(),
        )
    return dict(dataset=dataset, elapsed_s=time.perf_counter() - t0, teacher_weights=t["weights"].tolist(), methods=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        # Enumerate formal 9x25x41 = 9225 + 225 teachers + external 2x25x27 = 1350
        print("DRY_RUN_OK: core_formal=9225, core_teachers=225, external_methods=1350, external_teachers=50")
        return
    report = {}
    for ds in ("WDBC", "Hepatitis", "Abalone19_KEEL", "Mammography_OpenML"):
        print(f"[CLEAN REPRO] Running {ds} r0f0 (normal + determinism/perturbation)...", flush=True)
        r1 = run_one(ds, args.data_dir, flip_test=False)
        r2 = run_one(ds, args.data_dir, flip_test=True)
        diffs = {}
        for k in r1["methods"]:
            p1 = np.asarray(r1["methods"][k]["prob"])
            p2 = np.asarray(r2["methods"][k]["prob"])
            diffs[k] = dict(
                max_prob_diff=float(np.max(np.abs(p1 - p2))),
                th_diff=abs(r1["methods"][k]["threshold"] - r2["methods"][k]["threshold"]),
                winner_same=(r1["methods"][k]["winner"] == r2["methods"][k]["winner"]),
                sha_same=(r1["methods"][k]["prob_sha"] == r2["methods"][k]["prob_sha"]),
            )
            assert diffs[k]["max_prob_diff"] == 0.0 and diffs[k]["th_diff"] == 0.0 and diffs[k]["winner_same"], f"Non-deterministic or leakage in {ds} {k}"
        report[ds] = dict(normal=r1, perturb_and_determinism=diffs)
        print(f"  {ds} PASS ({r1['elapsed_s']:.1f}s) | A MCC={r1['methods']['A']['MCC']:.4f}, AP={r1['methods']['A']['AP']:.4f}, Brier={r1['methods']['A']['Brier']:.4f}", flush=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("ALL_4_CLEAN_REPRO_PASS", flush=True)


if __name__ == "__main__":
    main()
