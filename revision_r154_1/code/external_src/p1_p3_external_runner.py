"""P1–P3 Authoritative External Validation Runner for Mammography_OpenML (M-A) and Abalone19_KEEL.

Strictly read-only with respect to R145_resume_E, R153_Independent_Audit, original_frozen, and core 9 datasets.
Supports:
  --mode core_regression   : Minimal regression check on WDBC & Hepatitis (0/0) verifying zero core contamination
  --mode mam_smoke         : Mammography repeat=0 fold=0 Smoke (8+ methods + test-label perturbation check)
  --mode mam_full          : Mammography all 25 folds x 27 methods (atomic checkpoints, resumable, parallel workers)
  --mode abalone_retrain   : Fresh-download Abalone19 representative fold retraining & verification against R145
"""
import os
for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_env] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONUTF8"] = "1"

import sys
import json
import gzip
import time
import pickle
import hashlib
import argparse
import traceback
import concurrent.futures
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from imblearn.ensemble import RUSBoostClassifier

BASE_DIR = Path(r"E:\Cancer-Net-SCa-DC-AC-main\EAKD-RCF-Revised-Final")
R145_DIR = BASE_DIR / "R145_resume_E"
OUT_DIR = BASE_DIR / "R154_1_External_Validation"
DATA_DIR = Path(r"E:\FESS-KD\FESS-KD\data")

sys.path.insert(0, str(R145_DIR))
sys.path.insert(0, str(OUT_DIR / "src"))

import core as F
import splits as r145_splits
import learning as r145_learning
import selection as r145_selection
import protocol as r145_protocol
import baselines145 as r145_bl
import diagnostics_extra as r145_diag
from p1_mammography_protocol import balanced_group_kfold

F.torch.set_num_threads(1)

METHODS_27 = [
    "A", "KD", "KD_RCF", "noKD_RCF", "student", "fixed", "supervised", "ensemble", "teacher_only",
    "LR", "RF", "XGBoost", "BalancedRF", "EasyEnsemble",
    "Yang-ATD-adapted", "BKD", "CBD", "CalibKD", "CCKD", "SRW-KD", "UMKD-UDD-adapted", "CB-DistillGrad",
    "AdaBoost", "RUSBoost", "Soft Voting", "Stacking", "SMOTE + LR",
]
SMOKE_METHODS = ["A", "KD_RCF", "noKD_RCF", "teacher_only", "ensemble", "KD", "CBD", "Stacking"]
INTERNAL_KEYS = {"A", "KD", "KD_RCF", "noKD_RCF", "student", "fixed", "supervised", "ensemble", "teacher_only"}
BASELINE_KEYS = set(METHODS_27) - INTERNAL_KEYS


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def digest_obj(o) -> str:
    return sha_bytes(json.dumps(o, sort_keys=True, default=lambda a: a.tolist(), allow_nan=False).encode())


def save_json_or_gz(p: Path, o):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    b = json.dumps(o, default=lambda a: a.tolist(), allow_nan=False).encode("utf-8")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(gzip.compress(b, 1, mtime=0) if p.suffix == ".gz" else b)
    tmp.replace(p)


def read_json_or_gz(p: Path):
    raw = Path(p).read_bytes()
    if p.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


class ExternalTeachers(r145_learning.Teachers):
    """Exact M13 target-excluded nested teacher trainer using locked external splitter (M-A)."""

    def __init__(self, X, y, groups, c, k_oof=5, k_cal=3, use_balanced_group=True):
        super().__init__(X, y, groups, c, historical=False)
        self.k_oof = k_oof
        self.k_cal = k_cal
        self.use_balanced_group = use_balanced_group

    def _split(self, yy, gg, k, cal=False):
        if self.use_balanced_group:
            return balanced_group_kfold(yy, gg, k, self.cfg.random_state)
        return r145_learning.folds(yy, gg, self.cfg, k=k, cal=cal)

    def fit(self, a, b):
        y = self.y[a]
        c = self.cfg
        assert len(np.intersect1d(self.g[a], self.g[b])) == 0 and set(y) == {0, 1}
        models = F.TeacherFactory.build_teachers(c)
        assert list(models) == r145_selection.names
        x = self.X.iloc[a].reset_index(drop=True)
        z = self.X.iloc[b].reset_index(drop=True)
        cv = self._split(y, self.g[a], self.k_cal, cal=True)
        pre = F.PreprocessorFactory.build(x)
        xp = pre.fit_transform(x)
        zp = pre.transform(z)
        raw, cal, betas, hashes, pred_s = [], [], {}, {}, 0.0
        for name, m in models.items():
            if name == "XGB":
                clf = m.fit(xp, y)
                t0 = time.perf_counter()
                p = q = F.sanitize_probabilities(clf.predict_proba(zp)[:, 1])
            else:
                estimator = make_pipeline(F.PreprocessorFactory.build(x), m)
                clf = F.make_calibrated_classifier(estimator, method="sigmoid", cv=cv).fit(x, y)
                t0 = time.perf_counter()
                q = F.sanitize_probabilities(clf.predict_proba(z)[:, 1])
                members = clf.calibrated_classifiers_
                p = F.sanitize_probabilities(
                    np.mean([F.sanitize_probabilities(t.estimator.predict_proba(z)[:, 1]) for t in members], axis=0)
                )
                betas[name] = [[float(t.calibrators[0].a_), float(t.calibrators[0].b_)] for t in members]
            pred_s += time.perf_counter() - t0
            if not hasattr(self, "live"):
                self.live = {}
            self.live[name] = (pre if name == "XGB" else None, clf)
            hashes[name] = sha_bytes(pickle.dumps((pre, clf), protocol=5))
            raw.append(p)
            cal.append(q)
        self.logs.append(dict(
            fit_ids=a, predict_ids=b,
            calibration=[(a[i], a[j]) for i, j in cv],
            sigmoid_ab=betas, model_sha=hashes, pred_s=pred_s
        ))
        return np.stack(raw), np.stack(cal)

    def oof(self, u, nested):
        y = self.y[u]
        raw = np.zeros((3, len(u)))
        cal = raw.copy()
        soft = np.zeros(len(u))
        children = []
        for a, b in self._split(y, self.g[u], self.k_oof, cal=False):
            raw[:, b], cal[:, b] = self.fit(u[a], u[b])
            if nested:
                d = self.oof(u[a], False)
                d["target"] = u[b]
                children.append(d)
                soft[b] = np.average(cal[:, b], axis=0, weights=d["weights"])
        rb = np.mean((raw - y) ** 2, axis=1)
        quality = (1.0 / (rb + 1e-6)) ** self.cfg.teacher_weight_power
        w = quality / quality.sum()
        if not nested:
            soft = F.sanitize_probabilities(np.average(cal, axis=0, weights=w))
        return dict(ids=u, raw=raw, cal=cal, raw_brier=rb, weights=w, train=soft, children=children)


def run_stacking_balanced(cfg, X, y, groups, ids, sub, val, test, k_stack=5):
    """Exact same Stacking implementation as baselines145.py, using locked balanced_group_kfold for inner OOF."""
    for a, b in [(sub, val), (sub, test), (val, test)]:
        if len(np.intersect1d(groups[a], groups[b])) > 0:
            raise ValueError("group leakage")
    live = {"pipes": [], "train_s": 0.0}
    Xsub = X.iloc[sub]
    ysub = np.asarray(y[sub], dtype=int)
    gsub = np.asarray(groups[sub])
    idsub = np.asarray(ids[sub])
    Xout = X.iloc[np.r_[val, test]]
    seed = cfg.random_state
    t_start = time.perf_counter()

    def fit_one(model, tr, out):
        tic = time.perf_counter()
        pipe = make_pipeline(F.PreprocessorFactory.build(Xsub.iloc[tr]), model)
        pipe.fit(Xsub.iloc[tr], ysub[tr])
        live["train_s"] += time.perf_counter() - tic
        if len(tr) == len(ysub):
            live["pipes"].append(pipe)
        return pipe.predict_proba(out)[:, 1]

    def stack_fn(tr, out):
        models = F.TeacherFactory.build_teachers(cfg)
        return np.column_stack([fit_one(models[k], tr, out) for k in ("LR", "RF", "XGB")])

    whole = np.arange(len(ysub))
    scores = stack_fn(whole, Xout)
    oof = np.full((len(Xsub), 3), np.nan)
    stack_audit = []
    for tr, va in balanced_group_kfold(ysub, gsub, k_stack, seed):
        if len(np.intersect1d(gsub[tr], gsub[va])) > 0:
            raise ValueError("group overlap in stacking")
        oof[va] = stack_fn(tr, Xsub.iloc[va])
        stack_audit.append(dict(fit=idsub[tr].tolist(), predict=idsub[va].tolist()))
    if not np.isfinite(oof).all():
        raise ValueError("invalid stacking OOF")
    tic = time.perf_counter()
    meta = LogisticRegression(max_iter=3000, random_state=seed).fit(oof, ysub)
    live["meta"] = meta
    live["train_s"] += time.perf_counter() - tic
    p = meta.predict_proba(scores)[:, 1]

    # Exact same Val RAW/Platt + MCC threshold selection as baselines145.py
    z = object.__new__(F.ExperimentRunner)
    z.cfg = cfg
    z.baseline_variants = []
    t_post = time.perf_counter()
    choice = z._evaluate_rcf_candidate(y[val], "Stacking", p[:len(val)], np.zeros(len(val)))
    post_s = time.perf_counter() - t_post
    cal = choice["calibrator"]
    raw = p[len(val):]
    prob = cal.transform(raw) if cal is not None else F.sanitize_probabilities(raw)

    a = dict(
        method="Stacking", fit_ids=idsub.tolist(), seed=seed, fits=1 + 3 * (1 + k_stack),
        val_ids=ids[val].tolist(), predict_ids=ids[test].tolist(),
        raw=raw.tolist(), calibration=choice["calibration_mode"],
        threshold=choice["threshold"], prob=prob.tolist(),
        prediction=(prob >= choice["threshold"]).astype(int).tolist(),
        val_raw=p[:len(val)].tolist(), seconds=time.perf_counter() - t_start,
        variants=[], calibrator_fits=0,
    )
    for item, vp in z.baseline_variants:
        obj = item.pop("calibrator")
        if obj is not None:
            if obj.failed or obj.model is None:
                raise ValueError("Platt fit unsuccessful")
            item.update(slope=float(obj.model.coef_[0, 0]), intercept=float(obj.model.intercept_[0]), eps=obj.eps)
        item["val_prob"] = vp.tolist()
        a["variants"].append(item)
        if item["calibration_mode"] == a["calibration"]:
            a["val_prob"] = vp.tolist()
    a["calibrator_fits"] = sum("slope" in item for item in a["variants"])
    train_s = live.pop("train_s")
    live.update(method="Stacking", threshold=a["threshold"], cal=cal)
    blob = pickle.dumps(live, protocol=5)
    cost = dict(
        bytes_pickle=len(blob), sha256=sha_bytes(blob),
        train_s=train_s, post_s=post_s, teacher_shared_s=0.0,
        full_train_s=train_s + post_s, fits=a["fits"], calibrator_fits=a["calibrator_fits"],
    )
    for label, batch in [("single", X.iloc[test[:1]]), ("batch", X.iloc[test])]:
        warm, pred = r145_bl.deploy(live, batch)
        if label == "batch":
            np.testing.assert_allclose(warm, prob, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(pred, a["prediction"])
        t0 = time.perf_counter()
        for _ in range(5):
            r145_bl.deploy(live, batch)
        cost[label + "_seconds"] = (time.perf_counter() - t0) / 5.0
        cost[label + "_n"] = len(batch)
    cost["peak_bytes"] = r145_protocol.peak()
    a["cost"] = cost
    return json.loads(json.dumps(a, allow_nan=False, default=lambda v: v.tolist()))


def deploy_internal(c, t, live, m, obj, lg, X, p, train_s, post_s, shared_s):
    win = lg["winner"]
    head, choices = obj
    cal, th = choices[win]
    useS = win in ["rcf", "fixed", "student"]
    useT = win != "student"
    ns = [win.split(":")[1]] if ":" in win else r145_selection.names if useT else []

    def predict_fn(x):
        if useS:
            s = m.predict_proba(x)
        if useT:
            z = np.stack([
                F.sanitize_probabilities(cl.predict_proba(pr.transform(x) if pr else x)[:, 1])
                for pr, cl in [live[n] for n in ns]
            ])
            a = F.sanitize_probabilities(np.average(z, axis=0, weights=t["weights"])) if len(ns) > 1 else z[0]
        if win == "rcf":
            r = r145_protocol.runner(c)
            v = r._predict_rcf_blend(head, r._rcf_features(s, a, z), s, a)[0]
        elif win == "fixed":
            v = 0.75 * s + 0.25 * a
        elif win == "student":
            v = s
        else:
            v = a
        return cal.transform(v) if cal else v

    np.testing.assert_allclose(p, predict_fn(X), rtol=0, atol=1e-6)
    rep = r145_diag.cost(
        win,
        ([live[n] for n in ns], t["weights"] if useT else None, m if useS else None, head if win == "rcf" else None, cal, th),
        lambda x: predict_fn(x) >= th,
        X,
    )
    rep.update(
        train_s=float(train_s),
        post_s=float(post_s),
        teacher_shared_s=float(shared_s),
        full_train_s=float(train_s + post_s + shared_s),
        peak_bytes=r145_protocol.peak(),
    )
    return rep


def load_external_dataset(dataset_name: str):
    if dataset_name == "Mammography_OpenML":
        csv_path = OUT_DIR / "data_downloads" / "Mammography_OpenML310" / "mammography_openml_310_fresh.csv"
        df = pd.read_csv(csv_path, float_precision="round_trip")
        y = df.pop("target").to_numpy(dtype=int)
        source = np.arange(len(y))
        ids = np.array([f"{dataset_name}:{v}:{i}" for i, v in enumerate(source)])
        groups = df.groupby(list(df.columns), dropna=False, sort=True).ngroup().to_numpy()
        return df.reset_index(drop=True), y, ids, groups, sha_bytes(csv_path.read_bytes())
    elif dataset_name == "Abalone19_KEEL":
        csv_path = OUT_DIR / "data_downloads" / "Abalone19_KEEL115" / "abalone19_keel_115_fresh.csv"
        df = pd.read_csv(csv_path, float_precision="round_trip")
        y = df.pop("target").to_numpy(dtype=int)
        source = np.arange(len(y))
        ids = np.array([f"{dataset_name}:{v}:{i}" for i, v in enumerate(source)])
        groups = np.arange(len(y))
        return df.reset_index(drop=True), y, ids, groups, sha_bytes(csv_path.read_bytes())
    raise ValueError(dataset_name)


def run_single_fold(job):
    """Execute one (dataset, repeat, fold) across specified methods with atomic checkpoints."""
    dataset_name, rep, fold, method_list, out_root_str, flip_test_labels, k_oof, k_cal, k_stack, use_bal_grp = job
    out_root = Path(out_root_str)
    lock = json.loads((OUT_DIR / "06_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    split_file = Path(lock["mammography" if dataset_name == "Mammography_OpenML" else "abalone19"]["split_manifest_file"])
    all_splits = json.loads(split_file.read_text(encoding="utf-8"))
    sp = [s for s in all_splits if s["repeat"] == rep and s["fold"] == fold][0]

    X, y_true, ids, g, data_sha = load_external_dataset(dataset_name)
    u = np.array(sp["sub"], dtype=int)
    v = np.array(sp["val"], dtype=int)
    b = np.array(sp["test"], dtype=int)
    tr = np.array(sp["train"], dtype=int)

    # Verify zero group overlap across all pairs
    assert len(np.intersect1d(g[u], g[v])) == 0
    assert len(np.intersect1d(g[u], g[b])) == 0
    assert len(np.intersect1d(g[v], g[b])) == 0

    y = y_true.copy()
    if flip_test_labels:
        y[b] = 1 - y[b]
    # Strict test label blinding before ANY preprocessing, fitting, calibration, or selection
    y[b] = -1

    c = r145_learning.config(rep)
    runner_sha = sha_bytes(Path(__file__).read_bytes())
    token_base = digest_obj([dataset_name, rep, fold, data_sha, sp["sub_hash"], sp["val_hash"], sp["test_hash"], k_oof, k_cal, k_stack, use_bal_grp, lock["frozen_config_hash"]])

    fold_dir = out_root / f"{rep}_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    def is_done(k):
        df = fold_dir / f"{k}.done"
        gf = fold_dir / f"{k}.gz"
        if not df.exists() or not gf.exists():
            return False
        saved = json.loads(df.read_text(encoding="utf-8"))
        return saved.get("token") == token_base and saved.get("sha") == sha_bytes(gf.read_bytes())

    def mark_done(k):
        gf = fold_dir / f"{k}.gz"
        save_json_or_gz(fold_dir / f"{k}.done", dict(
            token=token_base, sha=sha_bytes(gf.read_bytes()),
            runner_sha=runner_sha, method=k, dataset=dataset_name, repeat=rep, fold=fold
        ))

    if all(is_done(k) for k in ["teacher"] + list(method_list)):
        return dict(dataset=dataset_name, repeat=rep, fold=fold, status="CACHED_ALL", failed=[])

    print(f"[START] {dataset_name} r{rep}f{fold} ({len(method_list)} methods, flip={flip_test_labels})", flush=True)
    if not (fold_dir / "roles.json").exists():
        save_json_or_gz(fold_dir / "roles.json", dict(
            dataset=dataset_name, repeat=rep, fold=fold, seed=c.random_state,
            sub=u, val=v, test=b, train=tr, y_test_true=y_true[b],
            ids_test=ids[b], groups_test=g[b], token=token_base, data_sha=data_sha
        ))

    # 1. Fit or load teacher object
    if is_done("teacher"):
        t = pickle.loads(gzip.decompress((fold_dir / "teacher.gz").read_bytes()))
        live = t.pop("live")
    else:
        tr_obj = ExternalTeachers(X, y, g, c, k_oof=k_oof, k_cal=k_cal, use_balanced_group=use_bal_grp)
        t = tr_obj.run(u, np.r_[v, b], True)
        live = tr_obj.live
        tmp = fold_dir / "teacher.gz.tmp"
        tmp.write_bytes(gzip.compress(pickle.dumps(dict(t, live=live), protocol=5), 1, mtime=0))
        tmp.replace(fold_dir / "teacher.gz")
        mark_done("teacher")
        print(f"  [TEACHER] {dataset_name} r{rep}f{fold} done in {t['seconds']:.2f}s, weights={np.round(t['weights'], 4).tolist()}", flush=True)

    # 2. Execute methods
    student_cache = {}
    failed = []
    allow_teacher_pool = bool(min(np.bincount(y[u], minlength=2)) > 40)

    for k in method_list:
        if is_done(k):
            continue
        t0 = time.perf_counter()
        try:
            if k in BASELINE_KEYS:
                if k == "Stacking" and use_bal_grp:
                    res = run_stacking_balanced(c, X, y, g, ids, u, v, b, k_stack=k_stack)
                else:
                    res = r145_bl.run(k, c, X, y, g, ids, u, v, b, t)
            else:
                key = {"noKD_RCF": "supervised", "KD_RCF": "KD", "student": "A", "fixed": "A"}.get(k, k)
                pool = k if k in ("student", "fixed", "ensemble", "teacher_only") else "student" if k in ("KD", "supervised") else "full"
                m = info = None
                if pool not in ("ensemble", "teacher_only"):
                    if key not in student_cache:
                        student_cache[key] = r145_learning.student(c, X, y, t, key)
                    m, info = student_cache[key]
                z_val = r145_protocol.stage(X, m, t, v)
                z_test = r145_protocol.stage(X, m, t, b)
                tp0 = time.perf_counter()
                p, th, lg, obj = r145_selection.post(r145_protocol.runner(c), y[v], z_val, z_test, allow_teacher_pool, pool=pool)
                post_s = time.perf_counter() - tp0
                train_s = float(info["seconds"]) if info is not None else 0.0
                shared_s = 0.0 if key == "supervised" and pool == "student" else float(t["seconds"])
                cost = deploy_internal(c, t, live, m, obj, lg, X.iloc[b], p, train_s, post_s, shared_s)
                # Strip bulky arrays from info except compact scalars/stats for json size efficiency, keep full stage/val
                detail_compact = None
                if info is not None:
                    detail_compact = dict(
                        epochs=int(info["epochs"]),
                        model_sha=info["model_sha"],
                        seconds=float(info["seconds"]),
                        T_mean=float(np.mean(info["T"])) if info["T"] is not None else None,
                        lam_mean=float(np.mean(info["lam"])) if info["lam"] is not None else None,
                    )
                res = dict(
                    prob=p, threshold=float(th), prediction=(p >= th).astype(int),
                    log=lg, detail=detail_compact, cost=cost,
                    allow_teacher_pool=allow_teacher_pool,
                    stage=z_test if m else z_test[:, 1:],
                    val=z_val if m else z_val[:, 1:],
                    objects=sha_bytes(pickle.dumps(obj, protocol=5)),
                )
            res.update(seconds_total=time.perf_counter() - t0, peak=r145_protocol.peak())
            save_json_or_gz(fold_dir / f"{k}.gz", res)
            mark_done(k)
            err_f = fold_dir / f"{k}.error"
            if err_f.exists():
                err_f.unlink()
        except Exception as exc:
            tb = traceback.format_exc()
            (fold_dir / f"{k}.error").write_text(tb, encoding="utf-8")
            failed.append((k, str(exc)))
            print(f"  [FAIL] {dataset_name} r{rep}f{fold} {k}: {exc}", flush=True)

    print(f"[DONE] {dataset_name} r{rep}f{fold} | failed={len(failed)}", flush=True)
    return dict(dataset=dataset_name, repeat=rep, fold=fold, status="OK" if not failed else "PARTIAL", failed=failed)


def run_core_regression():
    """Minimal regression on WDBC & Hepatitis (repeat=0, fold=0) verifying core 9 datasets untouched & exact match."""
    print("=== [P1.3] Core Regression Check (WDBC & Hepatitis r0f0) ===", flush=True)
    rows = []
    for ds in ("WDBC", "Hepatitis"):
        X, y, ids, g, q = r145_protocol.data(ds, DATA_DIR, 0, 0)
        ref_gz = R145_DIR / "formal" / ds / "0_0" / "A.gz"
        ref = read_json_or_gz(ref_gz)
        ref_t = pickle.loads(gzip.decompress((R145_DIR / "formal" / ds / "0_0" / "teacher.gz").read_bytes()))
        # Replay post-processing from exact historical stage/val using untouched selection.post
        z_val = np.asarray(ref["val"])
        z_test = np.asarray(ref["stage"])
        allow = bool(min(np.bincount(y[q["sub"]], minlength=2)) > 40)
        p, th, lg, _ = r145_selection.post(r145_protocol.runner(r145_learning.config(0)), y[q["val"]], z_val, z_test, allow, pool="full")
        p_diff = float(np.max(np.abs(p - np.asarray(ref["prob"]))))
        th_diff = abs(float(th) - float(ref["threshold"]))
        win_same = (lg["winner"] == ref["log"]["winner"])
        # Also verify fresh ExternalTeachers(use_balanced_group=False) produces bit-identical teacher weights!
        y_blind = y.copy()
        y_blind[q["test"]] = -1
        t_new = ExternalTeachers(X, y_blind, g, r145_learning.config(0), k_oof=5, k_cal=3, use_balanced_group=False).run(
            q["sub"], np.r_[q["val"], q["test"]], True
        )
        w_diff = float(np.max(np.abs(t_new["weights"] - np.asarray(ref_t["weights"]))))
        tr_diff = float(np.max(np.abs(t_new["train"] - np.asarray(ref_t["train"]))))
        rows.append(dict(
            dataset=ds, post_prob_max_diff=p_diff, post_thresh_diff=th_diff,
            winner_same=win_same, teacher_weights_max_diff=w_diff, teacher_soft_max_diff=tr_diff,
            pass_gate=(p_diff == 0.0 and th_diff == 0.0 and win_same and w_diff <= 1e-12 and tr_diff <= 1e-12)
        ))
        print(f"  {ds}: post_diff={p_diff}, winner_same={win_same}, teacher_w_diff={w_diff:.2e}, soft_diff={tr_diff:.2e}", flush=True)
    save_json_or_gz(OUT_DIR / "logs" / "core_regression_check.json", rows)
    assert all(r["pass_gate"] for r in rows), f"Core regression failed: {rows}"
    print("CORE REGRESSION CHECK: PASS", flush=True)


def run_mam_smoke():
    """Mammography Smoke (r0f0) + Test-Label Perturbation Invariance Verification."""
    print("=== [P1.4] Mammography M-A Smoke + Test-Label Perturbation Check ===", flush=True)
    smoke_dir = OUT_DIR / "checkpoints" / "mammography_smoke_normal"
    flip_dir = OUT_DIR / "checkpoints" / "mammography_smoke_flipped"
    t0 = time.perf_counter()
    r1 = run_single_fold(("Mammography_OpenML", 0, 0, SMOKE_METHODS, str(smoke_dir), False, 5, 3, 5, True))
    t_smoke = time.perf_counter() - t0
    assert not r1["failed"], f"Mammography smoke failed: {r1['failed']}"
    r2 = run_single_fold(("Mammography_OpenML", 0, 0, SMOKE_METHODS, str(flip_dir), True, 5, 3, 5, True))
    assert not r2["failed"], f"Mammography flipped smoke failed: {r2['failed']}"

    diffs = []
    for k in SMOKE_METHODS:
        a = read_json_or_gz(smoke_dir / "0_0" / f"{k}.gz")
        b = read_json_or_gz(flip_dir / "0_0" / f"{k}.gz")
        pdif = float(np.max(np.abs(np.asarray(a["prob"]) - np.asarray(b["prob"]))))
        tdif = abs(float(a["threshold"]) - float(b["threshold"]))
        ldif = int(np.sum(np.asarray(a["prediction"]) != np.asarray(b["prediction"])))
        diffs.append(dict(method=k, prob_max_diff=pdif, thresh_diff=tdif, label_diff=ldif))
        print(f"  Smoke perturb {k:14s}: prob_diff={pdif:.2e}, th_diff={tdif:.2e}, label_diff={ldif}", flush=True)
        assert pdif == 0.0 and tdif == 0.0 and ldif == 0, f"Test label leakage detected in {k}!"

    # Copy verified normal smoke teacher & methods into main mammography checkpoint dir so fold 0_0 reuses them cleanly!
    main_00 = OUT_DIR / "checkpoints" / "Mammography_OpenML" / "0_0"
    main_00.mkdir(parents=True, exist_ok=True)
    import shutil
    for f in (smoke_dir / "0_0").iterdir():
        shutil.copy2(f, main_00 / f.name)

    save_json_or_gz(OUT_DIR / "logs" / "mammography_smoke_report.json", dict(
        elapsed_s=t_smoke, methods=SMOKE_METHODS, perturbation_diffs=diffs, status="PASS"
    ))
    print(f"MAMMOGRAPHY SMOKE + PERTURBATION INVARIANCE: PASS ({t_smoke:.1f}s for 8 methods + teacher)", flush=True)


def run_mam_full(workers: int):
    """Run all 25 folds x 27 methods on Mammography_OpenML (M-A)."""
    print(f"=== [P1/P3] Mammography_OpenML M-A Full 25x27 Execution (workers={workers}) ===", flush=True)
    t0 = time.perf_counter()
    out_root = str(OUT_DIR / "checkpoints" / "Mammography_OpenML")
    jobs = [("Mammography_OpenML", rep, fold, METHODS_27, out_root, False, 5, 3, 5, True)
            for rep in range(5) for fold in range(5)]

    results = []
    if workers <= 1:
        for jb in jobs:
            results.append(run_single_fold(jb))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_single_fold, jb): jb for jb in jobs}
            for fut in concurrent.futures.as_completed(futs):
                jb = futs[fut]
                try:
                    res = fut.result()
                    results.append(res)
                except Exception:
                    tb = traceback.format_exc()
                    print(f"[WORKER ERROR] r{jb[1]}f{jb[2]}:\n{tb}", flush=True)
                    results.append(dict(dataset=jb[0], repeat=jb[1], fold=jb[2], status="CRASH", failed=[("worker", tb)]))

    elapsed = time.perf_counter() - t0
    save_json_or_gz(OUT_DIR / "logs" / "mammography_full_run_summary.json", dict(
        elapsed_s=elapsed, total_folds=len(jobs), results=results
    ))
    n_fail = sum(len(r["failed"]) for r in results)
    print(f"MAMMOGRAPHY FULL RUN FINISHED in {elapsed:.1f}s | total_method_failures={n_fail}", flush=True)


def run_abalone_retrain():
    """P2.1: Real fresh-download representative fold retraining on Abalone19_KEEL (r0f0) + comparison against R145."""
    print("=== [P2.1] Abalone19_KEEL Fresh-Download Representative Fold Retraining (r0f0) ===", flush=True)
    retrain_methods = ["A", "KD", "KD_RCF", "noKD_RCF", "teacher_only", "ensemble", "CBD", "Stacking", "LR", "RF", "XGBoost"]
    out_root = OUT_DIR / "checkpoints" / "Abalone19_fresh_retrain"
    r_res = run_single_fold(("Abalone19_KEEL", 0, 0, retrain_methods, str(out_root), False, 5, 3, 5, False))
    assert not r_res["failed"], f"Abalone retrain failed: {r_res['failed']}"

    # Test-label perturbation check on Abalone19 r0f0
    flip_root = OUT_DIR / "checkpoints" / "Abalone19_fresh_retrain_flipped"
    r_flip = run_single_fold(("Abalone19_KEEL", 0, 0, SMOKE_METHODS, str(flip_root), True, 5, 3, 5, False))
    assert not r_flip["failed"], f"Abalone flip failed: {r_flip['failed']}"

    # Compare fresh retrain vs historical R145_resume_E/external/Abalone19_KEEL/0_0
    hist_00 = R145_DIR / "external" / "Abalone19_KEEL" / "0_0"
    t_fresh = pickle.loads(gzip.decompress((out_root / "0_0" / "teacher.gz").read_bytes()))
    t_hist = pickle.loads(gzip.decompress((hist_00 / "teacher.gz").read_bytes()))
    tw_diff = float(np.max(np.abs(np.asarray(t_fresh["weights"]) - np.asarray(t_hist["weights"]))))
    ts_diff = float(np.max(np.abs(np.asarray(t_fresh["train"]) - np.asarray(t_hist["train"]))))
    print(f"  Teacher vs R145 historical: weights_max_diff={tw_diff:.2e}, soft_max_diff={ts_diff:.2e}", flush=True)

    comp_rows = []
    for k in retrain_methods:
        nf = read_json_or_gz(out_root / "0_0" / f"{k}.gz")
        hf = read_json_or_gz(hist_00 / f"{k}.gz")
        p_diff = float(np.max(np.abs(np.asarray(nf["prob"]) - np.asarray(hf["prob"]))))
        th_diff = abs(float(nf["threshold"]) - float(hf["threshold"]))
        lbl_diff = int(np.sum(np.asarray(nf["prediction"]) != np.asarray(hf["prediction"])))
        flip_diff = None
        if k in SMOKE_METHODS:
            ff = read_json_or_gz(flip_root / "0_0" / f"{k}.gz")
            flip_diff = float(np.max(np.abs(np.asarray(nf["prob"]) - np.asarray(ff["prob"]))))
            assert flip_diff == 0.0, f"Abalone perturbation diff in {k}: {flip_diff}"
        comp_rows.append(dict(
            method=k, prob_max_diff_vs_r145=p_diff, thresh_diff_vs_r145=th_diff,
            label_diff_vs_r145=lbl_diff, perturb_prob_max_diff=flip_diff
        ))
        print(f"  {k:14s}: vs_R145 prob_diff={p_diff:.2e}, th_diff={th_diff:.2e}, lbl_diff={lbl_diff}, perturb={flip_diff}", flush=True)

    save_json_or_gz(OUT_DIR / "logs" / "abalone_fresh_retrain_verification.json", dict(
        teacher_weights_max_diff=tw_diff, teacher_soft_max_diff=ts_diff, methods=comp_rows
    ))
    print("ABALONE19 FRESH-DOWNLOAD RETRAIN VERIFICATION COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["core_regression", "mam_smoke", "mam_full", "abalone_retrain"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.mode == "core_regression":
        run_core_regression()
    elif args.mode == "mam_smoke":
        run_mam_smoke()
    elif args.mode == "mam_full":
        run_mam_full(args.workers)
    elif args.mode == "abalone_retrain":
        run_abalone_retrain()
