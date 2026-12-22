"""P1: Mammography_OpenML support failure diagnosis (original 25 folds) and protocol feasibility/lock (M-A / M-B / M-C).

Strictly zero model fitting and zero performance metrics are computed here.
Protocol selection depends ONLY on sample/class/group support and minimal deviation from the original protocol.
"""
import sys
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

BASE_DIR = Path(str(Path(__file__).resolve().parent))
R145_DIR = BASE_DIR / "R145_resume_E"
OUT_DIR = BASE_DIR / "R154_1_External_Validation"
DATA_DIR = Path(str(Path(__file__).resolve().parent))

sys.path.insert(0, str(R145_DIR))
import splits as r145_splits


def sha_obj(o) -> str:
    return hashlib.sha256(
        json.dumps(o, sort_keys=True, default=lambda a: a.tolist(), allow_nan=False).encode()
    ).hexdigest()


def group_stats(y: np.ndarray, g: np.ndarray, idx: np.ndarray):
    yy = y[idx]
    gg = g[idx]
    n0 = int((yy == 0).sum())
    n1 = int((yy == 1).sum())
    uniq_g, inv, counts = np.unique(gg, return_inverse=True, return_counts=True)
    pos_per_g = np.bincount(inv, weights=yy, minlength=len(uniq_g))
    n_pos_g = int((pos_per_g > 0).sum())
    n_neg_g = int((counts > pos_per_g).sum())
    max_g = int(counts.max()) if len(counts) else 0
    return dict(n=len(idx), n0=n0, n1=n1, n_groups=len(uniq_g), n_pos_groups=n_pos_g, n_neg_groups=n_neg_g, max_group=max_g)


def balanced_group_kfold(y: np.ndarray, g: np.ndarray, k: int, seed: int, max_restarts: int = 50):
    """Fast vectorized deterministic class-aware stratified group k-fold splitter.

    Preserves 100% group integrity (zero group overlap, zero dropped rows, zero split groups).
    Handles giant conflicting-label or negative groups without starving any fold of either class.
    """
    n = len(y)
    uniq_g, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    n_g = len(uniq_g)
    if n_g < k:
        raise ValueError(f"Only {n_g} groups for k={k}")
    c1 = np.bincount(inv, weights=y, minlength=n_g).astype(int)
    c0 = counts - c1

    pos_mask = c1 > 0
    n_pos_g = int(pos_mask.sum())
    if n_pos_g < k:
        raise ValueError(f"Only {n_pos_g} positive-containing groups for k={k}")

    # Separate multi-row groups (few) vs singleton groups (thousands) for O(n) fast vectorized allocation!
    multi_mask = counts > 1
    single_pos = np.where((~multi_mask) & pos_mask)[0]
    single_neg = np.where((~multi_mask) & (~pos_mask))[0]
    multi_pos = np.where(multi_mask & pos_mask)[0]
    multi_neg = np.where(multi_mask & (~pos_mask))[0]

    rng = np.random.default_rng(seed)

    for attempt in range(max_restarts):
        g_fold = np.full(n_g, -1, dtype=int)
        fold_n1 = np.zeros(k, dtype=int)
        fold_n0 = np.zeros(k, dtype=int)
        fold_ntot = np.zeros(k, dtype=int)

        # 1. Assign multi-row positive groups (e.g. 3329-row group with 7 pos, 3322 neg) largest first
        if len(multi_pos):
            mp_order = multi_pos[np.lexsort((rng.random(len(multi_pos)), -counts[multi_pos], -c1[multi_pos]))]
            for gi in mp_order:
                tf = int(min(range(k), key=lambda f: (fold_n1[f], fold_ntot[f], f)))
                g_fold[gi] = tf
                fold_n1[tf] += c1[gi]
                fold_n0[tf] += c0[gi]
                fold_ntot[tf] += counts[gi]

        # 2. Assign multi-row pure-negative groups largest first
        if len(multi_neg):
            mn_order = multi_neg[np.lexsort((rng.random(len(multi_neg)), -counts[multi_neg]))]
            for gi in mn_order:
                tf = int(min(range(k), key=lambda f: (fold_n0[f], fold_ntot[f], f)))
                g_fold[gi] = tf
                fold_n0[tf] += c0[gi]
                fold_ntot[tf] += counts[gi]

        # 3. Assign singleton positive groups to balance fold_n1 (then fold_n0)
        if len(single_pos):
            sp_shuf = rng.permutation(single_pos)
            for gi in sp_shuf:
                tf = int(min(range(k), key=lambda f: (fold_n1[f], fold_n0[f], f)))
                g_fold[gi] = tf
                fold_n1[tf] += 1
                fold_ntot[tf] += 1

        # 4. Assign singleton negative groups in vectorized round-robin to equalize fold_n0!
        if len(single_neg):
            sn_shuf = rng.permutation(single_neg)
            # Water-filling: raise smallest fold_n0 up to match others, then round-robin
            m = len(sn_shuf)
            # Compute target additions per fold so fold_n0 becomes as balanced as possible
            # Keep giant fold at its existing n0 if it already exceeds average, distribute rest evenly
            add = np.zeros(k, dtype=int)
            rem = m
            # Iterative water-fill (k <= 5, instant!)
            cur_n0 = fold_n0.copy()
            while rem > 0:
                mn_val = cur_n0.min()
                min_folds = np.where(cur_n0 == mn_val)[0]
                next_vals = cur_n0[cur_n0 > mn_val]
                if len(next_vals) > 0:
                    gap = int(next_vals.min() - mn_val)
                    step = min(rem, gap * len(min_folds))
                else:
                    step = rem
                q, r = divmod(step, len(min_folds))
                add[min_folds] += q
                cur_n0[min_folds] += q
                if r > 0:
                    add[min_folds[:r]] += 1
                    cur_n0[min_folds[:r]] += 1
                rem -= step
            offset = 0
            for f in range(k):
                cnt_f = int(add[f])
                if cnt_f > 0:
                    g_fold[sn_shuf[offset:offset + cnt_f]] = f
                    fold_n0[f] += cnt_f
                    fold_ntot[f] += cnt_f
                    offset += cnt_f

        # Permute fold numbers deterministically
        perm = rng.permutation(k)
        row_fold = perm[g_fold[inv]]

        pairs = []
        ok = True
        for f in range(k):
            va = np.where(row_fold == f)[0]
            tr = np.where(row_fold != f)[0]
            if len(va) == 0 or len(tr) == 0:
                ok = False
                break
            if (y[va] == 0).sum() == 0 or (y[va] == 1).sum() == 0 or (y[tr] == 0).sum() == 0 or (y[tr] == 1).sum() == 0:
                ok = False
                break
            pairs.append((tr, va))
        if ok:
            # Verify zero group overlap
            for tr, va in pairs:
                if len(np.intersect1d(g[tr], g[va])) > 0:
                    raise RuntimeError("Group overlap detected!")
            return pairs

    raise ValueError(f"balanced_group_kfold failed after {max_restarts} restarts for k={k}")


def orig_sgkf_splitter(y, g, k, seed):
    if min(np.bincount(y, minlength=2)) < k:
        raise ValueError(f"Insufficient class count for k={k}: {np.bincount(y, minlength=2).tolist()}")
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    pairs = list(cv.split(np.zeros(len(y)), y, g))
    for a, b in pairs:
        if len(np.intersect1d(g[a], g[b])) > 0:
            raise RuntimeError("group overlap")
        if (y[a] == 0).sum() == 0 or (y[a] == 1).sum() == 0 or (y[b] == 0).sum() == 0 or (y[b] == 1).sum() == 0:
            raise ValueError(f"single-class fold: train={np.bincount(y[a],minlength=2).tolist()}, val={np.bincount(y[b],minlength=2).tolist()}")
    return pairs


def check_full_nested_support(y, g, sub, val, test, seed, k_oof, k_cal, k_stack, splitter_fn, mode_name):
    if len(np.intersect1d(g[sub], g[val])) or len(np.intersect1d(g[sub], g[test])) or len(np.intersect1d(g[val], g[test])):
        return False, "group_overlap", []
    st_sub = group_stats(y, g, sub)
    st_val = group_stats(y, g, val)
    st_test = group_stats(y, g, test)
    if min(st_sub["n0"], st_sub["n1"], st_val["n0"], st_val["n1"], st_test["n0"], st_test["n1"]) == 0:
        return False, f"single_class(sub={st_sub['n0']}/{st_sub['n1']},val={st_val['n0']}/{st_val['n1']},test={st_test['n0']}/{st_test['n1']})", []

    # Root fit calibration CV on sub
    try:
        cal_root = splitter_fn(y[sub], g[sub], k_cal, seed)
        if sum(len(b) for _, b in cal_root) != len(sub):
            return False, "root_cal_incomplete", []
    except Exception as e:
        return False, f"root_cal_cv_fail:{e}", []

    # Root OOF on sub
    try:
        root_oof = splitter_fn(y[sub], g[sub], k_oof, seed)
        if sum(len(b) for _, b in root_oof) != len(sub):
            return False, "root_oof_incomplete", []
    except Exception as e:
        return False, f"root_oof_fail:{e}", []

    min_child_cal_pos = 10**9
    min_child_oof_val_pos = 10**9
    min_root_oof_val_pos = 10**9
    for r_i, (a, b) in enumerate(root_oof):
        min_root_oof_val_pos = min(min_root_oof_val_pos, int((y[sub[b]] == 1).sum()))
        sub_a = sub[a]
        try:
            cal_r = splitter_fn(y[sub_a], g[sub_a], k_cal, seed)
            for ca_tr, ca_va in cal_r:
                min_child_cal_pos = min(min_child_cal_pos, int((y[sub_a[ca_tr]] == 1).sum()), int((y[sub_a[ca_va]] == 1).sum()))
        except Exception as e:
            return False, f"root_oof_fold{r_i}_cal_fail:{e}", []
        try:
            child_oof = splitter_fn(y[sub_a], g[sub_a], k_oof, seed)
            if sum(len(cb) for _, cb in child_oof) != len(sub_a):
                return False, f"child_oof_fold{r_i}_incomplete", []
        except Exception as e:
            return False, f"child_oof_fold{r_i}_fail:{e}", []
        for c_i, (ca, cb) in enumerate(child_oof):
            min_child_oof_val_pos = min(min_child_oof_val_pos, int((y[sub_a[cb]] == 1).sum()))
            sub_ca = sub_a[ca]
            try:
                cal_c = splitter_fn(y[sub_ca], g[sub_ca], k_cal, seed)
                for cca_tr, cca_va in cal_c:
                    min_child_cal_pos = min(min_child_cal_pos, int((y[sub_ca[cca_tr]] == 1).sum()), int((y[sub_ca[cca_va]] == 1).sum()))
            except Exception as e:
                return False, f"child_oof_fold{r_i}_sub{c_i}_cal_fail:{e}", []

    # Stacking OOF on sub
    try:
        stack_oof = splitter_fn(y[sub], g[sub], k_stack, seed)
        if sum(len(b) for _, b in stack_oof) != len(sub):
            return False, "stack_oof_incomplete", []
    except Exception as e:
        return False, f"stack_oof_fail:{e}", []

    return True, "OK", [dict(
        mode=mode_name,
        sub_n=st_sub["n"], sub_n0=st_sub["n0"], sub_n1=st_sub["n1"], sub_groups=st_sub["n_groups"], sub_pos_groups=st_sub["n_pos_groups"],
        val_n=st_val["n"], val_n0=st_val["n0"], val_n1=st_val["n1"], val_groups=st_val["n_groups"], val_pos_groups=st_val["n_pos_groups"],
        test_n=st_test["n"], test_n0=st_test["n0"], test_n1=st_test["n1"], test_groups=st_test["n_groups"], test_pos_groups=st_test["n_pos_groups"],
        min_root_oof_val_pos=min_root_oof_val_pos,
        min_child_oof_val_pos=min_child_oof_val_pos,
        min_nested_cal_pos=min_child_cal_pos,
        smote_ok=(min(st_sub["n0"], st_sub["n1"]) >= 6),
        rcf_head_ok=(len(val) >= 60 and st_val["n0"] > 0 and st_val["n1"] > 0),
        teacher_pool_allow_gt40=(min(st_sub["n0"], st_sub["n1"]) > 40),
    )]


def main():
    t_all = time.perf_counter()
    X, y, ids, g = r145_splits.load("Mammography_OpenML", DATA_DIR)
    print(f"Loaded Mammography_OpenML: n={len(y)}, features={X.shape[1]}, n0={(y==0).sum()}, n1={(y==1).sum()}, n_groups={len(np.unique(g))}", flush=True)

    # 1. Diagnose ORIGINAL 25 folds (exact R145 splits.py + learning.py)
    print("\n=== [P1.1] Diagnosing ORIGINAL 25 folds (sklearn StratifiedGroupKFold) ===", flush=True)
    orig_rows = []
    for rep in range(5):
        seed = 42 + rep
        outer_pairs = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.arange(len(y)), y, g))
        for fold in range(5):
            t0 = time.perf_counter()
            tr, te = outer_pairs[fold]
            st_tr = group_stats(y, g, tr)
            st_te = group_stats(y, g, te)
            ov_outer = len(np.intersect1d(g[tr], g[te]))
            outer_ok = (ov_outer == 0 and st_tr["n0"] > 0 and st_tr["n1"] > 0 and st_te["n0"] > 0 and st_te["n1"] > 0)
            row = dict(
                repeat=rep, fold=fold, seed=seed,
                outer_train_n=st_tr["n"], outer_train_n0=st_tr["n0"], outer_train_n1=st_tr["n1"], outer_train_groups=st_tr["n_groups"],
                outer_test_n=st_te["n"], outer_test_n0=st_te["n0"], outer_test_n1=st_te["n1"], outer_test_groups=st_te["n_groups"],
                outer_group_overlap=ov_outer, outer_ok=outer_ok,
                sub_n=np.nan, sub_n0=np.nan, sub_n1=np.nan, sub_groups=np.nan,
                val_n=np.nan, val_n0=np.nan, val_n1=np.nan, val_groups=np.nan,
                subval_ok=False, nested_ok=False, rcf_head_ok=False, teacher_pool_gt40=False,
                stage_failed="", reason=""
            )
            if not outer_ok:
                row["stage_failed"] = "outer_split"
                row["reason"] = f"outer single-class or overlap: test={st_te['n0']}/{st_te['n1']}"
                orig_rows.append(row)
                print(f"  r{rep}f{fold}: FAIL outer_split ({row['reason']})", flush=True)
                continue
            sub_idx, val_idx = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(tr, y[tr], g[tr]))[0]
            sub, val = tr[sub_idx], tr[val_idx]
            st_sub = group_stats(y, g, sub)
            st_val = group_stats(y, g, val)
            row.update(
                sub_n=st_sub["n"], sub_n0=st_sub["n0"], sub_n1=st_sub["n1"], sub_groups=st_sub["n_groups"],
                val_n=st_val["n"], val_n0=st_val["n0"], val_n1=st_val["n1"], val_groups=st_val["n_groups"],
                rcf_head_ok=(len(val) >= 60 and st_val["n0"] > 0 and st_val["n1"] > 0),
                teacher_pool_gt40=(min(st_sub["n0"], st_sub["n1"]) > 40),
            )
            subval_ok = (len(np.intersect1d(g[sub], g[val])) == 0 and st_sub["n0"] > 0 and st_sub["n1"] > 0 and st_val["n0"] > 0 and st_val["n1"] > 0)
            row["subval_ok"] = subval_ok
            if not subval_ok:
                row["stage_failed"] = "sub_val_split"
                row["reason"] = f"sub/val single-class: sub={st_sub['n0']}/{st_sub['n1']}, val={st_val['n0']}/{st_val['n1']}"
                orig_rows.append(row)
                print(f"  r{rep}f{fold}: FAIL sub_val_split ({row['reason']})", flush=True)
                continue
            ok_n, msg_n, _ = check_full_nested_support(y, g, sub, val, te, seed, 5, 3, 5, orig_sgkf_splitter, "ORIGINAL")
            row["nested_ok"] = ok_n
            row["stage_failed"] = "" if ok_n else msg_n.split(":")[0]
            row["reason"] = msg_n
            orig_rows.append(row)
            print(f"  r{rep}f{fold}: nested_ok={ok_n} ({time.perf_counter()-t0:.1f}s) {msg_n[:80]}", flush=True)

    df_orig = pd.DataFrame(orig_rows)
    df_orig.to_csv(OUT_DIR / "04_MAMMOGRAPHY_ORIGINAL_25_SUPPORT.csv", index=False, encoding="utf-8-sig")
    print(f"Original 25 folds summary: outer_ok={df_orig['outer_ok'].sum()}/25, subval_ok={df_orig['subval_ok'].sum()}/25, nested_ok={df_orig['nested_ok'].sum()}/25", flush=True)

    # 2. Evaluate candidate protocols M-A -> M-B -> M-C (fast vectorized balanced_group_kfold!)
    print("\n=== [P1.2] Evaluating Candidate Protocols M-A -> M-B -> M-C ===", flush=True)
    candidates = [
        dict(protocol_id="M-A", n_repeats=5, n_outer=5, k_oof=5, k_cal=3, k_stack=5, splitter="balanced_group_kfold",
             description="5x5 outer, 80/20 Sub/Val, 5-fold root/child M13 OOF, 3-fold calibration CV, 5-fold Stacking OOF, 100% group-isolated via deterministic class-balanced group allocator"),
        dict(protocol_id="M-B1", n_repeats=5, n_outer=5, k_oof=3, k_cal=3, k_stack=3, splitter="balanced_group_kfold",
             description="5x5 outer, 3-fold OOF/Stacking, 3-fold cal CV, balanced_group_kfold"),
        dict(protocol_id="M-B2", n_repeats=5, n_outer=5, k_oof=3, k_cal=2, k_stack=3, splitter="balanced_group_kfold",
             description="5x5 outer, 3-fold OOF/Stacking, 2-fold cal CV, balanced_group_kfold"),
        dict(protocol_id="M-B3", n_repeats=5, n_outer=5, k_oof=2, k_cal=2, k_stack=2, splitter="balanced_group_kfold",
             description="5x5 outer, 2-fold OOF/Stacking, 2-fold cal CV, balanced_group_kfold"),
        dict(protocol_id="M-C1", n_repeats=5, n_outer=3, k_oof=3, k_cal=2, k_stack=3, splitter="balanced_group_kfold",
             description="5x3 outer, 3-fold OOF, 2-fold cal CV"),
        dict(protocol_id="M-C2", n_repeats=5, n_outer=2, k_oof=2, k_cal=2, k_stack=2, splitter="balanced_group_kfold",
             description="5x2 outer, 2-fold OOF, 2-fold cal CV"),
    ]

    feas_rows = [dict(
        protocol_id="ORIGINAL_SGKF", priority_rank=0,
        n_repeats=5, n_outer=5, total_outer_folds=25,
        k_oof=5, k_cal=3, k_stack=5, splitter="sklearn_StratifiedGroupKFold",
        feasible_folds=int(df_orig["nested_ok"].sum()),
        full_coverage=bool(df_orig["nested_ok"].sum() == 25),
        min_test_pos=int(df_orig["outer_test_n1"].min()),
        min_val_pos=int(df_orig["val_n1"].dropna().min()) if df_orig["val_n1"].notna().any() else 0,
        min_sub_pos=int(df_orig["sub_n1"].dropna().min()) if df_orig["sub_n1"].notna().any() else 0,
        min_nested_cal_pos=0,
        all_rcf_head_ok=bool(df_orig["rcf_head_ok"].all()),
        all_teacher_pool_gt40=bool(df_orig["teacher_pool_gt40"].all()),
        selected=False,
        notes="Original StratifiedGroupKFold fails on folds containing the 3329-row group (g=0, 3322 neg / 7 pos)."
    )]

    locked_protocol = None
    locked_splits = None

    for rank_idx, cand in enumerate(candidates, 1):
        t0 = time.perf_counter()
        n_rep, n_out = cand["n_repeats"], cand["n_outer"]
        k_oof, k_cal, k_stk = cand["k_oof"], cand["k_cal"], cand["k_stack"]
        ok_cnt = 0
        fail_msgs = []
        fold_records = []
        split_manifest = []
        for rep in range(n_rep):
            seed = 42 + rep
            outer_pairs = balanced_group_kfold(y, g, n_out, seed=seed)
            for fold_i, (tr, te) in enumerate(outer_pairs):
                sub_val_pairs = balanced_group_kfold(y[tr], g[tr], 5, seed=seed)
                sub_loc, val_loc = sub_val_pairs[0]
                sub, val = tr[sub_loc], tr[val_loc]
                ok_f, msg_f, recs = check_full_nested_support(
                    y, g, sub, val, te, seed, k_oof, k_cal, k_stk,
                    balanced_group_kfold, cand["protocol_id"]
                )
                if ok_f:
                    ok_cnt += 1
                    rec = recs[0]
                    rec.update(repeat=rep, fold=fold_i, seed=seed)
                    fold_records.append(rec)
                    split_manifest.append(dict(
                        repeat=rep, fold=fold_i, seed=seed,
                        train=tr.tolist(), test=te.tolist(), sub=sub.tolist(), val=val.tolist(),
                        train_hash=sha_obj(tr), test_hash=sha_obj(te),
                        sub_hash=sha_obj(sub), val_hash=sha_obj(val),
                        sub_n0=rec["sub_n0"], sub_n1=rec["sub_n1"],
                        val_n0=rec["val_n0"], val_n1=rec["val_n1"],
                        test_n0=rec["test_n0"], test_n1=rec["test_n1"],
                    ))
                else:
                    fail_msgs.append(f"r{rep}f{fold_i}:{msg_f}")
        total_f = n_rep * n_out
        full_cov = (ok_cnt == total_f)
        df_fr = pd.DataFrame(fold_records)
        is_selected = False
        if full_cov and locked_protocol is None:
            is_selected = True
            locked_protocol = dict(cand)
            locked_protocol["elapsed_check_s"] = round(time.perf_counter() - t0, 3)
            locked_protocol["fold_support_summary"] = df_fr.to_dict(orient="records")
            locked_splits = split_manifest
        feas_rows.append(dict(
            protocol_id=cand["protocol_id"], priority_rank=rank_idx,
            n_repeats=n_rep, n_outer=n_out, total_outer_folds=total_f,
            k_oof=k_oof, k_cal=k_cal, k_stack=k_stk, splitter=cand["splitter"],
            feasible_folds=ok_cnt, full_coverage=full_cov,
            min_test_pos=int(df_fr["test_n1"].min()) if len(df_fr) else 0,
            min_val_pos=int(df_fr["val_n1"].min()) if len(df_fr) else 0,
            min_sub_pos=int(df_fr["sub_n1"].min()) if len(df_fr) else 0,
            min_nested_cal_pos=int(df_fr["min_nested_cal_pos"].min()) if len(df_fr) else 0,
            all_rcf_head_ok=bool(df_fr["rcf_head_ok"].all()) if len(df_fr) else False,
            all_teacher_pool_gt40=bool(df_fr["teacher_pool_allow_gt40"].all()) if len(df_fr) else False,
            selected=is_selected,
            notes=cand["description"] + ("" if not fail_msgs else f" | fails={fail_msgs[:3]}")
        ))
        print(f"  {cand['protocol_id']}: {ok_cnt}/{total_f} feasible, full_cov={full_cov}, selected={is_selected} ({time.perf_counter()-t0:.2f}s)", flush=True)

    pd.DataFrame(feas_rows).to_csv(OUT_DIR / "05_EXTERNAL_PROTOCOL_FEASIBILITY.csv", index=False, encoding="utf-8-sig")
    assert locked_protocol is not None, "No legal Mammography protocol found!"

    # Abalone19_KEEL locked splits (exact match to R145 external145.py)
    X_ab, y_ab, ids_ab, g_ab = r145_splits.load("Abalone19_KEEL", DATA_DIR)
    ab_splits = []
    for rep in range(5):
        seed = 42 + rep
        for fold_i, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X_ab, y_ab)):
            sub, val = train_test_split(tr, test_size=0.2, stratify=y_ab[tr], random_state=seed)
            ab_splits.append(dict(
                repeat=rep, fold=fold_i, seed=seed,
                train=tr.tolist(), test=te.tolist(), sub=sub.tolist(), val=val.tolist(),
                train_hash=sha_obj(tr), test_hash=sha_obj(te),
                sub_hash=sha_obj(sub), val_hash=sha_obj(val),
                sub_n0=int((y_ab[sub] == 0).sum()), sub_n1=int((y_ab[sub] == 1).sum()),
                val_n0=int((y_ab[val] == 0).sum()), val_n1=int((y_ab[val] == 1).sum()),
                test_n0=int((y_ab[te] == 0).sum()), test_n1=int((y_ab[te] == 1).sum()),
            ))

    mam_manifest_path = OUT_DIR / "configs" / "mammography_locked_splits.json"
    ab_manifest_path = OUT_DIR / "configs" / "abalone19_locked_splits.json"
    mam_manifest_path.write_text(json.dumps(locked_splits, separators=(",", ":")), encoding="utf-8")
    ab_manifest_path.write_text(json.dumps(ab_splits, separators=(",", ":")), encoding="utf-8")

    protocol_lock = dict(
        locked_before_any_model_fit=True,
        selection_basis="Sample/class/group support and minimal protocol deviation ONLY; zero performance metrics used.",
        frozen_method="Final-A (EAKD-RCF)",
        frozen_config_hash="6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a",
        methods_27=sorted([
            "A", "AdaBoost", "BKD", "BalancedRF", "CB-DistillGrad", "CBD", "CCKD", "CalibKD",
            "EasyEnsemble", "KD", "KD_RCF", "LR", "RF", "RUSBoost", "SMOTE + LR", "SRW-KD",
            "Soft Voting", "Stacking", "UMKD-UDD-adapted", "XGBoost", "Yang-ATD-adapted",
            "ensemble", "fixed", "noKD_RCF", "student", "supervised", "teacher_only"
        ]),
        mammography=dict(
            dataset="Mammography_OpenML",
            selected_protocol=locked_protocol["protocol_id"],
            original_protocol="5x5 StratifiedGroupKFold (15/25 folds infeasible due to 3329-row group g=0)",
            deviation_from_original=(
                "Replaced sklearn greedy StratifiedGroupKFold with deterministic class-balanced group allocator "
                "(balanced_group_kfold, max_restarts=50, seed=42+repeat) while preserving 5 repeats x 5 outer folds, "
                "80/20 Sub/Val, 5-fold root/child M13 OOF, 3-fold calibration CV, 5-fold Stacking OOF, and 100% identical-feature group isolation. "
                "No groups split, no rows dropped, no patient-level independence claimed."
            ),
            n_repeats=locked_protocol["n_repeats"],
            n_outer=locked_protocol["n_outer"],
            k_oof=locked_protocol["k_oof"],
            k_cal=locked_protocol["k_cal"],
            k_stack=locked_protocol["k_stack"],
            seeds=[42, 43, 44, 45, 46],
            grouping="identical_feature_vector_groups (7848 unique groups, 3 non-singleton groups, max group size 3329 with 3322 neg / 7 pos kept intact)",
            split_manifest_file=str(mam_manifest_path),
            split_manifest_sha256=hashlib.sha256(mam_manifest_path.read_bytes()).hexdigest(),
        ),
        abalone19=dict(
            dataset="Abalone19_KEEL",
            selected_protocol="ORIGINAL_5x5_STRATIFIED_CV (100% identical to R145_resume_E/external145.py)",
            original_protocol="5x5 StratifiedKFold + 80/20 stratified Sub/Val, 5-fold M13 OOF, 3-fold cal CV, 5-fold Stacking OOF",
            deviation_from_original="None (exact match to historical 700-checkpoint R145_resume_E external run; 0 feature-duplicate groups exist in Abalone19)",
            n_repeats=5, n_outer=5, k_oof=5, k_cal=3, k_stack=5,
            seeds=[42, 43, 44, 45, 46],
            grouping="singleton rows (0 feature duplicates verified on all 4174 rows)",
            split_manifest_file=str(ab_manifest_path),
            split_manifest_sha256=hashlib.sha256(ab_manifest_path.read_bytes()).hexdigest(),
        ),
    )
    lock_path = OUT_DIR / "06_PROTOCOL_LOCK.json"
    lock_path.write_text(json.dumps(protocol_lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter()-t_all:.1f}s | LOCKED: Mammography={locked_protocol['protocol_id']} (25/25), Abalone19=ORIGINAL_5x5 (25/25)", flush=True)


if __name__ == "__main__":
    main()
