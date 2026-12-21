"""P4 & P6: Core 9-dataset 2x2 Attribution, IR/Size Stratification, Controlled-IR Summary, and Cost/Fairness Audit."""
import os
for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_env] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONUTF8"] = "1"

import sys
import gzip
import json
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(r"E:\Cancer-Net-SCa-DC-AC-main\EAKD-RCF-Revised-Final")
R145_DIR = BASE_DIR / "R145_resume_E"
R153_DIR = BASE_DIR / "R153_Independent_Audit"
OUT_DIR = BASE_DIR / "R154_1_External_Validation"
DATA_DIR = Path(r"E:\FESS-KD\FESS-KD\data")

sys.path.insert(0, str(R145_DIR))
import core as F
import splits as r145_splits
import learning as r145_learning
import selection as r145_selection
import protocol as r145_protocol
import baselines145 as r145_bl
import diagnostics_extra as r145_diag

F.torch.set_num_threads(1)


def paired_stats_9(diffs: np.ndarray, lower_is_better: bool = False):
    """Paired summary across n datasets (oriented so positive = first > second in performance)."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return dict(n=0, mean_diff=np.nan, oriented_diff=np.nan, ci95_lo=np.nan, ci95_hi=np.nan,
                    wins=0, ties=0, losses=0, wilcoxon_p=np.nan, rank_biserial=np.nan)
    mean_d = float(np.mean(d))
    oriented = -d if lower_is_better else d
    if n >= 2 and np.std(d, ddof=1) > 0:
        se = float(np.std(d, ddof=1) / np.sqrt(n))
        tcrit = float(stats.t.ppf(0.975, df=n - 1))
        lo, hi = mean_d - tcrit * se, mean_d + tcrit * se
    else:
        lo, hi = mean_d, mean_d
    wins = int(np.sum(oriented > 1e-12))
    losses = int(np.sum(oriented < -1e-12))
    ties = int(n - wins - losses)
    nz = d[np.abs(d) > 1e-12]
    if len(nz) == 0:
        wp = 1.0
        rb = 0.0
    else:
        res = stats.wilcoxon(nz, alternative="two-sided", mode="auto")
        wp = float(res.pvalue)
        ranks = stats.rankdata(np.abs(nz))
        r_pos = float(np.sum(ranks[oriented[np.abs(d) > 1e-12] > 0]))
        r_neg = float(np.sum(ranks[oriented[np.abs(d) > 1e-12] < 0]))
        rb = (r_pos - r_neg) / (r_pos + r_neg) if (r_pos + r_neg) > 0 else 0.0
    return dict(
        n=n, mean_diff=mean_d, oriented_diff=float(np.mean(oriented)),
        ci95_lo=lo, ci95_hi=hi, wins=wins, ties=ties, losses=losses,
        wilcoxon_p=wp, rank_biserial=rb
    )


def run_attribution_2x2():
    print("=== [P4.1] Computing 2x2 Attribution & Key Contrasts on Core 9 Datasets ===", flush=True)
    ds_df = pd.read_csv(R153_DIR / "formal" / "dataset.csv")
    metrics = [
        ("MCC", False), ("F1", False), ("GMean", False), ("AP", False), ("AUC", False),
        ("Recall", False), ("Specificity", False), ("ECE", True), ("Brier", True),
        ("Brier1", True), ("NLL", True), ("BSS", False),
    ]
    piv = {m: ds_df.pivot(index="dataset", columns="method", values=m) for m, _ in metrics if m in ds_df.columns}

    contrasts = [
        ("RCF_gain_under_KD", "KD_RCF - KD", "KD_RCF", "KD", None, None, "exploratory_2x2_attribution"),
        ("RCF_gain_under_EAKD", "A - student", "A", "student", None, None, "exploratory_2x2_attribution"),
        ("DiD_RCF_x_EAKD_vs_KD", "(A - student) - (KD_RCF - KD)", "A", "student", "KD_RCF", "KD", "exploratory_2x2_interaction"),
        ("Student_EAKD_vs_KD", "student - KD", "student", "KD", None, None, "exploratory_2x2_attribution"),
        ("Full_A_vs_KD_RCF", "A - KD_RCF", "A", "KD_RCF", None, None, "prespecified_EXP03_attribution"),
        ("Full_A_vs_supervised", "A - supervised", "A", "supervised", None, None, "prespecified_EXP03_stage"),
        ("Student_vs_supervised", "student - supervised", "student", "supervised", None, None, "prespecified_EXP03_stage"),
        ("Fixed_vs_student", "fixed - student", "fixed", "student", None, None, "prespecified_EXP03_stage"),
        ("Full_A_vs_fixed", "A - fixed", "A", "fixed", None, None, "prespecified_EXP03_stage"),
        ("Full_A_vs_noKD_RCF", "A - noKD_RCF", "A", "noKD_RCF", None, None, "prespecified_EXP03_attribution"),
        ("Full_A_vs_teacher_only", "A - teacher_only", "A", "teacher_only", None, None, "prespecified_EXP03_attribution"),
        ("Full_A_vs_ensemble", "A - ensemble", "A", "ensemble", None, None, "prespecified_EXP03_attribution"),
        ("Full_A_vs_Stacking", "A - Stacking", "A", "Stacking", None, None, "prespecified_EXP02_main"),
        ("Full_A_vs_CBD", "A - CBD", "A", "CBD", None, None, "prespecified_EXP02_main"),
        ("Full_A_vs_noBrier", "A - noBrier", "A", "noBrier", None, None, "prespecified_EXP05_brier"),
    ]

    # Lookup pre-specified Holm p-values from R153/formal/pairs.csv.gz where available
    pairs_df = pd.read_csv(R153_DIR / "formal" / "pairs.csv.gz")
    holm_lookup = {}
    for r in pairs_df.itertuples():
        gkey = str(r.group)
        key1 = (gkey, r.metric, r.left, r.right)
        key2 = (gkey, r.metric, r.right, r.left)
        holm_lookup[key1] = float(r.holm)
        holm_lookup[key2] = float(r.holm)

    rows = []
    for cid, expr, m1, m2, m3, m4, identity in contrasts:
        for met, low_better in metrics:
            if met not in piv:
                continue
            p = piv[met]
            if m3 is None:
                v1 = p[m1]
                v2 = p[m2]
                diff = (v1 - v2).to_numpy()
                mean1, mean2 = float(v1.mean()), float(v2.mean())
            else:
                v1 = p[m1] - p[m2]
                v2 = p[m3] - p[m4]
                diff = (v1 - v2).to_numpy()
                mean1, mean2 = float(v1.mean()), float(v2.mean())
            st = paired_stats_9(diff, lower_is_better=low_better)
            # Attach prespecified Holm p if applicable
            fam = "3" if "EXP03" in identity else "2" if "EXP02" in identity else "5" if "EXP05" in identity else ""
            hp = holm_lookup.get((fam, met, m1, m2), np.nan) if fam and m3 is None else np.nan
            rows.append(dict(
                contrast_id=cid, expression=expr, identity=identity, metric=met,
                lower_is_better=low_better, term1_mean=mean1, term2_mean=mean2,
                n_datasets=st["n"], mean_diff=st["mean_diff"], oriented_diff=st["oriented_diff"],
                ci95_lo=st["ci95_lo"], ci95_hi=st["ci95_hi"],
                wins=st["wins"], ties=st["ties"], losses=st["losses"],
                wilcoxon_p_unadjusted=st["wilcoxon_p"], prespecified_holm_p=hp,
                rank_biserial=st["rank_biserial"],
                note="Exploratory contrast; positive mean does not establish statistical significance" if "exploratory" in identity else "Pre-specified family contrast"
            ))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "16_ATTRIBUTION_2x2_EFFECTS.csv", index=False, encoding="utf-8-sig")
    mcc_sub = out_df[out_df["metric"] == "MCC"][["contrast_id", "term1_mean", "term2_mean", "mean_diff", "ci95_lo", "ci95_hi", "wins", "losses", "wilcoxon_p_unadjusted"]]
    print(mcc_sub.to_string(index=False))


def run_ir_and_size_stratification():
    print("\n=== [P4.3/P4.4] Computing Core IR, Reviewer IR, Sample-Size, Leave-Sick-Out & Controlled-IR Analysis ===", flush=True)
    t01 = pd.read_csv(R153_DIR / "publication" / "T01.csv")
    ds_df = pd.read_csv(R153_DIR / "formal" / "dataset.csv")
    merged = ds_df.merge(t01[["dataset", "n", "IR"]], on="dataset", how="left")

    def exp09_ir(ir):
        return "IR<3" if ir < 3 else ("3<=IR<10" if ir < 10 else "IR>=10")

    def rev_ir(ir):
        return "1-2" if ir <= 2 else (">2-5" if ir <= 5 else (">5-10" if ir <= 10 else ">10"))

    def size_band(n):
        return "n<300" if n < 300 else ("300<=n<1000" if n < 1000 else "n>=1000")

    merged["exp09_ir"] = merged["IR"].apply(exp09_ir)
    merged["reviewer_ir"] = merged["IR"].apply(rev_ir)
    merged["size_band"] = merged["n"].apply(size_band)

    comparators = ["CBD", "KD", "KD_RCF", "Stacking", "ensemble", "teacher_only"]
    target_metrics = [("MCC", False), ("F1", False), ("GMean", False), ("AP", False), ("ECE", True), ("Brier", True)]

    rows = []
    schemes = [
        ("EXP09_IR", "exp09_ir", ["IR<3", "3<=IR<10", "IR>=10"]),
        ("Reviewer_IR", "reviewer_ir", ["1-2", ">2-5", ">5-10", ">10"]),
        ("Sample_Size", "size_band", ["n<300", "300<=n<1000", "n>=1000"]),
    ]

    for scope_name, sub_all in [("core9_all", merged), ("core9_without_Sick", merged[merged["dataset"] != "Sick"])]:
        # Overall scope rows (A vs comparators)
        for comp in comparators:
            for met, low_b in target_metrics:
                piv = sub_all.pivot(index="dataset", columns="method", values=met)
                diff = (piv["A"] - piv[comp]).to_numpy()
                st = paired_stats_9(diff, lower_is_better=low_b)
                rows.append(dict(
                    analysis_type="overall_scope", scope=scope_name, scheme="ALL", stratum=scope_name,
                    n_datasets=len(piv), datasets="|".join(sorted(piv.index)),
                    comparator=comp, metric=met,
                    A_mean=float(piv["A"].mean()), comp_mean=float(piv[comp].mean()),
                    mean_diff=st["mean_diff"], oriented_diff=st["oriented_diff"],
                    wins=st["wins"], ties=st["ties"], losses=st["losses"],
                    note="Sick is the sole IR>=10 dataset in core 9" if scope_name == "core9_all" else "Sensitivity excluding Sick"
                ))

        for scheme_name, col_name, bands in schemes:
            for band in bands:
                bdf = sub_all[sub_all[col_name] == band]
                dsets = sorted(bdf["dataset"].unique())
                if len(dsets) == 0:
                    rows.append(dict(
                        analysis_type="stratified", scope=scope_name, scheme=scheme_name, stratum=band,
                        n_datasets=0, datasets="", comparator="ALL", metric="ALL",
                        A_mean=np.nan, comp_mean=np.nan, mean_diff=np.nan, oriented_diff=np.nan,
                        wins=0, ties=0, losses=0,
                        note="No core dataset in this band"
                    ))
                    continue
                for comp in comparators:
                    for met, low_b in target_metrics:
                        piv = bdf.pivot(index="dataset", columns="method", values=met)
                        diff = (piv["A"] - piv[comp]).to_numpy()
                        st = paired_stats_9(diff, lower_is_better=low_b)
                        rows.append(dict(
                            analysis_type="stratified", scope=scope_name, scheme=scheme_name, stratum=band,
                            n_datasets=len(dsets), datasets="|".join(dsets),
                            comparator=comp, metric=met,
                            A_mean=float(piv["A"].mean()), comp_mean=float(piv[comp].mean()),
                            mean_diff=st["mean_diff"], oriented_diff=st["oriented_diff"],
                            wins=st["wins"], ties=st["ties"], losses=st["losses"],
                            note="Single-dataset stratum (Sick only); cannot claim general high-IR generalization" if dsets == ["Sick"] else ""
                        ))

    # Add Controlled-IR weighted summary from R153/publication/Fig08_IR.csv + infeasible 40 conditions
    ir_df = pd.read_csv(R153_DIR / "publication" / "Fig08_IR.csv")
    for (ds_name, tgt_ir), grp in ir_df.groupby(["dataset", "target_IR"]):
        # Weighted average across actual_IR sub-groups by valid fold count n
        for branch, bgrp in grp.groupby("branch"):
            w = bgrp["n"].to_numpy(dtype=float)
            tot_n = int(w.sum())
            act_ir = float(np.average(bgrp["actual_IR"], weights=w))
            for met in ("MCC", "F1", "GMean", "ECE", "Brier", "Recall"):
                val = float(np.average(bgrp[met], weights=w))
                rows.append(dict(
                    analysis_type="controlled_IR_feasible", scope="EXP10_controlled_IR",
                    scheme=f"{ds_name}_targetIR_{tgt_ir}", stratum=f"actual_IR={act_ir:.2f}_nfolds={tot_n}",
                    n_datasets=1, datasets=ds_name, comparator=branch, metric=met,
                    A_mean=val if branch == "A" else np.nan, comp_mean=val,
                    mean_diff=np.nan, oriented_diff=np.nan, wins=0, ties=0, losses=0,
                    note="Sick 100:1 negative result: ensemble MCC > A MCC; natural test distribution preserved" if (ds_name == "Sick" and tgt_ir == 100) else "Sub-only undersampling; natural test distribution preserved"
                ))
    # Explicit 40 infeasible NA conditions (WDBC 50,100 x 10 folds + Sick 5,10 x 10 folds = 40 tasks)
    for ds_name, tgt_ir, reason in [
        ("WDBC", 50, "NA: fewer than 10 positive Sub rows achievable (n0_sub~228 -> k=4 < 10); 10/10 folds infeasible"),
        ("WDBC", 100, "NA: fewer than 10 positive Sub rows achievable (n0_sub~228 -> k=2 < 10); 10/10 folds infeasible"),
        ("Sick", 5, "NA: target IR=5 requires more positives than exist in Sick Sub (natural IR~15.4); 10/10 folds infeasible"),
        ("Sick", 10, "NA: target IR=10 requires more positives than exist in Sick Sub (natural IR~15.4); 10/10 folds infeasible"),
    ]:
        rows.append(dict(
            analysis_type="controlled_IR_NA", scope="EXP10_controlled_IR",
            scheme=f"{ds_name}_targetIR_{tgt_ir}", stratum="INFEASIBLE_10_FOLDS",
            n_datasets=1, datasets=ds_name, comparator="ALL_5_BRANCHES", metric="ALL",
            A_mean=np.nan, comp_mean=np.nan, mean_diff=np.nan, oriented_diff=np.nan,
            wins=0, ties=0, losses=0, note=reason
        ))

    pd.DataFrame(rows).to_csv(OUT_DIR / "15_CORE_IR_AND_SIZE_STRATIFIED_ANALYSIS.csv", index=False, encoding="utf-8-sig")
    print(f"Saved 15_CORE_IR_AND_SIZE_STRATIFIED_ANALYSIS.csv ({len(rows)} rows)", flush=True)


def run_cost_and_fairness_audit():
    print("\n=== [P6] Cost Recovery from R145 Checkpoints + Fresh Standalone Benchmark + Baseline Fairness ===", flush=True)
    # 1. Recover historical teacher_shared_s, student train_s, post_s, full_train_s for ALL 27 methods across 225 folds!
    t15 = pd.read_csv(R153_DIR / "publication" / "T15.csv")
    # Load teacher seconds from all 225 teacher.gz files (fast: only read 'seconds' & 'logs')
    teacher_sec = {}
    for d in r145_splits.CORE:
        for i in range(5):
            for j in range(5):
                tf = R145_DIR / "formal" / d / f"{i}_{j}" / "teacher.gz"
                obj = pickle.loads(gzip.decompress(tf.read_bytes()))
                teacher_sec[(d, i, j)] = float(obj.get("seconds", np.nan))

    # Recover internal methods' detail.seconds from formal/<d>/<i_j>/<m>.gz
    internal_methods = ["A", "KD", "KD_RCF", "noKD_RCF", "student", "fixed", "supervised", "ensemble", "teacher_only"]
    recovered_internal = {}
    for d in r145_splits.CORE:
        for i in range(5):
            for j in range(5):
                fdir = R145_DIR / "formal" / d / f"{i}_{j}"
                ts_val = teacher_sec[(d, i, j)]
                # Note: inside one fold loop in run_final_all.py, student models were cached across A/student/fixed, KD/KD_RCF, supervised/noKD_RCF
                # So detail['seconds'] has the true student fit time for EVERY method that used a student!
                for m in internal_methods:
                    gz = fdir / f"{m}.gz"
                    obj = json.loads(gzip.decompress(gz.read_bytes()).decode("utf-8"))
                    det = obj.get("detail")
                    st_s = float(det["seconds"]) if isinstance(det, dict) and det.get("seconds") is not None else 0.0
                    tot_s = float(obj.get("seconds_total", np.nan))
                    # teacher needed? supervised (student-only) does NOT need teacher; all others (incl noKD_RCF) use teacher
                    need_teacher = (m != "supervised")
                    t_sh = ts_val if need_teacher else 0.0
                    # Estimate post_s = max(0, seconds_total - student_s) if student ran in this call, else seconds_total
                    # Note: when student was cached, seconds_total IS post_s + deploy_benchmark_s!
                    recovered_internal[(d, i, j, m)] = dict(
                        teacher_shared_s=t_sh,
                        student_train_s=st_s,
                        seconds_total_logged=tot_s,
                        winner=obj.get("log", {}).get("winner", ""),
                    )

    # 2. Fresh standalone wall-clock & memory timing benchmark on 3 representative core folds (WDBC, Sick, Hepatitis r0f0)
    # Measuring exact independent teacher_s, student_s, post_s, full_standalone_s, shared_incremental_s, single/batch inference, bytes_pickle!
    bench_methods = ["A", "KD", "KD_RCF", "noKD_RCF", "teacher_only", "ensemble", "fixed", "student", "supervised",
                     "LR", "RF", "XGBoost", "BalancedRF", "EasyEnsemble", "Stacking", "Soft Voting", "CBD", "SMOTE + LR"]
    bench_rows = []
    for ds in ("WDBC", "Hepatitis", "Sick"):
        X, y_true, ids, g, q = r145_protocol.data(ds, DATA_DIR, 0, 0)
        u, v, b = q["sub"], q["val"], q["test"]
        y = y_true.copy()
        y[b] = -1
        c = r145_learning.config(0)
        t_tr0 = time.perf_counter()
        tr_obj = r145_learning.Teachers(X, y, g, c)
        t_obj = tr_obj.run(u, np.r_[v, b], True)
        live = tr_obj.live
        teacher_fresh_s = time.perf_counter() - t_tr0
        allow = bool(min(np.bincount(y[u], minlength=2)) > 40)

        fresh_students = {}
        for key in ("A", "KD", "supervised"):
            ts0 = time.perf_counter()
            m_obj, m_info = r145_learning.student(c, X, y, t_obj, key)
            fresh_students[key] = (m_obj, m_info, time.perf_counter() - ts0)

        for m in bench_methods:
            if m in internal_methods:
                key = {"noKD_RCF": "supervised", "KD_RCF": "KD", "student": "A", "fixed": "A"}.get(m, m)
                pool = m if m in ("student", "fixed", "ensemble", "teacher_only") else "student" if m in ("KD", "supervised") else "full"
                use_s = pool not in ("ensemble", "teacher_only")
                m_obj = fresh_students[key][0] if use_s else None
                stu_s = fresh_students[key][2] if use_s else 0.0
                z_v = r145_protocol.stage(X, m_obj, t_obj, v)
                z_b = r145_protocol.stage(X, m_obj, t_obj, b)
                tp0 = time.perf_counter()
                p, th, lg, obj = r145_selection.post(r145_protocol.runner(c), y[v], z_v, z_b, allow, pool=pool)
                post_s = time.perf_counter() - tp0
                t_sh = 0.0 if m == "supervised" else teacher_fresh_s
                # Measure deploy single/batch & bytes
                win = lg["winner"]
                head, choices = obj
                cal, th_w = choices[win]
                useS_dep = win in ["rcf", "fixed", "student"]
                useT_dep = win != "student"
                ns = [win.split(":")[1]] if ":" in win else r145_selection.names if useT_dep else []
                def _pred(xx):
                    if useS_dep:
                        ss = m_obj.predict_proba(xx)
                    if useT_dep:
                        zz = np.stack([F.sanitize_probabilities(cl.predict_proba(pr.transform(xx) if pr else xx)[:, 1]) for pr, cl in [live[n] for n in ns]])
                        aa = F.sanitize_probabilities(np.average(zz, axis=0, weights=t_obj["weights"])) if len(ns) > 1 else zz[0]
                    if win == "rcf":
                        rr = r145_protocol.runner(c)
                        vv = rr._predict_rcf_blend(head, rr._rcf_features(ss, aa, zz), ss, aa)[0]
                    elif win == "fixed":
                        vv = 0.75 * ss + 0.25 * aa
                    elif win == "student":
                        vv = ss
                    else:
                        vv = aa
                    return cal.transform(vv) if cal else vv
                dep = r145_diag.cost(win, ([live[n] for n in ns], t_obj["weights"] if useT_dep else None, m_obj if useS_dep else None, head if win == "rcf" else None, cal, th_w), lambda xx: _pred(xx) >= th_w, X.iloc[b])
                bench_rows.append(dict(
                    source="FRESH_BENCHMARK_R154_1", dataset=ds, method=m, deployed_branch=win,
                    teacher_s=t_sh, student_or_model_train_s=stu_s, post_s=post_s,
                    full_standalone_train_s=t_sh + stu_s + post_s,
                    incremental_shared_teacher_s=stu_s + post_s,
                    single_infer_ms=dep["single_seconds"] * 1000.0,
                    batch_infer_ms=dep["batch_seconds"] * 1000.0,
                    bytes_pickle=dep["bytes_pickle"],
                    peak_mb=r145_protocol.peak() / (1024 * 1024),
                ))
            else:
                res = r145_bl.run(m, c, X, y, g, ids, u, v, b, t_obj)
                cc = res["cost"]
                bench_rows.append(dict(
                    source="FRESH_BENCHMARK_R154_1", dataset=ds, method=m, deployed_branch=m,
                    teacher_s=float(cc.get("teacher_shared_s", 0.0)),
                    student_or_model_train_s=float(cc["train_s"]),
                    post_s=float(cc["post_s"]),
                    full_standalone_train_s=float(cc["full_train_s"]),
                    incremental_shared_teacher_s=float(cc["train_s"] + cc["post_s"]),
                    single_infer_ms=float(cc["single_seconds"]) * 1000.0,
                    batch_infer_ms=float(cc["batch_seconds"]) * 1000.0,
                    bytes_pickle=int(cc["bytes_pickle"]),
                    peak_mb=float(cc["peak_bytes"]) / (1024 * 1024),
                ))
        print(f"  Fresh cost benchmark done for {ds} (teacher_s={teacher_fresh_s:.2f}s)", flush=True)

    # 3. Aggregate full 27-method historical + recovered cost & baseline fairness table
    fairness_meta = {
        "A": ("EAKD-RCF (Final-A)", "M13 nested teachers (217 base + 186 sigmoid) + 1 EAKD MLP student + 10-dim RCF head + up to 6 Val candidates (RAW/Platt + MCC grid)", "Sub/Val/Test", "Yes (Val RAW/Platt + candidate pool)"),
        "KD_RCF": ("Conventional KD + RCF (Control)", "Same M13 teachers + 1 fixed-T=2/lambda=0.7/inv-freq/no-Brier MLP student + same RCF head & candidate pool", "Sub/Val/Test", "Yes (identical Val RCF pool as A)"),
        "noKD_RCF": ("Student without KD + RCF (Control)", "Same M13 teachers (for fusion/pool only) + 1 supervised MLP student + same RCF head & candidate pool", "Sub/Val/Test", "Yes (identical Val RCF pool as A)"),
        "teacher_only": ("Teacher-Only Selection (Control)", "Same M13 teachers; Val selection over {teacher ensemble, LR, RF, XGB} when Sub min class > 40", "Sub/Val/Test", "Yes (Val RAW/Platt + teacher pool)"),
        "ensemble": ("Teacher Ensemble Only (Control)", "Same M13 teachers; weighted ensemble only, no student/RCF", "Sub/Val/Test", "Yes (Val RAW/Platt + MCC grid)"),
        "fixed": ("Fixed Fusion 0.75s+0.25t (Control)", "Same M13 teachers + 1 EAKD student; fixed 0.75s+0.25t only", "Sub/Val/Test", "Yes (Val RAW/Platt + MCC grid)"),
        "student": ("EAKD Student Only (Control)", "Same M13 teachers + 1 EAKD student; student output only", "Sub/Val/Test", "Yes (Val RAW/Platt + MCC grid)"),
        "supervised": ("Supervised MLP Only (Control)", "1 supervised CB-BCE+Brier MLP student; no teachers", "Sub/Val/Test", "Yes (Val RAW/Platt + MCC grid)"),
        "KD": ("Conventional KD Student (Baseline)", "Same M13 teachers + 1 fixed-T=2/lambda=0.7/inv-freq/no-Brier MLP student; student output only", "Sub/Val/Test", "Yes (Val RAW/Platt + MCC grid)"),
        "LR": ("Class-weighted Logistic Regression", "1 fit on Sub", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "RF": ("Class-weighted Random Forest", "1 fit on Sub (n_estimators=200)", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "XGBoost": ("Scale-pos-weighted XGBoost", "1 fit on Sub", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "BalancedRF": ("Balanced Random Forest", "1 fit on Sub (imbalanced-learn)", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "EasyEnsemble": ("EasyEnsemble Classifier", "1 fit on Sub (imbalanced-learn)", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "AdaBoost": ("AdaBoost (SAMME.R, 50 est.)", "1 fit on Sub", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "RUSBoost": ("RUSBoost (SAMME.R, 50 est.)", "1 fit on Sub", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "Soft Voting": ("Unweighted LR+RF+XGB Soft Voting", "3 fits on Sub", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "Stacking": ("LR+RF+XGB 5-Fold OOF Stacking", "19 fits on Sub (3 full + 15 OOF + 1 LR meta)", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "SMOTE + LR": ("SMOTE/SMOTENC/SMOTEN + LR", "Resample Sub only + 1 LR fit", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "Yang-ATD-adapted": ("Adapted Yang-ATD (tabular binary)", "Shared RF OOF teacher + 1 MLP student (adapted from vision)", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "BKD": ("Balanced KD (tabular binary)", "Shared ensemble OOF + 1 CB-weighted KD MLP student", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "CBD": ("Class-Balanced Distillation", "Shared ensemble OOF + resampled Sub + 1 MLP student", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "CalibKD": ("Calibrated KD", "Shared RF OOF + 1 calibrated KD MLP student", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "CCKD": ("Class-Conditioned KD", "Shared ensemble OOF + prior-weighted KD MLP student", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "SRW-KD": ("Sample-Reweighted KD (kNN=10)", "Shared ensemble OOF + kNN-weighted KD MLP student", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "UMKD-UDD-adapted": ("Adapted UMKD-UDD (tabular binary)", "Shared 3-expert OOF stack + uncertainty-weighted MLP student (adapted)", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
        "CB-DistillGrad": ("Class-Balanced DistillGrad", "Shared ensemble OOF + conflict-gated KD MLP student", "Sub/Val/Test", "Yes (paired Val RAW/Platt + MCC grid)"),
    }

    # Build summary per method across all 225 historical core folds + fresh benchmark
    summary_rows = []
    bench_df = pd.DataFrame(bench_rows)
    for m in sorted(fairness_meta.keys()):
        sub_t = t15[t15["method"] == m]
        desc, budget, scope, val_opp = fairness_meta[m]
        if m in internal_methods:
            t_sh_list = [recovered_internal[(r.dataset, int(r.repeat), int(r.fold), m)]["teacher_shared_s"] for r in sub_t.itertuples()]
            st_list = [recovered_internal[(r.dataset, int(r.repeat), int(r.fold), m)]["student_train_s"] for r in sub_t.itertuples()]
            # Historical R145 did not store separate post_s for internal keys; recover standalone = teacher_shared_s + student_train_s + fresh_post_est (or note exact recovery)
            rec_teacher_mean = float(np.mean(t_sh_list))
            rec_student_mean = float(np.mean(st_list))
            rec_full_lower = float(np.mean(np.array(t_sh_list) + np.array(st_list)))
            timing_source = "RECOVERED_FROM_R145_CHECKPOINTS + FRESH_R154_1_BENCHMARK"
        else:
            rec_teacher_mean = float(sub_t["teacher_shared_s"].mean())
            rec_student_mean = float(sub_t["train_s"].mean())
            rec_full_lower = float(sub_t["full_train_s"].mean())
            timing_source = "R145_T15_DIRECT + FRESH_R154_1_BENCHMARK" if m in set(bench_df["method"]) else "R145_T15_DIRECT"

        bm = bench_df[bench_df["method"] == m]
        summary_rows.append(dict(
            method=m, description=desc, training_budget_and_adaptation=budget,
            data_scope=scope, val_calibration_threshold_opportunity=val_opp,
            n_core_folds=len(sub_t),
            core_mean_teacher_shared_s=rec_teacher_mean,
            core_mean_model_train_s=rec_student_mean,
            core_mean_full_train_s_recovered=rec_full_lower,
            core_mean_single_infer_ms=float(sub_t["single_seconds"].mean() * 1000.0),
            core_mean_batch_infer_ms=float(sub_t["batch_seconds"].mean() * 1000.0),
            core_mean_bytes_pickle=float(sub_t["bytes_pickle"].mean()),
            core_mean_peak_mb=float(sub_t["peak_bytes_run"].mean() / (1024 * 1024)),
            fresh_bench_mean_full_train_s=float(bm["full_standalone_train_s"].mean()) if len(bm) else np.nan,
            fresh_bench_mean_incremental_s=float(bm["incremental_shared_teacher_s"].mean()) if len(bm) else np.nan,
            fresh_bench_mean_post_s=float(bm["post_s"].mean()) if len(bm) else np.nan,
            fresh_bench_mean_single_ms=float(bm["single_infer_ms"].mean()) if len(bm) else np.nan,
            timing_source=timing_source,
        ))

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "17_COST_AND_FAIRNESS_AUDIT.csv", index=False, encoding="utf-8-sig")
    bench_df.to_csv(OUT_DIR / "cost_audit" / "fresh_cost_benchmark_3datasets.csv", index=False, encoding="utf-8-sig")
    print(f"Saved 17_COST_AND_FAIRNESS_AUDIT.csv ({len(summary_rows)} methods) + fresh_cost_benchmark_3datasets.csv ({len(bench_df)} rows)", flush=True)


if __name__ == "__main__":
    run_attribution_2x2()
    run_ir_and_size_stratification()
    run_cost_and_fairness_audit()
    print("\n=== P4 + P6 CORE & COST AUDIT COMPLETE ===", flush=True)
