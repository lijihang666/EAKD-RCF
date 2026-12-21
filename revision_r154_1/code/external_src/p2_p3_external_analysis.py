"""P2 & P3: Complete External Metrics, Verification vs R153 T11, Abalone19 AB01-AB05 Attribution,
Calibration x Threshold 2x2 (AB04), and Support Gate Sensitivity (G0 / G1 / G2) on Abalone19 & Mammography."""
import os
for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_env] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONUTF8"] = "1"

import sys
import gzip
import json
import pickle
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    matthews_corrcoef, f1_score, accuracy_score, recall_score,
    precision_score, average_precision_score, roc_auc_score, confusion_matrix
)

BASE_DIR = Path(r"E:\Cancer-Net-SCa-DC-AC-main\EAKD-RCF-Revised-Final")
R145_DIR = BASE_DIR / "R145_resume_E"
R153_DIR = BASE_DIR / "R153_Independent_Audit"
OUT_DIR = BASE_DIR / "R154_1_External_Validation"
DATA_DIR = Path(r"E:\FESS-KD\FESS-KD\data")

sys.path.insert(0, str(R145_DIR))
sys.path.insert(0, str(OUT_DIR / "src"))

import core as F
import splits as r145_splits
import learning as r145_learning
import selection as r145_selection
import protocol as r145_protocol
from p1_p3_external_runner import METHODS_27, INTERNAL_KEYS, load_external_dataset, read_json_or_gz

F.torch.set_num_threads(1)


def compute_fold_metrics(y_true: np.ndarray, prob: np.ndarray, thresh: float, sub_pos_rate: float):
    y = np.asarray(y_true, dtype=int)
    p = F.sanitize_probabilities(np.asarray(prob, dtype=float))
    pred = (p >= float(thresh)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    mcc = float(matthews_corrcoef(y, pred)) if len(np.unique(y)) == 2 else np.nan
    f1 = float(f1_score(y, pred, zero_division=0))
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    gmean = float(np.sqrt(max(0.0, rec * spec))) if np.isfinite(rec) and np.isfinite(spec) else np.nan
    acc = float((tp + tn) / len(y))
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else np.nan
    ap = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else np.nan
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan
    ece = float(F.MetricUtils.ece_score(y, p, n_bins=10))
    sq = (p - y) ** 2
    brier = float(np.mean(sq))
    brier0 = float(np.mean(sq[y == 0])) if (y == 0).any() else np.nan
    brier1 = float(np.mean(sq[y == 1])) if (y == 1).any() else np.nan
    bal_brier = float((brier0 + brier1) / 2.0) if np.isfinite(brier0) and np.isfinite(brier1) else np.nan
    p_clip = np.clip(p, 1e-8, 1.0 - 1e-8)
    nll = float(-np.mean(y * np.log(p_clip) + (1 - y) * np.log(1.0 - p_clip)))
    ref = float(np.mean((sub_pos_rate - y) ** 2))
    bss = float(1.0 - brier / ref) if ref > 0 else np.nan
    pred_pos_rate = float(np.mean(pred))
    return dict(
        MCC=mcc, F1=f1, GMean=gmean, Accuracy=acc, Recall=rec, Specificity=spec,
        Precision=prec, AP=ap, AUC=auc, ECE=ece, Brier=brier, Brier0=brier0,
        Brier1=brier1, Balanced_Brier=bal_brier, NLL=nll, BSS=bss,
        TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn),
        pred_pos_rate=pred_pos_rate, sub_pos_rate=float(sub_pos_rate),
    )


def eval_calib_thresh_2x2(y_val, p_val_raw, y_test, p_test_raw, sub_pos_rate, mode_auto_p, mode_auto_th):
    """AB04: 2x2 (RAW/Platt x Fixed-0.5/Val-Opt-MCC) + Original Auto Selection."""
    p_val_raw = F.sanitize_probabilities(np.asarray(p_val_raw, dtype=float))
    p_test_raw = F.sanitize_probabilities(np.asarray(p_test_raw, dtype=float))
    cal = F.ProbabilityCalibrator().fit(y_val, p_val_raw)
    beta = r145_selection.params(cal)
    cal_ok = (cal is not None and beta is not None and np.isfinite(beta).all())
    p_val_cal = cal.transform(p_val_raw) if cal_ok else p_val_raw
    p_test_cal = cal.transform(p_test_raw) if cal_ok else p_test_raw

    th_raw_opt = float(r145_selection.grid(y_val, p_val_raw, "MCC"))
    th_cal_opt = float(r145_selection.grid(y_val, p_val_cal, "MCC"))

    out = []
    specs = [
        ("RAW", "fixed_0.5", p_test_raw, 0.5, False, True),
        ("RAW", "val_opt_MCC", p_test_raw, th_raw_opt, False, True),
        ("Platt", "fixed_0.5", p_test_cal, 0.5, cal_ok, cal_ok),
        ("Platt", "val_opt_MCC", p_test_cal, th_cal_opt, cal_ok, cal_ok),
        ("Auto_Original", "val_opt_MCC", mode_auto_p, float(mode_auto_th), None, True),
    ]
    for cal_lbl, th_lbl, pt, th, applied, ok_flag in specs:
        m = compute_fold_metrics(y_test, pt, th, sub_pos_rate)
        m.update(
            calibration_cell=cal_lbl, threshold_cell=th_lbl, threshold_used=float(th),
            platt_slope=float(beta[0]) if beta is not None else np.nan,
            platt_intercept=float(beta[1]) if beta is not None else np.nan,
            cal_fit_ok=bool(ok_flag),
        )
        out.append(m)
    return out


def collect_dataset_results(dataset_name: str, ckpt_root: Path, split_manifest: list, provenance_tag: str):
    """Read all 25 folds x 27 methods, verify checkpoints, compute fold metrics, predictions, candidates, AB04, and G0/G1/G2."""
    X, y_all, ids_all, g_all, data_sha = load_external_dataset(dataset_name)
    task_rows = []
    fold_metric_rows = []
    pred_rows = []
    cand_rows = []
    cal2x2_rows = []
    gate_rows = []
    ab_diag_rows = []

    for sp in split_manifest:
        rep, fold = int(sp["repeat"]), int(sp["fold"])
        u = np.array(sp["sub"], dtype=int)
        v = np.array(sp["val"], dtype=int)
        b = np.array(sp["test"], dtype=int)
        y_u, y_v, y_b = y_all[u], y_all[v], y_all[b]
        sub_pos_rate = float(np.mean(y_u))
        sub_n1 = int((y_u == 1).sum())
        val_n1 = int((y_v == 1).sum())
        test_n1 = int((y_b == 1).sum())
        allow_g0 = bool(min(np.bincount(y_u, minlength=2)) > 40)
        head_eligible = bool(len(y_v) >= 60 and len(set(y_v)) == 2)

        fdir = ckpt_root / f"{rep}_{fold}"
        # Teacher check
        t_gz = fdir / "teacher.gz"
        t_done = fdir / "teacher.done"
        t_ok = t_gz.exists() and t_done.exists()
        t_obj = pickle.loads(gzip.decompress(t_gz.read_bytes())) if t_ok else None
        task_rows.append(dict(
            dataset=dataset_name, repeat=rep, fold=fold, method="teacher",
            status="VERIFIED" if t_ok else "MISSING", provenance=provenance_tag,
            checkpoint_path=str(t_gz) if t_ok else "",
            seconds_total=float(t_obj["seconds"]) if t_obj else np.nan,
            sub_n=len(u), sub_n1=sub_n1, val_n=len(v), val_n1=val_n1, test_n=len(b), test_n1=test_n1,
            allow_teacher_pool_gt40=allow_g0, head_eligible=head_eligible, error=""
        ))

        c = r145_learning.config(rep)
        r_obj = r145_protocol.runner(c)

        # For AB02: single teachers (LR, RF, XGB) RAW vs Calibrated + weighted ensemble from teacher.gz
        if t_obj is not None and dataset_name == "Abalone19_KEEL":
            pos_map = {int(pid): idx for idx, pid in enumerate(t_obj["predict_ids"])}
            v_idx = [pos_map[int(x)] for x in v]
            b_idx = [pos_map[int(x)] for x in b]
            w_t = np.asarray(t_obj["weights"], dtype=float)
            raw_v = np.asarray(t_obj["raw_out"])[:, v_idx]
            cal_v = np.asarray(t_obj["stack"])[:, v_idx]
            raw_b = np.asarray(t_obj["raw_out"])[:, b_idx]
            cal_b = np.asarray(t_obj["stack"])[:, b_idx]
            for ti, tname in enumerate(["LR", "RF", "XGB"]):
                for stage_lbl, pv, pb in [("raw", raw_v[ti], raw_b[ti]), ("calibrated", cal_v[ti], cal_b[ti])]:
                    th_v = float(r145_selection.grid(y_v, pv, "MCC"))
                    m_opt = compute_fold_metrics(y_b, pb, th_v, sub_pos_rate)
                    m_05 = compute_fold_metrics(y_b, pb, 0.5, sub_pos_rate)
                    ab_diag_rows.append(dict(
                        diag_block="AB02_teacher", dataset=dataset_name, repeat=rep, fold=fold,
                        component=f"teacher_{tname}_{stage_lbl}", weight=float(w_t[ti]),
                        threshold_val_opt=th_v,
                        AP=m_opt["AP"], AUC=m_opt["AUC"],
                        MCC_val_opt=m_opt["MCC"], Recall_val_opt=m_opt["Recall"], pred_pos_rate_val_opt=m_opt["pred_pos_rate"],
                        MCC_05=m_05["MCC"], Recall_05=m_05["Recall"], pred_pos_rate_05=m_05["pred_pos_rate"],
                        Brier=m_opt["Brier"], Brier0=m_opt["Brier0"], Brier1=m_opt["Brier1"],
                        Balanced_Brier=m_opt["Balanced_Brier"], ECE=m_opt["ECE"], NLL=m_opt["NLL"],
                        TP=m_opt["TP"], FP=m_opt["FP"], TN=m_opt["TN"], FN=m_opt["FN"],
                        sub_n1=sub_n1, val_n1=val_n1, test_n1=test_n1,
                    ))
            # Weighted teacher ensemble
            ens_v = F.sanitize_probabilities(np.average(cal_v, axis=0, weights=w_t))
            ens_b = F.sanitize_probabilities(np.average(cal_b, axis=0, weights=w_t))
            th_ev = float(r145_selection.grid(y_v, ens_v, "MCC"))
            me_opt = compute_fold_metrics(y_b, ens_b, th_ev, sub_pos_rate)
            me_05 = compute_fold_metrics(y_b, ens_b, 0.5, sub_pos_rate)
            ab_diag_rows.append(dict(
                diag_block="AB02_teacher", dataset=dataset_name, repeat=rep, fold=fold,
                component="teacher_weighted_ensemble", weight=1.0,
                threshold_val_opt=th_ev,
                AP=me_opt["AP"], AUC=me_opt["AUC"],
                MCC_val_opt=me_opt["MCC"], Recall_val_opt=me_opt["Recall"], pred_pos_rate_val_opt=me_opt["pred_pos_rate"],
                MCC_05=me_05["MCC"], Recall_05=me_05["Recall"], pred_pos_rate_05=me_05["pred_pos_rate"],
                Brier=me_opt["Brier"], Brier0=me_opt["Brier0"], Brier1=me_opt["Brier1"],
                Balanced_Brier=me_opt["Balanced_Brier"], ECE=me_opt["ECE"], NLL=me_opt["NLL"],
                TP=me_opt["TP"], FP=me_opt["FP"], TN=me_opt["TN"], FN=me_opt["FN"],
                sub_n1=sub_n1, val_n1=val_n1, test_n1=test_n1,
            ))
            # AB03 teacher OOF soft target quality & entropy/lambda diagnostics on Sub
            p_oof = F.sanitize_probabilities(np.asarray(t_obj["train"], dtype=float))
            ten = r145_learning.tensors(y_u, p_oof, "T_INC", "REL_GLOBAL")
            t_err_pos = float(np.mean((p_oof[y_u == 1] < 0.5)))
            t_err_neg = float(np.mean((p_oof[y_u == 0] >= 0.5)))
            t_hi_conf_err_pos = float(np.mean(p_oof[y_u == 1] < 0.1))
            ab_diag_rows.append(dict(
                diag_block="AB03_teacher_oof_soft", dataset=dataset_name, repeat=rep, fold=fold,
                component="Sub_OOF_soft_target_stats",
                weight=float(np.mean(ten["lam"])),
                threshold_val_opt=float(np.mean(ten["T"])),
                AP=float(average_precision_score(y_u, p_oof)),
                AUC=float(roc_auc_score(y_u, p_oof)),
                MCC_val_opt=float(np.mean(ten["H"])),
                Recall_val_opt=1.0 - t_err_pos,
                pred_pos_rate_val_opt=t_hi_conf_err_pos,
                MCC_05=float(ten["mu"][0]),
                Recall_05=float(ten["mu"][1]),
                pred_pos_rate_05=t_err_neg,
                Brier=float(np.mean((p_oof - y_u) ** 2)),
                Brier0=float(np.mean((p_oof[y_u == 0] - 0) ** 2)),
                Brier1=float(np.mean((p_oof[y_u == 1] - 1) ** 2)),
                Balanced_Brier=float((np.mean((p_oof[y_u == 0] - 0) ** 2) + np.mean((p_oof[y_u == 1] - 1) ** 2)) / 2.0),
                ECE=float(F.MetricUtils.ece_score(y_u, p_oof, n_bins=10)),
                NLL=float(-np.mean(y_u * np.log(np.clip(p_oof, 1e-8, 1-1e-8)) + (1-y_u)*np.log(1-np.clip(p_oof, 1e-8, 1-1e-8)))),
                TP=int((p_oof[y_u == 1] >= 0.5).sum()), FP=int((p_oof[y_u == 0] >= 0.5).sum()),
                TN=int((p_oof[y_u == 0] < 0.5).sum()), FN=int((p_oof[y_u == 1] < 0.5).sum()),
                sub_n1=sub_n1, val_n1=val_n1, test_n1=test_n1,
            ))

        # Loop over all 27 methods
        for k in METHODS_27:
            gz = fdir / f"{k}.gz"
            df = fdir / f"{k}.done"
            err_f = fdir / f"{k}.error"
            if not (gz.exists() and df.exists()):
                err_txt = err_f.read_text(encoding="utf-8", errors="replace")[:300] if err_f.exists() else "MISSING"
                task_rows.append(dict(
                    dataset=dataset_name, repeat=rep, fold=fold, method=k,
                    status="FAILED" if err_f.exists() else "MISSING", provenance=provenance_tag,
                    checkpoint_path="", seconds_total=np.nan,
                    sub_n=len(u), sub_n1=sub_n1, val_n=len(v), val_n1=val_n1, test_n=len(b), test_n1=test_n1,
                    allow_teacher_pool_gt40=allow_g0, head_eligible=head_eligible, error=err_txt
                ))
                continue

            obj = read_json_or_gz(gz)
            prob = np.asarray(obj["prob"], dtype=float)
            th = float(obj["threshold"])
            pred_saved = np.asarray(obj["prediction"], dtype=int)
            pred_re = (prob >= th).astype(int)
            assert np.array_equal(pred_saved, pred_re), f"Prediction mismatch in {dataset_name} r{rep}f{fold} {k}"
            assert len(prob) == len(y_b), f"Length mismatch in {dataset_name} r{rep}f{fold} {k}"

            lg = obj.get("log") if isinstance(obj.get("log"), dict) else {}
            winner = lg.get("winner", k)
            head_used = bool(lg.get("head", False))
            choices_keys = sorted(lg.get("choices", {}).keys()) if isinstance(lg.get("choices"), dict) else []
            cost_d = obj.get("cost") if isinstance(obj.get("cost"), dict) else {}

            m = compute_fold_metrics(y_b, prob, th, sub_pos_rate)
            m.update(
                dataset=dataset_name, repeat=rep, fold=fold, method=k,
                threshold=th, winner=winner, head_enabled=head_used,
                allow_teacher_pool_gt40=allow_g0,
                n_candidates=len(choices_keys) if choices_keys else 1,
                candidates="|".join(choices_keys) if choices_keys else k,
                seconds_total=float(obj.get("seconds_total", np.nan)),
                bytes_pickle=float(cost_d.get("bytes_pickle", np.nan)),
                single_seconds=float(cost_d.get("single_seconds", np.nan)),
                batch_seconds=float(cost_d.get("batch_seconds", np.nan)),
                full_train_s=float(cost_d["full_train_s"]) if cost_d.get("full_train_s") is not None else np.nan,
                sub_n=len(u), sub_n1=sub_n1, val_n=len(v), val_n1=val_n1, test_n=len(b), test_n1=test_n1,
                provenance=provenance_tag,
            )
            fold_metric_rows.append(m)

            task_rows.append(dict(
                dataset=dataset_name, repeat=rep, fold=fold, method=k,
                status="VERIFIED", provenance=provenance_tag,
                checkpoint_path=str(gz), seconds_total=float(obj.get("seconds_total", np.nan)),
                sub_n=len(u), sub_n1=sub_n1, val_n=len(v), val_n1=val_n1, test_n=len(b), test_n1=test_n1,
                allow_teacher_pool_gt40=allow_g0, head_eligible=head_eligible, error=""
            ))

            # Store per-sample predictions
            for sid, yt, pr, pl in zip(ids_all[b], y_b, prob, pred_re):
                pred_rows.append((dataset_name, rep, fold, k, str(sid), int(yt), float(pr), th, int(pl)))

            # Candidate & fallback log for internal RCF / control methods
            if k in INTERNAL_KEYS and isinstance(lg.get("choices"), dict):
                sel_c = lg["choices"].get(winner, {})
                cand_rows.append(dict(
                    dataset=dataset_name, repeat=rep, fold=fold, method=k,
                    sub_n=len(u), sub_n1=sub_n1, val_n=len(v), val_n1=val_n1, test_n=len(b), test_n1=test_n1,
                    allow_teacher_pool_gt40=allow_g0, head_enabled=head_used,
                    n_candidates=len(choices_keys), candidates="|".join(choices_keys),
                    winner=winner, winner_cal_applied=bool(sel_c.get("applied", False)),
                    winner_threshold=th,
                    fallback_reason=("teacher_pool_disabled_sub_min<=40" if not allow_g0 else "none") + (";head_disabled_val<60" if not head_eligible else ""),
                    MCC=m["MCC"], AP=m["AP"], Brier=m["Brier"], Brier1=m["Brier1"], Recall=m["Recall"]
                ))

            # AB04 Calibration x Threshold 2x2 on key methods
            if k in ("A", "KD_RCF", "noKD_RCF", "student", "KD", "supervised", "fixed", "ensemble"):
                if isinstance(lg.get("choices"), dict) and winner in lg["choices"]:
                    v_raw = np.asarray(lg["choices"][winner]["validation_raw"], dtype=float)
                    t_raw = np.asarray(lg["choices"][winner]["raw"], dtype=float)
                    for row22 in eval_calib_thresh_2x2(y_v, v_raw, y_b, t_raw, sub_pos_rate, prob, th):
                        row22.update(dataset=dataset_name, repeat=rep, fold=fold, method=k, winner=winner)
                        cal2x2_rows.append(row22)

            # AB03 & AB05 stage decomposition on Abalone19
            if dataset_name == "Abalone19_KEEL" and k in ("supervised", "KD", "student", "fixed", "A", "KD_RCF", "noKD_RCF"):
                z_v = np.asarray(obj["val"], dtype=float)
                z_b = np.asarray(obj["stage"], dtype=float)
                # Column 0 is raw student probability for student-based methods
                if z_v.shape[1] == 5:
                    s_v, s_b = z_v[:, 0], z_b[:, 0]
                    th_sv = float(r145_selection.grid(y_v, s_v, "MCC"))
                    ms_opt = compute_fold_metrics(y_b, s_b, th_sv, sub_pos_rate)
                    ms_05 = compute_fold_metrics(y_b, s_b, 0.5, sub_pos_rate)
                    ab_diag_rows.append(dict(
                        diag_block="AB03_raw_student" if k in ("supervised", "KD", "student") else "AB05_stage_raw_student",
                        dataset=dataset_name, repeat=rep, fold=fold,
                        component=f"{k}_raw_student_prob", weight=np.nan, threshold_val_opt=th_sv,
                        AP=ms_opt["AP"], AUC=ms_opt["AUC"],
                        MCC_val_opt=ms_opt["MCC"], Recall_val_opt=ms_opt["Recall"], pred_pos_rate_val_opt=ms_opt["pred_pos_rate"],
                        MCC_05=ms_05["MCC"], Recall_05=ms_05["Recall"], pred_pos_rate_05=ms_05["pred_pos_rate"],
                        Brier=ms_opt["Brier"], Brier0=ms_opt["Brier0"], Brier1=ms_opt["Brier1"],
                        Balanced_Brier=ms_opt["Balanced_Brier"], ECE=ms_opt["ECE"], NLL=ms_opt["NLL"],
                        TP=ms_opt["TP"], FP=ms_opt["FP"], TN=ms_opt["TN"], FN=ms_opt["FN"],
                        sub_n1=sub_n1, val_n1=val_n1, test_n1=test_n1,
                    ))
                # Final output of each stage in AB05
                ab_diag_rows.append(dict(
                    diag_block="AB05_stage_final", dataset=dataset_name, repeat=rep, fold=fold,
                    component=f"{k}_final(win={winner})", weight=np.nan, threshold_val_opt=th,
                    AP=m["AP"], AUC=m["AUC"],
                    MCC_val_opt=m["MCC"], Recall_val_opt=m["Recall"], pred_pos_rate_val_opt=m["pred_pos_rate"],
                    MCC_05=compute_fold_metrics(y_b, prob, 0.5, sub_pos_rate)["MCC"],
                    Recall_05=compute_fold_metrics(y_b, prob, 0.5, sub_pos_rate)["Recall"],
                    pred_pos_rate_05=compute_fold_metrics(y_b, prob, 0.5, sub_pos_rate)["pred_pos_rate"],
                    Brier=m["Brier"], Brier0=m["Brier0"], Brier1=m["Brier1"],
                    Balanced_Brier=m["Balanced_Brier"], ECE=m["ECE"], NLL=m["NLL"],
                    TP=m["TP"], FP=m["FP"], TN=m["TN"], FN=m["FN"],
                    sub_n1=sub_n1, val_n1=val_n1, test_n1=test_n1,
                ))

            # P2.5 Support Gate Sensitivity: G0 (frozen >40), G1 (allow=True equally on A, KD_RCF, noKD_RCF, teacher_only),
            # G2 (Guarded positive-slope Platt + allow=True, fixed pre-registered diagnostic, zero tuning)
            if k in ("A", "KD_RCF", "noKD_RCF", "teacher_only"):
                z_v = np.asarray(obj["val"], dtype=float)
                z_b = np.asarray(obj["stage"], dtype=float)
                if k == "teacher_only" and z_v.shape[1] == 4:
                    # Prepend dummy student col so selection.post indexing matches (col 1 = teacher ensemble, cols 2..4 = LR/RF/XGB)
                    z_v_pad = np.column_stack([np.full(len(z_v), np.nan), z_v])
                    z_b_pad = np.column_stack([np.full(len(z_b), np.nan), z_b])
                else:
                    z_v_pad, z_b_pad = z_v, z_b
                pool_name = "teacher_only" if k == "teacher_only" else "full"

                for gate_id, allow_flag, cal_mode, note_g in [
                    ("G0_frozen_gt40", allow_g0, "original", "Original frozen gate: allow = min(bincount(y_sub)) > 40"),
                    ("G1_teacher_pool_open", True, "original", "EXPLORATORY_ONLY: teacher candidate pool opened equally across A/KD_RCF/noKD_RCF/teacher_only"),
                    ("G2_guarded_platt_open", True, "Guarded", "EXPLORATORY_ONLY: positive-slope Guarded Platt + open teacher pool, zero tuning"),
                ]:
                    pg, thg, lgg, _ = r145_selection.post(r_obj, y_v, z_v_pad, z_b_pad, allow_flag, mode=cal_mode, pool=pool_name)
                    if gate_id == "G0_frozen_gt40":
                        # Sanity check exact replay against saved checkpoint!
                        assert float(np.max(np.abs(pg - prob))) <= 1e-12, f"G0 replay mismatch on {dataset_name} r{rep}f{fold} {k}"
                    mg = compute_fold_metrics(y_b, pg, thg, sub_pos_rate)
                    mg.update(
                        dataset=dataset_name, repeat=rep, fold=fold, method=k,
                        gate=gate_id, allow_flag=allow_flag, cal_mode=cal_mode,
                        winner=lgg["winner"], head_enabled=bool(lgg["head"]),
                        threshold=float(thg), status="EXPLORATORY_ONLY" if gate_id != "G0_frozen_gt40" else "FROZEN_BASELINE",
                        note=note_g
                    )
                    gate_rows.append(mg)

    return task_rows, fold_metric_rows, pred_rows, cand_rows, cal2x2_rows, gate_rows, ab_diag_rows


def main():
    lock = json.loads((OUT_DIR / "06_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    mam_splits = json.loads(Path(lock["mammography"]["split_manifest_file"]).read_text(encoding="utf-8"))
    ab_splits = json.loads(Path(lock["abalone19"]["split_manifest_file"]).read_text(encoding="utf-8"))

    all_tasks, all_folds, all_preds, all_cands, all_cal22, all_gates, all_ab = [], [], [], [], [], [], []

    # 1. Abalone19_KEEL (reusing 100% verified historical R145_resume_E 25x27 checkpoints + verified fresh retrain)
    print("=== [P2/P3] Processing Abalone19_KEEL (25 folds x 27 methods) ===", flush=True)
    ab_ckpt = R145_DIR / "external" / "Abalone19_KEEL"
    res_ab = collect_dataset_results("Abalone19_KEEL", ab_ckpt, ab_splits, "REUSED_VERIFIED_R145_EQUIVALENT_FRESH_DATA")
    for lst, part in zip([all_tasks, all_folds, all_preds, all_cands, all_cal22, all_gates, all_ab], res_ab):
        lst.extend(part)

    # Cross-check Abalone19 recomputed means against R153/publication/T11.csv!
    df_ab_folds = pd.DataFrame(res_ab[1])
    t11_ref = pd.read_csv(R153_DIR / "publication" / "T11.csv").set_index("method")
    ab_agg = df_ab_folds.groupby("method")[["MCC", "AP", "Brier"]].mean()
    max_mcc_diff = float(np.max(np.abs(ab_agg["MCC"] - t11_ref["MCC"])))
    max_ap_diff = float(np.max(np.abs(ab_agg["AP"] - t11_ref["AP"])))
    max_brier_diff = float(np.max(np.abs(ab_agg["Brier"] - t11_ref["Brier"])))
    print(f"  Abalone19 vs R153 T11.csv max diffs: MCC={max_mcc_diff:.2e}, AP={max_ap_diff:.2e}, Brier={max_brier_diff:.2e}", flush=True)
    assert max_mcc_diff <= 1e-12 and max_ap_diff <= 1e-12 and max_brier_diff <= 1e-12

    # 2. Mammography_OpenML (fresh R154_1 M-A 25 folds x 27 methods)
    print("=== [P1/P3] Processing Mammography_OpenML M-A (25 folds x 27 methods) ===", flush=True)
    mam_ckpt = OUT_DIR / "checkpoints" / "Mammography_OpenML"
    res_mam = collect_dataset_results("Mammography_OpenML", mam_ckpt, mam_splits, "NEW_TRAINED_R154_1_PROTOCOL_M_A")
    for lst, part in zip([all_tasks, all_folds, all_preds, all_cands, all_cal22, all_gates, all_ab], res_mam):
        lst.extend(part)

    # Save 07, 08, 09, 11, 12, 13, 14
    df_tasks = pd.DataFrame(all_tasks)
    df_folds = pd.DataFrame(all_folds)
    df_preds = pd.DataFrame(all_preds, columns=["dataset", "repeat", "fold", "method", "sample_id", "y_true", "prob", "threshold", "prediction"])
    df_cands = pd.DataFrame(all_cands)
    df_cal22 = pd.DataFrame(all_cal22)
    df_gates = pd.DataFrame(all_gates)
    df_ab = pd.DataFrame(all_ab)

    df_tasks.to_csv(OUT_DIR / "07_EXTERNAL_TASK_REGISTRY.csv", index=False, encoding="utf-8-sig")
    df_folds.to_csv(OUT_DIR / "08_EXTERNAL_FOLD_METRICS.csv.gz", index=False, compression="gzip")
    df_preds.to_csv(OUT_DIR / "09_EXTERNAL_PREDICTIONS.csv.gz", index=False, compression="gzip")
    df_cands.to_csv(OUT_DIR / "11_EXTERNAL_CANDIDATES_AND_FALLBACK.csv", index=False, encoding="utf-8-sig")
    df_ab.to_csv(OUT_DIR / "12_ABALONE_CAUSE_AND_STAGE_ANALYSIS.csv", index=False, encoding="utf-8-sig")
    df_cal22.to_csv(OUT_DIR / "13_EXTERNAL_CALIBRATION_THRESHOLD_2x2.csv", index=False, encoding="utf-8-sig")
    df_gates.to_csv(OUT_DIR / "14_SUPPORT_GATE_SENSITIVITY.csv", index=False, encoding="utf-8-sig")

    # Build 10_EXTERNAL_COMPARISON.csv (per-dataset full 27-method main comparison & attribution!)
    metric_cols = [
        "MCC", "F1", "GMean", "Accuracy", "Recall", "Specificity", "Precision",
        "AP", "AUC", "ECE", "Brier", "Brier0", "Brier1", "Balanced_Brier", "NLL", "BSS"
    ]
    comp_rows = []
    for ds_name, dsub in df_folds.groupby("dataset"):
        a_sub = dsub[dsub["method"] == "A"].set_index(["repeat", "fold"])
        # Compute per-method mean & SD, plus paired diff vs A across the 25 folds (noting folds are correlated!)
        means_mcc = dsub.groupby("method")["MCC"].mean().sort_values(ascending=False)
        ranks_mcc = {m: int(r) for r, m in enumerate(means_mcc.index, 1)}
        means_ap = dsub.groupby("method")["AP"].mean().sort_values(ascending=False)
        ranks_ap = {m: int(r) for r, m in enumerate(means_ap.index, 1)}
        means_brier = dsub.groupby("method")["Brier"].mean().sort_values(ascending=True)
        ranks_brier = {m: int(r) for r, m in enumerate(means_brier.index, 1)}

        for meth, msub in dsub.groupby("method"):
            row = dict(
                dataset=ds_name,
                protocol="M-A_5x5_balanced_group" if ds_name == "Mammography_OpenML" else "ORIGINAL_5x5_stratified",
                method=meth,
                n_folds_valid=len(msub),
                n_precision_valid=int(msub["Precision"].notna().sum()),
                MCC_rank=ranks_mcc[meth], AP_rank=ranks_ap[meth], Brier_rank=ranks_brier[meth],
            )
            for mc in metric_cols:
                vals = msub[mc].dropna()
                row[f"{mc}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{mc}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            # Paired comparison vs A across common folds
            m_idx = msub.set_index(["repeat", "fold"])
            common = a_sub.index.intersection(m_idx.index)
            if len(common):
                dmcc = (a_sub.loc[common, "MCC"] - m_idx.loc[common, "MCC"]).to_numpy()
                dap = (a_sub.loc[common, "AP"] - m_idx.loc[common, "AP"]).to_numpy()
                dbrier = (a_sub.loc[common, "Brier"] - m_idx.loc[common, "Brier"]).to_numpy()
                row["A_minus_method_MCC"] = float(np.mean(dmcc))
                row["A_wins_MCC_folds"] = int(np.sum(dmcc > 1e-12))
                row["A_ties_MCC_folds"] = int(np.sum(np.abs(dmcc) <= 1e-12))
                row["A_losses_MCC_folds"] = int(np.sum(dmcc < -1e-12))
                row["A_minus_method_AP"] = float(np.mean(dap))
                row["A_minus_method_Brier"] = float(np.mean(dbrier))
            row["mean_threshold"] = float(msub["threshold"].mean())
            row["sd_threshold"] = float(msub["threshold"].std(ddof=1)) if len(msub) > 1 else np.nan
            row["mean_pred_pos_rate"] = float(msub["pred_pos_rate"].mean())
            row["mean_seconds_total"] = float(msub["seconds_total"].mean())
            row["mean_full_train_s"] = float(msub["full_train_s"].dropna().mean()) if msub["full_train_s"].notna().any() else np.nan
            row["mean_bytes_pickle"] = float(msub["bytes_pickle"].dropna().mean()) if msub["bytes_pickle"].notna().any() else np.nan
            row["top_winner"] = str(msub["winner"].value_counts().index[0]) if len(msub) else ""
            row["note"] = "25 CV folds on 1 dataset are correlated; report mean±SD and fold W/T/L descriptively, not as 25 independent datasets."
            comp_rows.append(row)

    df_comp = pd.DataFrame(comp_rows).sort_values(["dataset", "MCC_rank"])
    df_comp.to_csv(OUT_DIR / "10_EXTERNAL_COMPARISON.csv", index=False, encoding="utf-8-sig")

    print("\n=== SUMMARY OF EXTERNAL COMPARISON (TOP 10 BY MCC PER DATASET) ===")
    for ds_name, gdf in df_comp.groupby("dataset"):
        print(f"\n--- {ds_name} (valid methods={len(gdf)}, folds per method={gdf['n_folds_valid'].min()}-{gdf['n_folds_valid'].max()}) ---")
        print(gdf[["MCC_rank", "method", "MCC_mean", "AP_mean", "AUC_mean", "F1_mean", "Recall_mean", "ECE_mean", "Brier_mean", "Brier1_mean"]].head(12).to_string(index=False))

    print("\n=== SUMMARY OF SUPPORT GATE SENSITIVITY (G0 / G1 / G2) ===")
    gs = df_gates.groupby(["dataset", "method", "gate"])[["MCC", "AP", "Brier", "Brier1", "Recall"]].mean().reset_index()
    print(gs.to_string(index=False))

    print("\n=== P2 & P3 EXTERNAL ANALYSIS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
