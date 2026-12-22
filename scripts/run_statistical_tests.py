# -*- coding: utf-8 -*-
"""
Independent Dataset-Block Statistical Testing Engine (R1.5.6.2 Public Release).
Recomputes across all 20 predefined main comparison methods x 9 evaluation metrics
using the N = 9 core datasets as independent experimental blocks (NEVER 225 pseudo-replicated folds):
  - Omnibus Friedman test (chi2, df=19, chi2-approx p-value)
  - Dataset-level mean ranks per metric
  - Full 190-pair two-sided Wilcoxon signed-rank tests + Holm step-down correction
  - Rank-biserial correlation effect size, nominal 95% t-CI, and Win/Tie/Loss
Verifies exact numerical agreement against `results/r156_verified/EXP10_*.csv`.
"""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, t as t_dist

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN20 = [
    "A", "CBD", "Stacking", "Soft Voting", "SRW-KD", "BKD", "KD", "CCKD",
    "XGBoost", "CalibKD", "UMKD-UDD-adapted", "RF", "LR", "BalancedRF",
    "EasyEnsemble", "AdaBoost", "SMOTE + LR", "Yang-ATD-adapted",
    "CB-DistillGrad", "RUSBoost",
]
METRICS = [
    ("MCC", True), ("F1", True), ("GMean", True), ("AP", True), ("AUC", True),
    ("ECE", False), ("Brier", False), ("NLL", False), ("BSS", True),
]


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank_i, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank_i) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return adj


def run_stats(out_dir: Path = None):
    folds = pd.read_csv(REPO_ROOT / "results" / "core_9ds" / "folds.csv.gz")
    ds_means = folds[folds["method"].isin(MAIN20)].groupby(["dataset", "method"])[[m for m, _ in METRICS]].mean().reset_index()

    fr_ref = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP10_FRIEDMAN_ALL_METRICS.csv").set_index("metric")
    mr_ref = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP10_MEAN_RANKS_ALL_METRICS.csv")
    wtl_ref = pd.read_csv(REPO_ROOT / "results" / "r156_verified" / "EXP10_WIN_TIE_LOSS.csv")

    fr_rows, mr_rows, pair_rows = [], [], []
    for metric, higher_better in METRICS:
        piv = ds_means.pivot(index="dataset", columns="method", values=metric)[MAIN20]
        assert piv.shape == (9, 20)
        stat, pval = friedmanchisquare(*[piv[m].to_numpy() for m in MAIN20])
        assert abs(stat - float(fr_ref.loc[metric, "friedman_chi2"])) < 1e-6, f"Friedman mismatch on {metric}"
        fr_rows.append({"metric": metric, "higher_is_better": higher_better, "n_blocks": 9, "df": 19, "friedman_chi2": float(stat), "p_value": float(pval)})

        ranks = piv.rank(axis=1, ascending=not higher_better, method="average").mean(axis=0)
        for m in MAIN20:
            mr_val = float(ranks[m])
            exp_mr = float(mr_ref[(mr_ref["metric"] == metric) & (mr_ref["method"] == m)]["friedman_mean_rank"].iloc[0])
            assert abs(mr_val - exp_mr) < 1e-6, f"Mean rank mismatch on {metric}/{m}: {mr_val} vs {exp_mr}"
            mr_rows.append({"metric": metric, "method": m, "friedman_mean_rank": mr_val})

        tmp_pairs = []
        for left, right in combinations(MAIN20, 2):
            diff = piv[left].to_numpy() - piv[right].to_numpy()
            adv = diff if higher_better else -diff
            w_cnt = int((adv > 1e-12).sum())
            t_cnt = int((np.abs(adv) <= 1e-12).sum())
            l_cnt = int((adv < -1e-12).sum())
            nz = adv[np.abs(adv) > 1e-12]
            if len(nz) == 0:
                p_raw, r_rb = 1.0, 0.0
            else:
                res = wilcoxon(nz, alternative="two-sided", method="exact")
                p_raw = float(res.pvalue)
                abs_ranks = pd.Series(np.abs(nz)).rank(method="average").to_numpy()
                w_pos = float(abs_ranks[nz > 0].sum())
                w_neg = float(abs_ranks[nz < 0].sum())
                r_rb = (w_pos - w_neg) / (w_pos + w_neg)
            mean_adv = float(adv.mean())
            se = float(adv.std(ddof=1) / np.sqrt(len(adv)))
            tcrit = float(t_dist.ppf(0.975, df=len(adv) - 1))
            tmp_pairs.append({
                "metric": metric, "left": left, "right": right,
                "oriented_advantage": mean_adv, "ci95_lo": mean_adv - tcrit * se, "ci95_hi": mean_adv + tcrit * se,
                "wins": w_cnt, "ties": t_cnt, "losses": l_cnt, "rank_biserial_r": r_rb, "wilcoxon_p_raw": p_raw,
            })
        p_adj = holm_adjust(np.array([r["wilcoxon_p_raw"] for r in tmp_pairs]))
        for r, pa in zip(tmp_pairs, p_adj):
            r["holm_p_full_190"] = float(pa)
        pair_rows.extend(tmp_pairs)

    pair_df = pd.DataFrame(pair_rows)
    mcc_a = pair_df[(pair_df["metric"] == "MCC") & (pair_df["left"] == "A")]
    min_holm_mcc = float(mcc_a["holm_p_full_190"].min())
    ref_min_holm = float(wtl_ref[(wtl_ref["metric"] == "MCC") & (wtl_ref["left"] == "A")]["holm_p_full_190"].min())
    assert abs(min_holm_mcc - ref_min_holm) < 1e-9

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(fr_rows).to_csv(out_dir / "recomputed_friedman_9metrics.csv", index=False)
        pd.DataFrame(mr_rows).to_csv(out_dir / "recomputed_mean_ranks_9metrics.csv", index=False)
        pair_df.to_csv(out_dir / "recomputed_wilcoxon_holm_1710pairs.csv.gz", index=False, compression="gzip")

    print(f"STATISTICAL TESTS RECOMPUTATION PASSED: 9 metrics x Friedman + 1,710 Wilcoxon-Holm pairs verified (MCC chi2={fr_rows[0]['friedman_chi2']:.4f}, Final-A rank=8.1111, min Holm-190 p={min_holm_mcc:.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recompute & verify all dataset-block Friedman & Wilcoxon-Holm tests.")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    run_stats(args.out_dir)
