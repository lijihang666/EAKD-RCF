# -*- coding: utf-8 -*-
"""
Self-Contained Supplementary Figures Generator (Fig. S1 - Fig. S18, incl. S2a & S2b = 19 figures, R1.5.6.2).
- Uses 100% relative repo-local paths (`results/` and `figures/source_data/`). ZERO hardcoded drive paths!
- Fixes ALL R1.5.6.2 P2 issues strictly matching frozen source code (`learning.py`, `formal_plan.py`, `selection.py`):
    1. Fig. S2a: T_FIXED = 2.0; Final-A T(H) = 1 + H^2; T_DOWN(H) = 2 - H^2;
                 T_SAT(H) = 1 + (1 - exp(-2H)) / (1 - exp(-2)) (exact curves, labels & captions).
    2. Fig. S2b: REL_FIXED = 0.275 (NOT 0.50) in labels & captions.
    3. Fig. S7b: Fixed filter bug ('by_dataset_class_H_interval') to plot REAL autograd gradient magnitudes
                 across Low_H (<0.4), Mid_H [0.4,0.7), High_H (>=0.7) for majority/minority classes (n=134,369).
    4. Fig. S10: 110 = C0 (adaptive RCF head when |D_val|>=60 & 2 classes, else fixed fusion; NO pool selection);
                 011 = fixed T = 2.0; 101 = fixed lambda = 0.275.
    5. Fig. S16: Strictly verified n = 8,180 positive records/method.
    6. Fig. S17: Strictly verified n = 25,615 negative records/method.
    7. Additional visual polishes on S1, S4 (incl. REL_FIXED & zero overlap), S5 (category colors),
       S8 (heatmap grid off), S9 (clean inset), S13 (clean label spacing), S14 (non-occluding legend).
- Exports editable vector PDF (fonttype 42), SVG (fonttype none), and 600 DPI PNG.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
RES_CORE = REPO_ROOT / "results" / "core_9ds"
RES_VER = REPO_ROOT / "results" / "r156_verified"
RES_DEV = REPO_ROOT / "results" / "historical_dev"
SDATA = REPO_ROOT / "figures" / "source_data"
DEFAULT_OUT = REPO_ROOT / "figures" / "supplementary"
sys.path.insert(0, str(HERE))

from r156_plot_style import (
    DISPLAY_NAME, SHORT_NAME, METHOD_COLOR, CAND_COLORS, WTL_COLORS,
    apply_pub_style, style_ax, save_pub_fig
)

MAIN20 = [
    "A", "CBD", "Stacking", "Soft Voting", "SRW-KD", "BKD", "KD", "CCKD",
    "XGBoost", "CalibKD", "UMKD-UDD-adapted", "RF", "LR", "BalancedRF",
    "EasyEnsemble", "AdaBoost", "SMOTE + LR", "Yang-ATD-adapted",
    "CB-DistillGrad", "RUSBoost",
]
MAIN21 = ["KD_RCF"] + MAIN20
CORE9 = ["BCWO", "Haberman", "Heart", "Hepatitis", "Mammographic", "Pima", "Sick", "WDBC", "WPBC"]


def make_s1(out_dir: Path):
    apply_pub_style()
    bd = pd.read_csv(RES_CORE / "dataset.csv")
    sub = bd[bd["method"].isin(MAIN21)].copy()
    piv_mcc = sub.pivot(index="method", columns="dataset", values="MCC").loc[MAIN21, CORE9]
    piv_mcc["Macro Mean"] = piv_mcc.mean(axis=1)
    piv_mcc = piv_mcc.sort_values("Macro Mean", ascending=False)

    fig, ax = plt.subplots(figsize=(11.8, 7.6))
    ax.grid(False)
    vals = piv_mcc.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap="YlGnBu", aspect="auto", vmin=0.15, vmax=0.98)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Matthews Correlation Coefficient (MCC)", fontsize=9.0)

    main_idx = [i for i, m in enumerate(piv_mcc.index) if m in MAIN20]
    for ci, col in enumerate(piv_mcc.columns):
        col_vals_m = piv_mcc.iloc[main_idx][col].to_numpy(dtype=float)
        uniq = np.sort(np.unique(np.round(col_vals_m, 12)))[::-1]
        best_v = uniq[0]
        sec_v = uniq[1] if len(uniq) > 1 else -999
        for ri, m in enumerate(piv_mcc.index):
            v = float(vals[ri, ci])
            txt_col = "white" if v > 0.65 else "#111111"
            is_best = (m in MAIN20) and (abs(v - best_v) <= 1e-12)
            is_sec = (m in MAIN20) and (not is_best) and (abs(v - sec_v) <= 1e-12)
            lbl = f"{v:.4f}" + ("*" if is_best else ("†" if is_sec else ""))
            ax.text(ci, ri, lbl, ha="center", va="center", fontsize=7.2,
                    fontweight="bold" if (is_best or m in ("A", "KD_RCF")) else "normal",
                    color=txt_col)

    ax.axvline(8.5, color="#111111", lw=1.6)
    ax.set_xticks(np.arange(len(piv_mcc.columns)))
    ax.set_xticklabels(piv_mcc.columns.tolist(), rotation=28, ha="right", fontsize=8.6)
    ax.set_yticks(np.arange(len(piv_mcc.index)))
    ax.set_yticklabels([DISPLAY_NAME[m] + (" [ctrl]" if m == "KD_RCF" else "") for m in piv_mcc.index], fontsize=8.3)
    for lbl, m in zip(ax.get_yticklabels(), piv_mcc.index):
        if m == "A": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["A"])
        elif m == "KD_RCF": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["KD_RCF"])
    ax.set_title("Per-Dataset MCC Heatmap across 9 Core Datasets (20 Main Methods + KD + RCF Control)", pad=10)
    fig.text(0.12, 0.01, "* Best and † second-best among the 20 predefined main comparison methods (computed on unrounded means). KD + RCF shown as attribution control.",
             fontsize=7.6, color="#334155")
    save_pub_fig(fig, out_dir / "FigS01_dataset_performance_heatmap")


def make_s2a(out_dir: Path):
    """R1.5.6.2 FIXED: Exact frozen learning.py temperature definitions & curves."""
    apply_pub_style()
    t07 = pd.read_csv(RES_CORE / "T07.csv")
    t_names = {
        "A": r"EAKD-RCF ($T(H)=1+H^2$, $\gamma=2.0$)",
        "011": "Fixed T = 2.0 (011)",
        "T_MEAN_FIXED": "Mean-matched fixed T",
        "T_CLASS_ENTROPY": "Class-normalized entropy T",
        "T_DOWN": r"Decreasing $T_{\mathrm{DOWN}}(H)=2-H^2$",
        "T_SAT": r"Saturating $T_{\mathrm{SAT}}(H)$",
    }
    t07["label"] = t07["method"].map(lambda x: t_names.get(x, x))
    t07 = t07.sort_values("MCC", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    style_ax(ax1, grid_axis="x")
    y = np.arange(len(t07))
    cols = [METHOD_COLOR["A"] if m == "A" else ("#1565C0" if m == "T_MEAN_FIXED" else "#64748B") for m in t07["method"]]
    ax1.barh(y, t07["MCC"], height=0.58, color=cols, alpha=0.88, edgecolor="#111111", lw=0.6)
    for yi, r in t07.iterrows():
        ax1.text(r["MCC"] + 0.001, yi, f"{r['MCC']:.4f} (Brier {r['Brier']:.4f})", va="center", ha="left",
                 fontsize=7.6, fontweight="bold" if r["method"] == "A" else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels(t07["label"].tolist(), fontsize=8.0)
    ax1.set_xlim(0.585, 0.635)
    ax1.set_xlabel("Macro-Averaged MCC across 9 Core Datasets")
    ax1.set_title("(a) Six formal temperature mechanisms (225 folds each)", loc="left", pad=8)

    # Panel (b): Exact frozen learning.py L92-95 formulas!
    style_ax(ax2)
    h = np.linspace(0.0, 1.0, 250)
    t_inc = 1.0 + h ** 2
    t_fix = np.full_like(h, 2.0)
    t_down = 2.0 - h ** 2
    t_sat = 1.0 + (1.0 - np.exp(-2.0 * h)) / (1.0 - np.exp(-2.0))
    # Empirical dataset-mean T across 108,130 OOF records = 1.2414 (mean-matched fixed T illustration)
    t_mean_ref = np.full_like(h, 1.2414)

    ax2.plot(h, t_inc, color=METHOD_COLOR["A"], lw=2.3, label=r"Frozen Final-A: $T(H)=1+H^2$")
    ax2.plot(h, t_fix, color="#475569", lw=1.6, ls="--", label=r"Fixed $T=2.0$ (011)")
    ax2.plot(h, t_mean_ref, color="#1565C0", lw=1.5, ls=":", label=r"Mean-matched fixed $T$ (fold-specific)")
    ax2.plot(h, t_down, color="#EF6C00", lw=1.6, ls="-.", label=r"Decreasing $T_{\mathrm{DOWN}}(H)=2-H^2$")
    ax2.plot(h, t_sat, color="#00838F", lw=1.6, ls=(0, (3, 1, 1, 1)),
             label=r"Saturating $T_{\mathrm{SAT}}(H)=1+\frac{1-e^{-2H}}{1-e^{-2}}$")
    ax2.set_xlim(0, 1.02)
    ax2.set_ylim(0.92, 2.12)
    ax2.set_xlabel("Normalized Teacher Entropy, H")
    ax2.set_ylabel("Distillation Temperature, T(H)")
    ax2.set_title("(b) Exact frozen temperature curves (learning.py)", loc="left", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.4, framealpha=0.96)

    save_pub_fig(fig, out_dir / "FigS02a_temperature_mechanisms")


def make_s2b(out_dir: Path):
    """R1.5.6.2 FIXED: REL_FIXED = 0.275 (NOT 0.50)."""
    apply_pub_style()
    t08 = pd.read_csv(RES_CORE / "T08.csv")
    r_names = {
        "A": r"Global reliability $\bar{\lambda}$ (Final-A)",
        "101": r"Fixed $\lambda = 0.275$ (101, REL_FIXED)",
        "REL_BALANCED": "Class-balanced reliability",
        "REL_CONDITIONAL": "Class-conditional reliability",
    }
    t08["label"] = t08["method"].map(lambda x: r_names.get(x, x))
    t08 = t08.sort_values("MCC", ascending=True).reset_index(drop=True)

    t16 = pd.read_csv(RES_DEV / "T16_historical_dev_R146_R151_SEPARATED.csv")
    r146 = t16[t16["source"].astype(str).str.contains("R146", na=False)].head(8).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.36)

    style_ax(ax1, grid_axis="x")
    y1 = np.arange(len(t08))
    cols1 = [METHOD_COLOR["A"] if m == "A" else "#1565C0" for m in t08["method"]]
    ax1.barh(y1, t08["MCC"], height=0.52, color=cols1, alpha=0.88, edgecolor="#111111", lw=0.6)
    for yi, r in t08.iterrows():
        ax1.text(r["MCC"] + 0.0008, yi, f"{r['MCC']:.4f} (Brier1 {r['Brier1']:.4f})", va="center", ha="left",
                 fontsize=7.7, fontweight="bold" if r["method"] == "A" else "normal")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(t08["label"].tolist(), fontsize=8.1)
    ax1.set_xlim(0.595, 0.630)
    ax1.set_xlabel("Macro-Averaged MCC (Formal 9 Datasets, 225 Folds)")
    ax1.set_title("(a) Formal reliability mechanisms (9 core datasets)", loc="left", pad=8)

    style_ax(ax2, grid_axis="x")
    if len(r146) > 0:
        r146_s = r146.sort_values("MCC", ascending=True).reset_index(drop=True)
        y2 = np.arange(len(r146_s))
        sc_lbl = [str(s).replace("('", "").replace("')", "").replace("', '", " | ")[:28] for s in r146_s["scope"]]
        ax2.barh(y2, r146_s["MCC"], height=0.58, color="#64748B", alpha=0.82, edgecolor="#111111", lw=0.5)
        for yi, r in r146_s.iterrows():
            ax2.text(r["MCC"] + 0.002, yi, f"{r['MCC']:.4f} (n={int(r['rows'])})", va="center", ha="left", fontsize=7.4)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(sc_lbl, fontsize=7.6)
        ax2.set_xlim(float(r146_s["MCC"].min()) - 0.03, float(r146_s["MCC"].max()) + 0.065)
    ax2.set_xlabel("MCC (Development Subset — Non-Formal Reference)")
    ax2.set_title("(b) R146 historical development exploration (separate protocol)", loc="left", pad=8)

    save_pub_fig(fig, out_dir / "FigS02b_reliability_mechanisms")


def make_s3(out_dir: Path):
    apply_pub_style()
    diag = pd.read_csv(RES_VER / "EXP06_EXTERNAL_FAILURE_DIAGNOSTICS.csv")
    ab2 = diag[diag["diagnostic_group"] == "AB02_teacher"].copy()
    c22 = diag[(diag["diagnostic_group"] == "CALIBRATION_THRESHOLD_2x2") & (diag["dataset"] == "Abalone19_KEEL")].copy()
    g012 = diag[(diag["diagnostic_group"] == "SUPPORT_GATE_G0_G1_G2") & (diag["dataset"] == "Abalone19_KEEL")].copy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.9))
    fig.subplots_adjust(wspace=0.34)

    style_ax(ax1, grid_axis="x")
    ab2_s = ab2.sort_values("AUC", ascending=True).reset_index(drop=True)
    y1 = np.arange(len(ab2_s))
    ax1.barh(y1 + 0.16, ab2_s["AUC"], height=0.30, color="#1565C0", alpha=0.88, edgecolor="#111", lw=0.4, label="ROC-AUC")
    ax1.barh(y1 - 0.16, ab2_s["MCC"], height=0.30, color="#C62828", alpha=0.88, edgecolor="#111", lw=0.4, label="MCC")
    for yi, r in ab2_s.iterrows():
        ax1.text(r["AUC"] + 0.015, yi + 0.16, f"{r['AUC']:.3f}", va="center", fontsize=7.0)
        ax1.text(max(0.0, r["MCC"]) + 0.015, yi - 0.16, f"{r['MCC']:.3f}", va="center", fontsize=7.0)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([s.replace("teacher_", "") for s in ab2_s["method_or_component"]], fontsize=7.5)
    ax1.set_xlim(0.0, 1.02)
    ax1.set_xlabel("25-Fold Mean Score")
    ax1.set_title("(a) Abalone19 teacher ranking vs. MCC", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=7.5)

    style_ax(ax2, grid_axis="y")
    c22_a = c22[c22["method_or_component"] == "A"].copy().reset_index(drop=True)
    if len(c22_a) > 0:
        x2 = np.arange(len(c22_a))
        ax2.bar(x2 - 0.18, c22_a["MCC"], width=0.34, color=METHOD_COLOR["A"], edgecolor="#111", lw=0.5, label="MCC")
        ax2.bar(x2 + 0.18, c22_a["Brier1"], width=0.34, color="#6A1B9A", alpha=0.82, edgecolor="#111", lw=0.5, label="Brier1 (lower better)")
        for xi, r in c22_a.iterrows():
            ax2.text(xi - 0.18, r["MCC"] + 0.02, f"{r['MCC']:.3f}", ha="center", va="bottom", fontsize=7.0)
            ax2.text(xi + 0.18, r["Brier1"] + 0.02, f"{r['Brier1']:.3f}", ha="center", va="bottom", fontsize=7.0)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([c.replace(" | ", "\n").replace("_", " ") for c in c22_a["condition"]], fontsize=6.9, rotation=20, ha="right")
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("25-Fold Mean Value")
    ax2.set_title("(b) Cal × Threshold 2×2 [EXPLORATORY]", loc="left", pad=8)
    ax2.legend(loc="upper right", fontsize=7.2)

    style_ax(ax3, grid_axis="y")
    g_meths = [m for m in ["A", "KD_RCF", "noKD_RCF", "teacher_only"] if m in g012["method_or_component"].unique()]
    conds = sorted(g012["condition"].unique())
    x3 = np.arange(len(g_meths))
    w3 = 0.24
    c_cols = ["#64748B", "#1565C0", "#6A1B9A"]
    for ci_k, cond in enumerate(conds[:3]):
        vals = [float(g012[(g012["method_or_component"] == m) & (g012["condition"] == cond)]["MCC"].mean()) for m in g_meths]
        ax3.bar(x3 + (ci_k - 1) * w3, vals, width=w3, color=c_cols[ci_k % 3], edgecolor="#111", lw=0.45, label=cond[:22])
        for xi, v in enumerate(vals):
            ax3.text(xi + (ci_k - 1) * w3, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=45)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([SHORT_NAME.get(m, m) for m in g_meths], fontsize=7.8, rotation=20, ha="right")
    ax3.set_ylim(0, max(0.11, float(g012["MCC"].max()) + 0.03) if len(g012) else 0.12)
    ax3.set_ylabel("25-Fold Mean MCC")
    ax3.set_title("(c) Support gate G0/G1/G2 [EXPLORATORY]", loc="left", pad=8)
    ax3.legend(loc="upper right", fontsize=6.8)

    save_pub_fig(fig, out_dir / "FigS03_external_failure_and_support_diagnostics")


def make_s4(out_dir: Path):
    """R1.5.6.2 POLISHED: Plots all 3 real branches (A, KD_RCF, REL_FIXED) with zero overlapping annotations."""
    apply_pub_style()
    deg = pd.read_csv(RES_VER / "EXP08_TEACHER_DEGRADATION.csv")
    noi = pd.read_csv(RES_VER / "EXP08_LABEL_NOISE.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.subplots_adjust(wspace=0.28)

    br_meta = [
        ("A", "EAKD-RCF", METHOD_COLOR["A"], "*", "-", 8.5),
        ("KD_RCF", "KD + RCF", METHOD_COLOR["KD_RCF"], "D", "--", 6.0),
        ("REL_FIXED", "REL_FIXED (λ=0.275)", "#00838F", "s", "-.", 5.8),
    ]
    # Explicit clean offsets per (panel, branch, rate%) to prevent ANY number collision
    off_deg = {
        ("A", 5): (0, -13), ("A", 10): (0, -13), ("A", 20): (0, -13),
        ("KD_RCF", 5): (0, 8), ("KD_RCF", 10): (0, 8), ("KD_RCF", 20): (-6, 7),
        ("REL_FIXED", 5): (14, -10), ("REL_FIXED", 10): (12, 6), ("REL_FIXED", 20): (0, 8),
    }
    off_noi = {
        ("A", 5): (0, 8), ("A", 10): (0, 8), ("A", 20): (0, -13),
        ("KD_RCF", 5): (18, -3), ("KD_RCF", 10): (16, -9), ("KD_RCF", 20): (0, 8),
        ("REL_FIXED", 5): (0, -14), ("REL_FIXED", 10): (-16, -9), ("REL_FIXED", 20): (-18, 4),
    }

    for ax, df, title, offsets, ylims in [
        (ax1, deg, "(a) Teacher degradation (corrected 60 tasks, 119 flips)", off_deg, (0.889, 0.9045)),
        (ax2, noi, "(b) Training label-noise robustness (5%, 10%, 20%)", off_noi, (0.795, 0.890)),
    ]:
        style_ax(ax)
        for br, lbl, col, mk, ls, ms in br_meta:
            g = df[df["branch"] == br].sort_values("rate")
            if len(g) == 0:
                continue
            ax.plot(g["rate"] * 100.0, g["MCC_mean"], marker=mk, markersize=ms, color=col, lw=1.9, ls=ls, label=lbl)
            for _, r in g.iterrows():
                rp = int(round(r["rate"] * 100.0))
                dx, dy = offsets.get((br, rp), (0, 7))
                ax.annotate(f"{r['MCC_mean']:.4f}", (r["rate"] * 100.0, r["MCC_mean"]),
                            xytext=(dx, dy), textcoords="offset points",
                            ha="center", fontsize=7.2, color=col, fontweight="bold" if br == "A" else "normal",
                            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86), zorder=6)
        ax.set_xticks([5, 10, 20])
        ax.set_xticklabels(["5%", "10%", "20%"])
        ax.set_xlim(3.0, 22.0)
        ax.set_ylim(ylims)
        ax.set_xlabel("Perturbation Rate (%)")
        ax.set_ylabel("Mean MCC across Matched Perturbation Folds")
        ax.set_title(title, loc="left", pad=8)
        ax.legend(loc="lower left", fontsize=7.8)

    save_pub_fig(fig, out_dir / "FigS04_teacher_degradation_and_label_noise")


def make_s5(out_dir: Path):
    """R1.5.6.2 POLISHED: Exact category color map matching EXP08_HYPERPARAMETER_SENSITIVITY.csv."""
    apply_pub_style()
    hp = pd.read_csv(RES_VER / "EXP08_HYPERPARAMETER_SENSITIVITY.csv")

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    style_ax(ax, grid_axis="x")
    hp_s = hp.sort_values("MCC_mean", ascending=True).reset_index(drop=True)
    y = np.arange(len(hp_s))
    cat_col = {
        "Default": METHOD_COLOR["A"],
        "Student_Capacity": "#1565C0",
        "Gamma_Tau_Grid": "#00838F",
        "RCF_Alpha_Bounds": "#EF6C00",
    }
    cols = [cat_col.get(c, "#64748B") for c in hp_s["category"]]
    ax.barh(y, hp_s["MCC_mean"], height=0.64, color=cols, alpha=0.88, edgecolor="#111111", lw=0.5)
    def_mcc = float(hp[hp["variant"] == "A_default"]["MCC_mean"].iloc[0])
    ax.axvline(def_mcc, color=METHOD_COLOR["A"], ls="--", lw=1.2, label=f"Frozen Final-A default ({def_mcc:.4f})")
    for yi, r in hp_s.iterrows():
        ax.text(r["MCC_mean"] + 0.001, yi, f"{r['MCC_mean']:.4f} ({r['MCC_delta_vs_default']:+.4f})",
                va="center", ha="left", fontsize=7.4, fontweight="bold" if r["variant"] == "A_default" else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['variant']}  [{r['category'].replace('_', ' ')}]" for _, r in hp_s.iterrows()], fontsize=7.9)
    ax.set_xlim(float(hp_s["MCC_mean"].min()) - 0.02, float(hp_s["MCC_mean"].max()) + 0.032)
    ax.set_xlabel("Matched 40-Fold Mean MCC (Hepatitis, Sick, WDBC, WPBC)")
    ax.set_title("Hyperparameter Sensitivity across Capacity, (γ, τ) Grid, and RCF Alpha Bounds", pad=8)
    present_cats = [k for k in cat_col if k in set(hp_s["category"])]
    leg = [Patch(facecolor=cat_col[k], edgecolor="#111", lw=0.4, label=k.replace("_", " ")) for k in present_cats]
    ax.legend(handles=leg, loc="lower right", fontsize=7.8)
    save_pub_fig(fig, out_dir / "FigS05_parameter_sensitivity")


def make_s6(out_dir: Path):
    apply_pub_style()
    fresh = pd.read_csv(RES_VER / "EXP09_MATCHED_CPU_BENCHMARK.csv")
    branch = pd.read_csv(RES_VER / "EXP09_DEPLOYMENT_BRANCH_COST.csv")

    m_order = ["LR", "XGBoost", "Soft Voting", "Stacking", "CBD", "KD", "ensemble", "teacher_only", "KD_RCF", "A"]
    f_agg = fresh.groupby("method")[[
        "shared_teacher_s", "student_or_base_train_s", "fusion_head_train_s",
        "cal_and_threshold_s", "candidate_selection_s", "standalone_full_train_s",
        "shared_teacher_incremental_s", "single_infer_ms", "deployed_pickle_bytes"
    ]].mean().loc[m_order].reset_index()
    f_agg["post_s"] = f_agg["fusion_head_train_s"] + f_agg["cal_and_threshold_s"] + f_agg["candidate_selection_s"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 5.1))
    fig.subplots_adjust(wspace=0.34)

    style_ax(ax1, grid_axis="x")
    y1 = np.arange(len(f_agg))
    ax1.barh(y1, f_agg["shared_teacher_s"], height=0.60, color="#94A3B8", edgecolor="#111", lw=0.45, label="Shared M13 teachers (s)")
    ax1.barh(y1, f_agg["student_or_base_train_s"], left=f_agg["shared_teacher_s"], height=0.60, color="#1565C0", edgecolor="#111", lw=0.45, label="Base/Student train (s)")
    ax1.barh(y1, f_agg["post_s"], left=f_agg["shared_teacher_s"] + f_agg["student_or_base_train_s"], height=0.60, color="#C62828", edgecolor="#111", lw=0.45, label="Fusion + Cal/Th + Sel (s)")
    for yi, r in f_agg.iterrows():
        ax1.text(r["standalone_full_train_s"] + 2.0, yi, f"{r['standalone_full_train_s']:.1f}s (post {r['post_s']:.3f}s)",
                 va="center", fontsize=7.0, fontweight="bold" if r["method"] in ("A", "KD_RCF") else "normal")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([SHORT_NAME[m] for m in f_agg["method"]], fontsize=7.9)
    ax1.set_xlim(0, 198)
    ax1.set_xlabel("Matched Single-Thread CPU Train Time (s)")
    ax1.set_title("(a) Fresh CPU benchmark (WDBC/Hep/Sick)", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=6.9)

    style_ax(ax2)
    for _, r in f_agg.iterrows():
        m = r["method"]
        kb = r["deployed_pickle_bytes"] / 1024.0
        ms = r["single_infer_ms"]
        col = METHOD_COLOR.get(m, "#475569")
        mk = "*" if m == "A" else ("D" if m == "KD_RCF" else ("s" if m == "KD" else "o"))
        ax2.scatter(kb, ms, s=110 if m == "A" else 55, color=col, marker=mk, edgecolor="#111", lw=0.6, zorder=5)
    off_b = {
        "LR": (6, -3), "XGBoost": (6, 2), "CBD": (6, 8), "KD": (6, -9),
        "Soft Voting": (-68, -11), "Stacking": (-52, 8),
        "KD_RCF": (-50, -11), "A": (-55, 2), "teacher_only": (-66, 7), "ensemble": (-78, -5),
    }
    for _, r in f_agg.iterrows():
        m = r["method"]
        dx, dy = off_b.get(m, (5, 4))
        ax2.annotate(SHORT_NAME[m], (r["deployed_pickle_bytes"] / 1024.0, r["single_infer_ms"]),
                     xytext=(dx, dy), textcoords="offset points", fontsize=7.1,
                     fontweight="bold" if m in ("A", "KD_RCF", "KD") else "normal",
                     color=METHOD_COLOR[m] if m in ("A", "KD_RCF", "KD") else "#111")
    ax2.set_xscale("log")
    ax2.set_ylim(-2, 128)
    ax2.set_xlabel("Deployed Pickle Size (KB, log scale)")
    ax2.set_ylabel("Single-Sample Inference Latency (ms)")
    ax2.set_title("(b) Deployment latency vs. size (Fresh CPU)", loc="left", pad=8)

    style_ax(ax3, grid_axis="x")
    br_s = branch.sort_values("mean_single_infer_ms", ascending=True).reset_index(drop=True)
    y3 = np.arange(len(br_s))
    b_cols = [CAND_COLORS["Fixed fusion"] if w == "fixed" else (CAND_COLORS["Adaptive fusion"] if w == "rcf" else CAND_COLORS["Teacher-related"]) for w in br_s["winner"]]
    ax3.barh(y3, br_s["mean_single_infer_ms"], height=0.58, color=b_cols, alpha=0.88, edgecolor="#111", lw=0.5)
    for yi, r in br_s.iterrows():
        ax3.text(r["mean_single_infer_ms"] + 0.3, yi, f"{r['mean_single_infer_ms']:.2f} ms ({int(r['n_folds'])}/225)",
                 va="center", fontsize=7.2)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(br_s["winner"].tolist(), fontsize=7.9)
    ax3.set_xlim(0, float(br_s["mean_single_infer_ms"].max()) * 1.48)
    ax3.set_xlabel("Historical 225-Fold Mean Inference (ms)")
    ax3.set_title("(c) Historical Final-A branch latency (separate)", loc="left", pad=8)

    save_pub_fig(fig, out_dir / "FigS06_computational_efficiency")


def make_s7(out_dir: Path):
    """
    R1.5.6.2 FIXED: Panel (b) previously filtered for non-existent 'by_H_interval_class',
    leaving Panel (b) blank! Now reads real 'by_dataset_class_H_interval' rows (13 real strata,
    134,369 batch autograd records) and aggregates cleanly by (H_interval, cls) weighted by
    n_batch_records, displaying real BCE/KL/Brier magnitudes on log scale!
    """
    apply_pub_style()
    gr = pd.read_csv(RES_VER / "EXP05_GRADIENT_COMPONENTS.csv")
    by_dc = gr[gr["summary_level"] == "by_dataset_class"].copy()
    by_dch = gr[gr["summary_level"] == "by_dataset_class_H_interval"].copy()
    assert len(by_dc) == 8 and len(by_dch) > 0, f"Unexpected EXP05_GRADIENT_COMPONENTS shape: {len(by_dc)}, {len(by_dch)}"

    # Aggregate real autograd magnitudes across datasets by (H_interval, cls), weighted by n_batch_records
    h_order = ["Low_H (<0.4)", "Mid_H [0.4,0.7)", "High_H (>=0.7)"]
    agg_rows = []
    for h_iv in h_order:
        for cls_v in [0, 1]:
            sub = by_dch[(by_dch["H_interval"] == h_iv) & (by_dch["cls"] == cls_v)]
            assert len(sub) > 0, f"Missing gradient interval {(h_iv, cls_v)}"
            w = sub["n_batch_records"].to_numpy(dtype=float)
            agg_rows.append({
                "H_interval": h_iv,
                "cls": cls_v,
                "n_batch_records": int(w.sum()),
                "n_datasets": int(sub["dataset"].nunique()),
                "bce_abs_grad_mean": float(np.average(sub["bce_abs_grad_mean"], weights=w)),
                "kd_abs_grad_mean": float(np.average(sub["kd_abs_grad_mean"], weights=w)),
                "brier_abs_grad_mean": float(np.average(sub["brier_abs_grad_mean"], weights=w)),
            })
    by_h = pd.DataFrame(agg_rows)
    # Persist updated source CSV cleanly if writing inside repo
    if (SDATA).exists():
        by_h.to_csv(SDATA / "FigS07b_gradients_by_entropy_interval.csv", index=False, encoding="utf-8-sig")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.subplots_adjust(wspace=0.30)

    style_ax(ax1, grid_axis="y")
    by_dc["lbl"] = by_dc["dataset"] + "\n" + np.where(by_dc["cls"] == 1, "y=1 (Min)", "y=0 (Maj)")
    x1 = np.arange(len(by_dc))
    b_sh = by_dc["bce_grad_share_pct"].to_numpy()
    k_sh = by_dc["kd_grad_share_pct"].to_numpy()
    r_sh = by_dc["brier_grad_share_pct"].to_numpy()
    ax1.bar(x1, b_sh, width=0.62, color="#1565C0", edgecolor="#111", lw=0.45, label="BCE gradient share (%)")
    ax1.bar(x1, k_sh, bottom=b_sh, width=0.62, color="#C62828", edgecolor="#111", lw=0.45, label="Temp-scaled KL share (%)")
    ax1.bar(x1, r_sh, bottom=b_sh + k_sh, width=0.62, color="#F9A825", edgecolor="#111", lw=0.45, label="Brier gradient share (%)")
    for xi, (bv, kv, rv) in enumerate(zip(b_sh, k_sh, r_sh)):
        ax1.text(xi, bv / 2, f"{bv:.1f}%", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
        ax1.text(xi, bv + kv / 2, f"{kv:.1f}%", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(by_dc["lbl"].tolist(), fontsize=7.3, rotation=28, ha="right")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Mean Absolute Gradient Share (%)")
    ax1.set_title("(a) Autograd component shares across 4 datasets (n=134,369)", loc="left", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7.5)

    # Panel (b): REAL autograd magnitudes by class and entropy regime (log scale)
    style_ax(ax2, grid_axis="y")
    x2 = np.arange(len(h_order))
    for cls_v, ls, tag, ms in [(1, "-", "Minority (y=1)", 6.5), (0, "--", "Majority (y=0)", 5.5)]:
        sub_c = by_h[by_h["cls"] == cls_v].set_index("H_interval").loc[h_order]
        ax2.plot(x2, sub_c["bce_abs_grad_mean"], marker="o", markersize=ms, color="#1565C0", ls=ls, lw=1.8, label=f"BCE — {tag}")
        ax2.plot(x2, sub_c["kd_abs_grad_mean"], marker="s", markersize=ms, color="#C62828", ls=ls, lw=1.8, label=f"KL — {tag}")
        ax2.plot(x2, sub_c["brier_abs_grad_mean"], marker="^", markersize=ms, color="#D97706", ls=ls, lw=1.7, label=f"Brier — {tag}")
    ax2.set_yscale("log")
    ax2.set_ylim(2e-6, 1.5e-2)
    ax2.set_xlim(-0.22, 2.22)
    ax2.set_xticks(x2)
    # Include exact total batch record count per regime in tick label
    xt_lbls = []
    for h_iv in h_order:
        nb = int(by_h.loc[by_h["H_interval"] == h_iv, "n_batch_records"].sum())
        xt_lbls.append(f"{h_iv}\n(n={nb:,})")
    ax2.set_xticklabels(xt_lbls, fontsize=7.8)
    ax2.set_xlabel("Entropy Regime (Weighted Mean across Recorded Datasets)")
    ax2.set_ylabel(r"Mean $|\partial\mathcal{L}/\partial z|$ Magnitude (log scale)")
    ax2.set_title("(b) Real autograd magnitudes by class and entropy regime", loc="left", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=7.3)

    save_pub_fig(fig, out_dir / "FigS07_entropy_reliability_and_gradients")


def make_s8(out_dir: Path):
    apply_pub_style()
    mr = pd.read_csv(RES_VER / "EXP10_MEAN_RANKS_ALL_METRICS.csv")
    es = pd.read_csv(RES_VER / "EXP10_EFFECT_SIZE_AND_CI.csv")
    es_mcc = es[(es["metric"] == "MCC") & (es["left"] == "A")].sort_values("oriented_advantage_left", ascending=True).reset_index(drop=True)

    piv_r = mr.pivot(index="method", columns="metric", values="friedman_mean_rank")
    m_cols = ["MCC", "F1", "GMean", "AP", "AUC", "ECE", "Brier", "NLL", "BSS"]
    piv_r = piv_r.loc[MAIN20, m_cols]
    piv_r = piv_r.loc[piv_r["MCC"].sort_values().index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.8), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.35)

    ax1.grid(False)
    vals = piv_r.to_numpy(dtype=float)
    im = ax1.imshow(vals, cmap="YlGnBu_r", aspect="auto", vmin=2.0, vmax=19.5)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.032, pad=0.02)
    cbar.set_label("Friedman Mean Rank (lower is better)", fontsize=8.5)
    for ri, m in enumerate(piv_r.index):
        for ci, c in enumerate(m_cols):
            v = float(vals[ri, ci])
            ax1.text(ci, ri, f"{v:.1f}", ha="center", va="center", fontsize=7.0,
                     color="white" if v < 8.5 else "#111111",
                     fontweight="bold" if m == "A" else "normal")
    ax1.set_xticks(np.arange(len(m_cols)))
    ax1.set_xticklabels(m_cols, fontsize=8.3, rotation=25, ha="right")
    ax1.set_yticks(np.arange(len(piv_r.index)))
    ax1.set_yticklabels([SHORT_NAME[m] for m in piv_r.index], fontsize=8.0)
    for lbl, m in zip(ax1.get_yticklabels(), piv_r.index):
        if m == "A": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["A"])
    ax1.set_title("(a) Friedman mean ranks across all 9 metrics (N = 9 blocks)", loc="left", pad=8)

    style_ax(ax2, grid_axis="x")
    y2 = np.arange(len(es_mcc))
    ax2.axvline(0.0, color="#111111", ls="--", lw=1.0)
    for yi, r in es_mcc.iterrows():
        adv = float(r["oriented_advantage_left"])
        lo, hi = float(r["ci95_lo"]), float(r["ci95_hi"])
        col = METHOD_COLOR["A"] if adv >= 0 else "#6A1B9A"
        ax2.plot([lo, hi], [yi, yi], color=col, lw=1.6)
        ax2.scatter([adv], [yi], s=36, color=col, edgecolor="#111", lw=0.5, zorder=4)
        ax2.text(hi + 0.004, yi, f"{adv:+.4f}", va="center", ha="left", fontsize=7.2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"vs. {SHORT_NAME[m]}" for m in es_mcc["right"]], fontsize=8.0)
    ax2.set_xlim(-0.08, 0.25)
    ax2.set_xlabel("Paired Dataset-Mean MCC Difference (EAKD-RCF − Comparator, 95% CI)")
    ax2.set_title("(b) Paired MCC differences with 95% t-CIs (Holm-190: all ns)", loc="left", pad=8)

    save_pub_fig(fig, out_dir / "FigS08_dataset_block_statistical_analysis")


def make_s9(out_dir: Path):
    apply_pub_style()
    cal = pd.read_csv(RES_VER / "EXP07_CALIBRATION_BIN_DATA.csv")
    hist = pd.read_csv(RES_VER / "EXP07_PROBABILITY_HISTOGRAM_DATA.csv")

    ds_list = [
        ("Mammographic", "(a) Mammographic (Core, IR = 1.15)", None),
        ("Sick", "(b) Sick (Core, IR = 15.32)", (0.0, 0.25, 0.0, 0.25)),
        ("Mammography_OpenML", "(c) Mammography_OpenML (External, IR = 42.01)", (0.0, 0.22, 0.0, 0.22)),
        ("Abalone19_KEEL", "(d) Abalone19_KEEL (External, IR = 129.44)", (0.0, 0.12, 0.0, 0.12)),
    ]
    meth8 = ["A", "KD_RCF", "KD", "CBD", "Stacking", "ensemble", "Soft Voting", "XGBoost"]
    styles = {
        "A": ("-", "o", 2.2, 5.5),
        "KD_RCF": ("--", "D", 1.8, 4.6),
        "KD": ("-.", "s", 1.6, 4.4),
        "CBD": (":", "^", 1.4, 4.2),
        "Stacking": ("-", "v", 1.3, 4.0),
        "ensemble": ("--", "P", 1.3, 4.0),
        "Soft Voting": ("-.", "X", 1.2, 3.8),
        "XGBoost": (":", "h", 1.2, 3.8),
    }

    fig = plt.figure(figsize=(14.4, 10.6))
    outer = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.25)

    for idx, (ds, title, zoom_box) in enumerate(ds_list):
        sub_gs = outer[idx // 2, idx % 2].subgridspec(2, 1, height_ratios=[3.3, 1.0], hspace=0.08)
        ax_top = fig.add_subplot(sub_gs[0])
        ax_bot = fig.add_subplot(sub_gs[1], sharex=ax_top)

        style_ax(ax_top)
        ax_top.plot([0, 1], [0, 1], color="#111111", ls="--", lw=1.0, alpha=0.85, label="Perfect calibration")

        c_ds = cal[cal["dataset"] == ds]
        for m in meth8:
            g = c_ds[(c_ds["method"] == m) & (c_ds["n_total"] > 0)].sort_values("bin_idx")
            if len(g) == 0:
                continue
            ls, mk, lw, ms = styles[m]
            col = METHOD_COLOR.get(m, "#475569")
            xs = np.full(10, np.nan); ys = np.full(10, np.nan)
            for _, r in g.iterrows():
                bi = int(r["bin_idx"]); xs[bi] = float(r["mean_pred_prob"]); ys[bi] = float(r["obs_pos_freq"])
            ax_top.plot(xs, ys, ls=ls, marker=mk, lw=lw, markersize=ms, color=col,
                        alpha=0.95 if m in ("A", "KD_RCF") else 0.78, label=SHORT_NAME[m], zorder=5 if m == "A" else 3)

        ax_top.set_xlim(-0.02, 1.02)
        ax_top.set_ylim(-0.03, 1.05)
        ax_top.set_ylabel("Observed Positive Frequency")
        ax_top.set_title(title, loc="left", pad=7)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        if zoom_box is not None:
            x0, x1, y0, y1 = zoom_box
            axins = ax_top.inset_axes([0.11, 0.56, 0.38, 0.39])
            style_ax(axins)
            axins.set_facecolor("#FAFBFC")
            axins.plot([x0, x1], [y0, y1], color="#111", ls="--", lw=0.8)
            for m in meth8:
                g = c_ds[(c_ds["method"] == m) & (c_ds["n_total"] > 0)].sort_values("bin_idx")
                ls, mk, lw, ms = styles[m]
                xs = np.full(10, np.nan); ys = np.full(10, np.nan)
                for _, r in g.iterrows():
                    bi = int(r["bin_idx"]); xs[bi] = float(r["mean_pred_prob"]); ys[bi] = float(r["obs_pos_freq"])
                axins.plot(xs, ys, ls=ls, marker=mk, lw=lw * 0.85, markersize=ms * 0.75, color=METHOD_COLOR.get(m, "#475569"))
            axins.set_xlim(x0, x1)
            axins.set_ylim(y0, y1)
            axins.tick_params(labelsize=6.5)
            axins.set_title("Low-p zoom", fontsize=7.0, fontweight="bold", pad=2)

        style_ax(ax_bot, grid_axis="y")
        h_a = hist[(hist["dataset"] == ds) & (hist["method"] == "A")].sort_values("hist_bin")
        h_kd = hist[(hist["dataset"] == ds) & (hist["method"] == "KD")].sort_values("hist_bin")
        centers = 0.5 * (h_a["bin_low"].to_numpy() + h_a["bin_high"].to_numpy())
        ax_bot.bar(centers, h_a["density_prop"] * 100.0, width=0.044, color=METHOD_COLOR["A"], alpha=0.50, edgecolor="#7F1D1D", lw=0.4)
        ax_bot.step(h_kd["bin_low"].to_numpy(), h_kd["density_prop"] * 100.0, where="post", color=METHOD_COLOR["KD"], lw=1.2, alpha=0.85)
        ax_bot.set_ylabel("Density (%)", fontsize=7.6)
        ax_bot.set_xlabel("Predicted Probability, p")
        ax_bot.set_ylim(0, max(15.0, float(h_a["density_prop"].max() * 100.0) * 1.18))
        ax_bot.tick_params(labelsize=7.6)

    handles = [Line2D([0], [0], color="#111", ls="--", lw=1.0, label="Perfect calibration")] + [
        Line2D([0], [0], color=METHOD_COLOR[m], ls=styles[m][0], marker=styles[m][1], lw=styles[m][2], markersize=5, label=SHORT_NAME[m])
        for m in meth8
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=5, fontsize=8.2, frameon=True)
    save_pub_fig(fig, out_dir / "FigS09_probability_reliability_4datasets")


def make_s10(out_dir: Path):
    """R1.5.6.2 FIXED: Exact frozen definitions for 110 (C0 head_else_fixed), 011 (T=2.0), 101 (lambda=0.275)."""
    apply_pub_style()
    sa = pd.read_csv(RES_VER / "EXP03_SINGLE_ABLATION.csv")
    t05 = pd.read_csv(RES_CORE / "T05.csv")
    fac = pd.read_csv(RES_VER / "EXP03_FACTORIAL_MAIN_INTERACTION_EFFECTS.csv")
    fac_mcc = fac[fac["metric"] == "MCC"].copy().reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    style_ax(ax1, grid_axis="x")
    lbl_map = {
        "A": "111: Full EAKD-RCF (T+R+C)",
        "noBrier": "No Brier reg. (T+R+C, no Brier)",
        "110": "110: T + R (no pool; C0 head/fixed)",
        "101": r"101: T + C (fixed $\lambda=0.275$)",
        "011": "011: R + C (fixed T = 2.0)",
        "100": r"100: T only ($\lambda=0.275$, C0)",
        "010": "010: R only (T=2.0, C0)",
        "001": r"001: C only (T=2.0, $\lambda=0.275$)",
        "000": r"000: Base (T=2.0, $\lambda=0.275$, C0)",
    }
    nb_row = sa[sa["method"] == "noBrier"][["method", "MCC_mean", "Brier_mean"]].rename(columns={"MCC_mean": "MCC", "Brier_mean": "Brier"})
    comb = pd.concat([t05[["method", "MCC", "Brier"]], nb_row], ignore_index=True).sort_values("MCC", ascending=True).reset_index(drop=True)
    y1 = np.arange(len(comb))
    cols1 = [METHOD_COLOR["A"] if m == "A" else ("#6A1B9A" if m == "noBrier" else "#1565C0") for m in comb["method"]]
    ax1.barh(y1, comb["MCC"], height=0.60, color=cols1, alpha=0.88, edgecolor="#111", lw=0.5)
    for yi, r in comb.iterrows():
        ax1.text(r["MCC"] + 0.0008, yi, f"{r['MCC']:.4f}", va="center", fontsize=7.6,
                 fontweight="bold" if r["method"] == "A" else "normal")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl_map.get(m, m) for m in comb["method"]], fontsize=7.8)
    ax1.set_xlim(0.585, 0.624)
    ax1.set_xlabel("Macro-Averaged MCC across 9 Core Datasets")
    ax1.set_title("(a) Full 2³ factorial cells and Brier removal", loc="left", pad=8)

    style_ax(ax2, grid_axis="x")
    y2 = np.arange(len(fac_mcc))[::-1]
    ax2.axvline(0.0, color="#111111", ls="--", lw=1.0)
    for i, (_, r) in enumerate(fac_mcc.iterrows()):
        yp = y2[i]
        c_v, lo, hi = float(r["contrast"]), float(r["low"]), float(r["high"])
        col = METHOD_COLOR["A"] if c_v >= 0 else "#6A1B9A"
        ax2.plot([lo, hi], [yp, yp], color=col, lw=1.8)
        ax2.scatter([c_v], [yp], s=46, color=col, edgecolor="#111", lw=0.6, zorder=4)
        ax2.text(hi + 0.0012, yp, f"{c_v:+.4f}", va="center", fontsize=7.6)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(fac_mcc["effect"].tolist(), fontsize=8.4)
    ax2.set_xlim(-0.018, 0.036)
    ax2.set_xlabel("Factorial Main / Interaction Contrast on MCC (95% CI, N = 9)")
    ax2.set_title("(b) 2³ factorial effects (all 95% CIs cross zero)", loc="left", pad=8)

    save_pub_fig(fig, out_dir / "FigS10_removal_and_factorial_ablation")


def make_s11(out_dir: Path):
    apply_pub_style()
    nat = pd.read_csv(RES_VER / "EXP02_IR_STRATIFIED_ALL_METHODS.csv")
    cir = pd.read_csv(RES_VER / "EXP01_CONTROLLED_IR_AGGREGATE.csv")
    nat_sub = nat[(nat["scheme"] == "EXP09_IR") & (nat["method"].isin(["A", "KD_RCF", "CBD", "Stacking", "ensemble", "KD"]))].copy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.9))
    fig.subplots_adjust(wspace=0.28)

    style_ax(ax1, grid_axis="y")
    strata = ["IR<3", "3<=IR<10", "IR>=10"]
    s_lbls = ["IR < 3\n(n=6 DS)", "3 ≤ IR < 10\n(n=2 DS)", "IR ≥ 10\n(Sick only, n=1)"]
    ms_nat = ["A", "KD_RCF", "CBD", "Stacking", "ensemble", "KD"]
    x1 = np.arange(len(strata))
    w1 = 0.13
    for mi, m in enumerate(ms_nat):
        vals = [float(nat_sub[(nat_sub["stratum"] == st) & (nat_sub["method"] == m)]["MCC_mean"].iloc[0]) for st in strata]
        ax1.bar(x1 + (mi - 2.5) * w1, vals, width=w1, color=METHOD_COLOR[m], edgecolor="#111", lw=0.4, label=SHORT_NAME[m])
    ax1.set_xticks(x1)
    ax1.set_xticklabels(s_lbls, fontsize=8.0)
    ax1.set_ylim(0.30, 0.96)
    ax1.set_ylabel("Stratum Mean MCC")
    ax1.set_title("(a) Natural IR strata (IR ≥ 10: Sick only)", loc="left", pad=8)
    ax1.legend(loc="upper left", fontsize=6.9, ncol=2)

    for ax, ds, ir_all, feasible_irs, title in [
        (ax2, "WDBC", [5, 10, 20, 50, 100], [5, 10, 20], "(b) Controlled IR: WDBC (50, 100 = NA)"),
        (ax3, "Sick", [5, 10, 20, 50, 100], [20, 50, 100], "(c) Controlled IR: Sick (5, 10 = NA)"),
    ]:
        style_ax(ax)
        g_ds = cir[cir["dataset"] == ds]
        x_map = {ir: i for i, ir in enumerate(ir_all)}
        for br, mk, ls in [("A", "*", "-"), ("ensemble", "P", "--"), ("CBD", "^", "-."), ("SRW-KD", "d", ":"), ("KD", "s", "-")]:
            g = g_ds[(g_ds["branch"] == br) & (g_ds["status"] == "FEASIBLE")].sort_values("target_IR")
            xs = [x_map[int(v)] for v in g["target_IR"]]
            ys = g["MCC_10fold_AUTHORITATIVE"].to_numpy(dtype=float)
            col = METHOD_COLOR.get(br, "#475569")
            ax.plot(xs, ys, marker=mk, markersize=8 if br == "A" else 5.5, color=col, lw=2.0 if br in ("A", "ensemble") else 1.4,
                    ls=ls, label=SHORT_NAME.get(br, br))
            if br in ("A", "ensemble"):
                for xi, yv in zip(xs, ys):
                    dy = 9 if (br == "A" and ds == "WDBC") or (br == "ensemble" and ds == "Sick") else -13
                    dx = 16 if (br == "A" and ds == "Sick" and xi == 3) else (-14 if (br == "A" and ds == "Sick" and xi == 2) else 0)
                    ax.annotate(f"{yv:.4f}", (xi, yv), xytext=(dx, dy),
                                textcoords="offset points", ha="center", fontsize=7.0, color=col, fontweight="bold")
        for ir in ir_all:
            if ir not in feasible_irs:
                xi = x_map[ir]
                ax.axvspan(xi - 0.36, xi + 0.36, color="#F1F5F9", alpha=0.95, zorder=0)
                ax.text(xi, 0.77 if ds == "Sick" else 0.90, "NA\n(infeasible)", ha="center", va="center",
                        fontsize=7.3, color="#64748B", style="italic")
        ax.set_xticks(range(len(ir_all)))
        ax.set_xticklabels([f"{ir}:1" for ir in ir_all], fontsize=8.2)
        ax.set_xlabel("Target Imbalance Ratio (Natural Test Ratio Kept)")
        ax.set_ylabel("10-Fold Authoritative Mean MCC")
        ax.set_title(title, loc="left", pad=8)
        ax.legend(loc="lower left" if ds == "Sick" else "lower right", fontsize=7.0)

    save_pub_fig(fig, out_dir / "FigS11_natural_and_controlled_imbalance")


def make_s12(out_dir: Path):
    apply_pub_style()
    ext = pd.read_csv(RES_VER / "EXP06_EXTERNAL_FULL_METRICS.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 8.0))
    fig.subplots_adjust(wspace=0.36)

    for ax, ds, title in [
        (ax1, "Mammography_OpenML", "(a) Mammography_OpenML — All 27 Configurations (M-A, 25 folds)"),
        (ax2, "Abalone19_KEEL", "(b) Abalone19_KEEL — All 27 Configurations (Original, 25 folds)"),
    ]:
        style_ax(ax, grid_axis="x")
        g = ext[ext["dataset"] == ds].sort_values("MCC_mean", ascending=True).reset_index(drop=True)
        y = np.arange(len(g))
        cols = [METHOD_COLOR.get(m, "#64748B") for m in g["method"]]
        ax.barh(y, g["MCC_mean"], height=0.68, color=cols, alpha=0.88, edgecolor="#111", lw=0.4)
        for yi, r in g.iterrows():
            ax.text(max(0.0, r["MCC_mean"]) + (0.008 if ds.startswith("Mam") else 0.002), yi,
                    f"{r['MCC_mean']:.4f} (AUC {r['AUC_mean']:.3f})", va="center", fontsize=6.8,
                    fontweight="bold" if r["method"] in ("A", "KD_RCF") else "normal")
        ax.set_yticks(y)
        ax.set_yticklabels([SHORT_NAME.get(m, m) for m in g["method"]], fontsize=7.5)
        for lbl, m in zip(ax.get_yticklabels(), g["method"]):
            if m == "A": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["A"])
            elif m == "KD_RCF": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["KD_RCF"])
        ax.set_xlim(0.0, 0.86 if ds.startswith("Mam") else 0.16)
        ax.set_xlabel("25-Fold Mean MCC (AUC annotated)")
        ax.set_title(title, loc="left", pad=8)

    save_pub_fig(fig, out_dir / "FigS12_external_all27_generalization")


def make_s13(out_dir: Path):
    """R1.5.6.2 POLISHED: Clean non-overlapping label spacing in Panel (b)."""
    apply_pub_style()
    att = pd.read_csv(RES_VER / "EXP03_STAGE_AND_ATTRIBUTION.csv")
    att_s = att.sort_values("MCC_mean", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    style_ax(ax1, grid_axis="x")
    y = np.arange(len(att_s))
    cols = [METHOD_COLOR.get(m, "#475569") for m in att_s["method"]]
    ax1.barh(y, att_s["MCC_mean"], height=0.60, color=cols, alpha=0.88, edgecolor="#111", lw=0.5)
    for yi, r in att_s.iterrows():
        ax1.text(r["MCC_mean"] + 0.0015, yi, f"{r['MCC_mean']:.4f} (Brier {r['Brier_mean']:.4f})", va="center",
                 fontsize=7.5, fontweight="bold" if r["method"] in ("A", "KD_RCF") else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels([DISPLAY_NAME.get(m, m) for m in att_s["method"]], fontsize=8.0)
    for lbl, m in zip(ax1.get_yticklabels(), att_s["method"]):
        if m == "A": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["A"])
        elif m == "KD_RCF": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["KD_RCF"])
    ax1.set_xlim(0.54, 0.665)
    ax1.set_xlabel("Macro-Averaged MCC across 9 Core Datasets")
    ax1.set_title("(a) Nine matched attribution controls", loc="left", pad=8)

    style_ax(ax2)
    m_map = att.set_index("method")["MCC_mean"].to_dict()
    ax2.plot([0, 1], [m_map["KD"], m_map["KD_RCF"]], marker="D", markersize=8, lw=2.2, color=METHOD_COLOR["KD_RCF"],
             label=f"Conventional KD (Δ_RCF = +{m_map['KD_RCF']-m_map['KD']:.4f})")
    ax2.plot([0, 1], [m_map["student"], m_map["A"]], marker="*", markersize=11, lw=2.2, color=METHOD_COLOR["A"],
             label=f"EAKD (Δ_RCF = +{m_map['A']-m_map['student']:.4f})")
    ax2.plot([0, 1], [m_map["supervised"], m_map["noKD_RCF"]], marker="o", markersize=7, lw=1.7, ls="--", color="#64748B",
             label=f"No-KD Supervised MLP (Δ_RCF = +{m_map['noKD_RCF']-m_map['supervised']:.4f})")
    pts = [
        (0, "KD", (0, 8), "center"),
        (1, "KD_RCF", (0, 8), "center"),
        (0, "student", (0, -13), "center"),
        (1, "A", (9, 0), "left"),
        (0, "supervised", (0, -13), "center"),
        (1, "noKD_RCF", (0, -13), "center"),
    ]
    for xv, k, (dx, dy), ha in pts:
        ax2.annotate(f"{m_map[k]:.4f}", (xv, m_map[k]), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va="center", fontsize=7.8, fontweight="bold")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Without RCF Selection", "With RCF Selection"], fontsize=8.8)
    ax2.set_xlim(-0.22, 1.32)
    ax2.set_ylim(0.550, 0.635)
    ax2.set_ylabel("Macro-Averaged MCC (9 Core Datasets)")
    ax2.set_title("(b) 2×2 interaction (DiD = +0.0050, ns; KD+RCF > A)", loc="left", pad=8)
    ax2.legend(loc="lower right", fontsize=7.4)

    save_pub_fig(fig, out_dir / "FigS13_matched_teacher_student_attribution")


def make_s14(out_dir: Path):
    """R1.5.6.2 POLISHED: Legend in Panel (b) placed outside below to avoid covering bar 3."""
    apply_pub_style()
    sel = pd.read_csv(RES_VER / "EXP11_SELECTION_BY_DATASET.csv")
    sup = pd.read_csv(RES_VER / "EXP11_SELECTION_BY_MINORITY_SUPPORT.csv")
    sel_ds = sel[sel["dataset"] != "TOTAL_9DS"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    style_ax(ax1, grid_axis="y")
    ds_ord = sel_ds.sort_values("mean_sub_n1", ascending=True).reset_index(drop=True)
    x1 = np.arange(len(ds_ord))
    cats = [
        ("fixed_n", "Fixed fusion", CAND_COLORS["Fixed fusion"]),
        ("rcf_n", "Adaptive fusion", CAND_COLORS["Adaptive fusion"]),
        ("teacher_ens_n", "Teacher Ensemble", CAND_COLORS["Teacher Ensemble"]),
        ("LR_n", "LR Teacher", CAND_COLORS["LR Teacher"]),
        ("RF_n", "RF Teacher", CAND_COLORS["RF Teacher"]),
        ("XGB_n", "XGBoost Teacher", CAND_COLORS["XGBoost Teacher"]),
    ]
    bot = np.zeros(len(ds_ord))
    for col_k, lbl, col in cats:
        v = ds_ord[col_k].to_numpy(dtype=float)
        ax1.bar(x1, v, bottom=bot, width=0.64, color=col, edgecolor="#222", lw=0.45, label=lbl)
        bot += v
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"{r['dataset']}\n(n1_sub≈{r['mean_sub_n1']:.0f})" for _, r in ds_ord.iterrows()], fontsize=7.4, rotation=28, ha="right")
    ax1.set_ylabel("Selected Fold Count (out of 25)")
    ax1.set_ylim(0, 28)
    ax1.set_title("(a) Six-candidate breakdown ordered by Sub minority support", loc="left", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=7.4)

    style_ax(ax2, grid_axis="y")
    sup_c = sup[sup["scope"] == "CORE_9DS"].copy().reset_index(drop=True)
    x2 = np.arange(len(sup_c))
    ax2.bar(x2, sup_c["fixed_pct"], width=0.52, color=CAND_COLORS["Fixed fusion"], edgecolor="#111", lw=0.5, label="Fixed fusion")
    ax2.bar(x2, sup_c["rcf_pct"], bottom=sup_c["fixed_pct"], width=0.52, color=CAND_COLORS["Adaptive fusion"], edgecolor="#111", lw=0.5, label="Adaptive fusion")
    ax2.bar(x2, sup_c["teacher_branch_pct"], bottom=sup_c["fixed_pct"] + sup_c["rcf_pct"], width=0.52, color=CAND_COLORS["Teacher-related"], edgecolor="#111", lw=0.5, label="Teacher-related")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{r['sub_n1_regime']}\n(folds={int(r['n_folds'])})" for _, r in sup_c.iterrows()], fontsize=7.4, rotation=16, ha="right")
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Selection Share (%)")
    ax2.set_title("(b) Selection regime vs. Sub minority support (Core 9)", loc="left", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=7.4)

    save_pub_fig(fig, out_dir / "FigS14_detailed_candidate_selection")


def _make_violin_all21(out_dir: Path, class_mode: str, expected_n: int, stem: str, title_prefix: str):
    apply_pub_style()
    err = pd.read_csv(SDATA / "FigS15_S17_abs_err_21methods_complete.csv.gz")
    dist = pd.read_csv(RES_VER / "EXP04_PROBABILITY_ERROR_DISTRIBUTIONS.csv")

    if class_mode == "all":
        sub = err[err["method"].isin(MAIN21)]
    elif class_mode == "pos_y1":
        sub = err[(err["y_true"] == 1) & (err["method"].isin(MAIN21))]
    else:
        sub = err[(err["y_true"] == 0) & (err["method"].isin(MAIN21))]

    d_stat = dist[(dist["class_group"] == class_mode) & (dist["method"].isin(MAIN21))].copy()
    d_stat = d_stat.sort_values("pooled_abs_err_mean", ascending=True).reset_index(drop=True)
    methods_ord = d_stat["method"].tolist()

    data_arrays = [sub.loc[sub["method"] == m, "abs_err"].to_numpy(dtype=float) for m in methods_ord]
    for m, arr in zip(methods_ord, data_arrays):
        assert len(arr) == expected_n, f"{stem} count mismatch for {m}: {len(arr)} != {expected_n}"

    fig, ax = plt.subplots(figsize=(13.6, 6.4))
    style_ax(ax, grid_axis="y")
    pos = np.arange(len(methods_ord))
    parts = ax.violinplot(data_arrays, positions=pos, widths=0.76, showmeans=False, showmedians=False, showextrema=False)
    for body, m in zip(parts["bodies"], methods_ord):
        col = METHOD_COLOR.get(m, "#64748B")
        body.set_facecolor(col)
        body.set_edgecolor("#222222")
        body.set_linewidth(0.75 if m in ("A", "KD_RCF") else 0.45)
        body.set_alpha(0.62 if m in ("A", "KD_RCF") else 0.42)

    for i, (arr, m) in enumerate(zip(data_arrays, methods_ord)):
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        mu = float(arr.mean())
        ax.plot([i, i], [q25, q75], color="#111111", lw=2.3, zorder=4)
        ax.scatter([i], [med], s=18, color="white", edgecolor="#111111", lw=0.9, zorder=5)
        ax.scatter([i], [mu], s=32, color=METHOD_COLOR.get(m, "#111"), marker="D", edgecolor="#111111", lw=0.65, zorder=6)
        ax.text(i, 1.03, f"{mu:.3f}", ha="center", va="bottom", fontsize=6.7, rotation=45,
                fontweight="bold" if m in ("A", "KD_RCF") else "normal",
                color=METHOD_COLOR[m] if m in ("A", "KD_RCF") else "#1F2937")

    ax.set_xticks(pos)
    ax.set_xticklabels([SHORT_NAME[m] + ("*" if m == "KD_RCF" else "") for m in methods_ord], rotation=35, ha="right", fontsize=8.0)
    for lbl, m in zip(ax.get_xticklabels(), methods_ord):
        if m == "A": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["A"])
        elif m == "KD_RCF": lbl.set_fontweight("bold"); lbl.set_color(METHOD_COLOR["KD_RCF"])
    ax.set_ylim(-0.02, 1.16)
    ax.set_ylabel(r"Absolute Probability Error $|p - y|$ (lower is better)")
    ax.set_title(f"{title_prefix} (n = {expected_n:,}/method)", loc="left", pad=26)
    leg = [
        Line2D([0], [0], color="#111", lw=2.3, label="Interquartile range (Q25–Q75)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#111", markersize=5.5, label="Median"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=METHOD_COLOR["A"], markeredgecolor="#111", markersize=6.0, label="Exact pooled mean (complete real records)"),
    ]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=3, fontsize=7.8, framealpha=0.95)
    save_pub_fig(fig, out_dir / stem)


def make_s15(out_dir: Path):
    _make_violin_all21(out_dir, "all", 33795, "FigS15_all_sample_abs_prob_error_violin_21methods",
                       "All-Sample Absolute Probability Error |p − y| across All 20 Main Methods + KD + RCF")


def make_s16(out_dir: Path):
    """R1.5.6.2 FIXED: Verified n = 8,180 positive records/method."""
    _make_violin_all21(out_dir, "pos_y1", 8180, "FigS16_positive_class_abs_prob_error_violin_21methods",
                       "Positive-Class (y = 1) Absolute Probability Error |p − y| across All 20 Main Methods + KD + RCF")


def make_s17(out_dir: Path):
    """R1.5.6.2 FIXED: Verified n = 25,615 negative records/method."""
    _make_violin_all21(out_dir, "neg_y0", 25615, "FigS17_negative_class_abs_prob_error_violin_21methods",
                       "Negative-Class (y = 0) Absolute Probability Error |p − y| across All 20 Main Methods + KD + RCF")


def make_s18(out_dir: Path):
    apply_pub_style()
    vp = pd.read_csv(RES_VER / "EXP08_VALIDATION_PROTOCOL_COMPARISON.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))
    fig.subplots_adjust(wspace=0.30)

    x = np.arange(len(vp))
    cols = [METHOD_COLOR["A"] if p == "M12-S" else "#475569" for p in vp["protocol"]]

    style_ax(ax1, grid_axis="y")
    ax1.bar(x, vp["MCC_mean"], width=0.52, color=cols, alpha=0.88, edgecolor="#111", lw=0.7)
    ax1.errorbar(x, vp["MCC_mean"], yerr=vp["MCC_sd"] / np.sqrt(40.0), fmt="none", ecolor="#111", capsize=4, lw=1.1)
    for xi, r in vp.iterrows():
        tag = "\n[FORMAL]" if r["protocol"] == "M12-S" else "\n[Exploratory]"
        ax1.text(xi, r["MCC_mean"] + r["MCC_sd"] / np.sqrt(40.0) + 0.008, f"{r['MCC_mean']:.4f}{tag}",
                 ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold" if r["protocol"] == "M12-S" else "normal",
                 color=METHOD_COLOR["A"] if r["protocol"] == "M12-S" else "#1E293B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vp["protocol"].tolist(), fontsize=8.8)
    ax1.set_ylim(0.50, 0.78)
    ax1.set_ylabel("40-Task Mean MCC (± SEM across 40 tasks)")
    ax1.set_title("(a) Validation protocol sensitivity on MCC (40 common tasks)", loc="left", pad=8)

    style_ax(ax2, grid_axis="y")
    w = 0.24
    ax2.bar(x - w, vp["F1_mean"], width=w, color="#1565C0", edgecolor="#111", lw=0.45, label="F1")
    ax2.bar(x, vp["AP_mean"], width=w, color="#00838F", edgecolor="#111", lw=0.45, label="AP")
    ax2.bar(x + w, vp["AUC_mean"], width=w, color="#6A1B9A", edgecolor="#111", lw=0.45, label="AUC")
    for xi, r in vp.iterrows():
        ax2.text(xi - w, r["F1_mean"] + 0.008, f"{r['F1_mean']:.3f}", ha="center", va="bottom", fontsize=6.8)
        ax2.text(xi, r["AP_mean"] + 0.008, f"{r['AP_mean']:.3f}", ha="center", va="bottom", fontsize=6.8)
        ax2.text(xi + w, r["AUC_mean"] + 0.008, f"{r['AUC_mean']:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(vp["protocol"].tolist(), fontsize=8.8)
    ax2.set_ylim(0.55, 0.98)
    ax2.set_ylabel("40-Task Mean Metric Value")
    ax2.set_title("(b) F1, AP, and AUC across protocols (M12-S frozen default)", loc="left", pad=8)
    ax2.legend(loc="lower right", fontsize=8.0)

    save_pub_fig(fig, out_dir / "FigS18_validation_protocol_sensitivity")


DISPATCH = {
    "FigS01": make_s1,
    "FigS02a": make_s2a,
    "FigS02b": make_s2b,
    "FigS03": make_s3,
    "FigS04": make_s4,
    "FigS05": make_s5,
    "FigS06": make_s6,
    "FigS07": make_s7,
    "FigS08": make_s8,
    "FigS09": make_s9,
    "FigS10": make_s10,
    "FigS11": make_s11,
    "FigS12": make_s12,
    "FigS13": make_s13,
    "FigS14": make_s14,
    "FigS15": make_s15,
    "FigS16": make_s16,
    "FigS17": make_s17,
    "FigS18": make_s18,
}


def main():
    ap = argparse.ArgumentParser(description="Generate ALL 19 Supplementary Figures (Fig. S1 - S18 incl. S2a/S2b) from repo-local data.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", nargs="+", choices=list(DISPATCH.keys()), default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = args.only if args.only else list(DISPATCH.keys())
    for k in targets:
        DISPATCH[k](args.out_dir)
        print(f"Generated {k} -> {args.out_dir}")


if __name__ == "__main__":
    main()
