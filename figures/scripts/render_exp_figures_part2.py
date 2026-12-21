# -*- coding: utf-8 -*-
"""
P5 Experiment Figures Part 2: F10 through F17
All figures are generated strictly from verified R153_Independent_Audit, R145_resume_E & R154_1_External_Validation CSVs.
Exports: PDF (vector), SVG (vector), 600 dpi PNG, and exact underlying source CSVs.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
R153 = REPO_ROOT / "results" / "core_9ds"
R154 = REPO_ROOT / "results" / "external"
R145 = REPO_ROOT / "results" / "core_9ds"
OUT = REPO_ROOT / "figures"
FIG_DIR = OUT / "experiment"
SRC_DIR = OUT / "source_data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "axes.labelsize": 9.3,
    "axes.titlesize": 10.3,
    "legend.fontsize": 8.0,
})

C_A = "#B91C1C"
C_KDRCF = "#4338CA"
C_TEAL = "#0F766E"
C_BLUE = "#2563EB"
C_AMBER = "#D97706"
C_GREEN = "#15803D"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"

LABEL_MAP = {
    "A": "EAKD-RCF (Final-A)",
    "KD_RCF": "Conv. KD + RCF",
    "noKD_RCF": "No-KD + RCF",
    "teacher_only": "Teacher-Only Pool",
    "ensemble": "Teacher Ensemble",
    "fixed": "Fixed Fusion",
    "student": "EAKD Student",
    "supervised": "Supervised Student",
    "KD": "Conv. KD",
    "REL_FIXED": "Fixed Rel (λ=0.5)",
    "Yang-ATD-adapted": "Yang-ATD",
    "UMKD-UDD-adapted": "UMKD-UDD",
}


def nice_label(m: str) -> str:
    return LABEL_MAP.get(str(m), str(m))


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.svg", format="svg", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem} (PDF/SVG/600dpi PNG)")


# ---------------------------------------------------------------------------
# F10: Probability Prediction Reliability (Reliability Diagrams + Proper Scoring Rules)
# ---------------------------------------------------------------------------
def plot_F10():
    f13 = pd.read_csv(R153 / "Fig13.csv.gz")
    t09 = pd.read_csv(R153 / "T09.csv")
    t02 = pd.read_csv(R153 / "T02.csv")

    key_methods = ["A", "KD_RCF", "Stacking", "ensemble", "KD", "supervised"]
    sub_bins = f13[f13["method"].isin(key_methods)].copy()
    # Weighted bin aggregation across all 9 datasets × 25 folds (exact sample-weighted reliability curve)
    sub_bins["exp_w"] = sub_bins["expected"] * sub_bins["n"]
    sub_bins["obs_w"] = sub_bins["observed"] * sub_bins["n"]
    agg = sub_bins.groupby(["method", "bin"]).agg(
        n_total=("n", "sum"),
        exp_sum=("exp_w", "sum"),
        obs_sum=("obs_w", "sum"),
    ).reset_index()
    agg["expected_mean"] = agg["exp_sum"] / agg["n_total"]
    agg["observed_mean"] = agg["obs_sum"] / agg["n_total"]
    agg.to_csv(SRC_DIR / "F10_reliability_bins_source.csv", index=False)

    cal_methods = ["A", "KD_RCF", "Stacking", "teacher_only", "ensemble", "CBD", "KD", "LR", "RF", "XGBoost", "supervised"]
    cal_df = t09[t09["method"].isin(cal_methods)].set_index("method").loc[cal_methods].reset_index()
    cal_df.to_csv(SRC_DIR / "F10_calibration_metrics_source.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.1), facecolor="white")

    # Panel A: 10-Bin Reliability Diagrams (Pooled 225 Core Folds)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#0F172A", ls="--", lw=1.3, label="Perfect calibration")
    styles = {
        "A": (C_A, "o", 2.3),
        "KD_RCF": (C_KDRCF, "s", 1.8),
        "Stacking": (C_TEAL, "^", 1.7),
        "ensemble": (C_BLUE, "D", 1.5),
        "supervised": (C_SLATE, "v", 1.5),
    }
    for m, (col, mk, lw) in styles.items():
        d = agg[agg["method"] == m].sort_values("bin")
        ax.plot(d["expected_mean"], d["observed_mean"], marker=mk, lw=lw, markersize=5.5, color=col, label=nice_label(m))
    ax.set_xlabel("Mean Predicted Probability (10 uniform bins)")
    ax.set_ylabel("Observed Positive Frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("(a) 10-Bin Reliability Diagram (225 Core Folds)", fontweight="bold", loc="left")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.6)
    ax.text(0.97, 0.04, "Note: Pooled 5×5 CV outer-test predictions\n(sample-weighted bin means; descriptive)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.1, style="italic",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    clean_ax(ax)

    # Panel B: Natural Brier vs Class-Conditional Brier0 / Brier1 & Balanced Brier (NEVER mixed!)
    ax = axes[1]
    x = np.arange(len(cal_df))
    w = 0.24
    ax.bar(x - w, cal_df["Brier"], width=w, color=C_BLUE, label="Natural Brier ↓")
    ax.bar(x, cal_df["Brier0"], width=w, color=C_TEAL, label="Majority Brier0 ↓")
    ax.bar(x + w, cal_df["Brier1"], width=w, color=C_A, alpha=0.88, label="Minority Brier1 ↓")
    ax.plot(x, cal_df["balanced_brier"], color="#0F172A", marker="D", markersize=4.5, lw=1.4, ls="--", label="Balanced Brier ↓")
    ax.set_xticks(x)
    ax.set_xticklabels([nice_label(m).replace(" (Final-A)", "") for m in cal_df["method"]], rotation=38, ha="right", fontsize=7.8)
    ax.set_ylabel("Macro Mean Brier Score (↓ better)")
    ax.set_title("(b) Natural vs. Class-Conditional & Balanced Brier", fontweight="bold", loc="left")
    ax.legend(ncol=2, frameon=True, facecolor="white", fontsize=7.3, loc="upper left")
    clean_ax(ax)

    # Panel C: ECE, NLL (eps=1e-8), and BSS (Natural Prevalence)
    ax = axes[2]
    ax2 = ax.twinx()
    ax.bar(x - 0.18, cal_df["NLL"], width=0.34, color=C_PURPLE, alpha=0.82, label="NLL (eps=1e-8) ↓")
    ax.bar(x + 0.18, cal_df["ECE"], width=0.34, color=C_AMBER, alpha=0.88, label="ECE ↓")
    ax2.plot(x, cal_df["BSS"], color=C_GREEN, marker="o", lw=2.0, markersize=5.5, label="BSS ↑ (right axis)")
    ax.set_xticks(x)
    ax.set_xticklabels([nice_label(m).replace(" (Final-A)", "") for m in cal_df["method"]], rotation=38, ha="right", fontsize=7.8)
    ax.set_ylabel("NLL / ECE (↓ better)")
    ax2.set_ylabel("Brier Skill Score BSS (↑ better)", color=C_GREEN)
    ax2.tick_params(axis="y", labelcolor=C_GREEN)
    ax.set_title("(c) Proper Scoring: NLL, ECE, and BSS", fontweight="bold", loc="left")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", fontsize=7.3)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    fig.suptitle("Probability Prediction Reliability and Complete Proper-Scoring Evaluation Across Nine Core Benchmarks",
                 fontsize=11.6, fontweight="bold", y=0.99)
    save_fig(fig, "F10_probability_reliability")


# ---------------------------------------------------------------------------
# F11: Severe Imbalance & Sample-Size Stratification + Controlled IR (with 40 NA preserved!)
# ---------------------------------------------------------------------------
def plot_F11():
    st = pd.read_csv(R154 / "15_CORE_IR_AND_SIZE_STRATIFIED_ANALYSIS.csv")
    cir = pd.read_csv(R153 / "Fig08_IR.csv")
    t12 = pd.read_csv(R153 / "T12.csv", keep_default_na=False)

    st.to_csv(SRC_DIR / "F11_natural_ir_size_strata_source.csv", index=False)
    cir.to_csv(SRC_DIR / "F11_controlled_ir_source.csv", index=False)
    t12.to_csv(SRC_DIR / "F11_controlled_ir_status_source.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), facecolor="white")
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    # Panel A: Natural IR Stratification (EXP09) + Leave-Sick-Out (Final-A minus comparators)
    ax = axes[0, 0]
    sub_ir = st[(st["metric"] == "MCC") & (st["comparator"].isin(["CBD", "Stacking", "KD_RCF", "teacher_only"])) &
                (((st["scope"] == "core9_all") & (st["stratum"].isin(["core9_all", "IR<3", "3<=IR<10", "IR>=10"]))) |
                 ((st["scope"] == "core9_without_Sick") & (st["stratum"] == "core9_without_Sick")))].copy()
    strata_ord = ["core9_all", "core9_without_Sick", "IR<3", "3<=IR<10", "IR>=10"]
    strata_lbl = ["All 9 DS\n(N=9)", "Leave-Sick-Out\n(N=8)", "IR < 3\n(N=6)", "3 ≤ IR < 10\n(N=2)", "IR ≥ 10\n(Sick only, N=1)"]
    comps = [("CBD", C_BLUE), ("Stacking", C_TEAL), ("teacher_only", C_AMBER), ("KD_RCF", C_KDRCF)]
    x = np.arange(len(strata_ord))
    w = 0.19
    ax.axhline(0, color="#0F172A", ls="--", lw=1.0)
    for i, (comp, col) in enumerate(comps):
        vals = []
        for s_k in strata_ord:
            r = sub_ir[(sub_ir["stratum"] == s_k) & (sub_ir["comparator"] == comp)]
            vals.append(float(r["mean_diff"].iloc[0]) if len(r) else np.nan)
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, edgecolor="white", lw=0.4, label=f"A − {nice_label(comp)}")
    ax.set_xticks(x)
    ax.set_xticklabels(strata_lbl, fontsize=8.0)
    ax.set_ylabel("Paired ΔMCC (Final-A − Comparator)")
    ax.set_title("(a) Natural IR Strata & Leave-Sick-Out Sensitivity", fontweight="bold", loc="left")
    ax.legend(ncol=2, frameon=True, facecolor="white", fontsize=7.5, loc="upper left")
    clean_ax(ax)

    # Panel B: Sample-Size Stratification (core9_all, Sample_Size scheme)
    ax = axes[0, 1]
    sub_sz = st[(st["metric"] == "MCC") & (st["scope"] == "core9_all") & (st["scheme"] == "Sample_Size") &
                (st["comparator"].isin(["CBD", "Stacking", "teacher_only", "KD_RCF"]))].copy()
    sz_ord = ["n<300", "300<=n<1000", "n>=1000"]
    sz_lbl = ["Small (n < 300)\n(N=2: Hepatitis, WPBC)", "Medium (300 ≤ n < 1000)\n(N=6 core datasets)", "Large (n ≥ 1000)\n(N=1: Sick only)"]
    x2 = np.arange(len(sz_ord))
    ax.axhline(0, color="#0F172A", ls="--", lw=1.0)
    for i, (comp, col) in enumerate(comps):
        vals = []
        for s_k in sz_ord:
            r = sub_sz[(sub_sz["stratum"] == s_k) & (sub_sz["comparator"] == comp)]
            vals.append(float(r["mean_diff"].iloc[0]) if len(r) else np.nan)
        ax.bar(x2 + (i - 1.5) * w, vals, width=w, color=col, edgecolor="white", lw=0.4, label=f"A − {nice_label(comp)}")
    ax.set_xticks(x2)
    ax.set_xticklabels(sz_lbl, fontsize=7.9)
    ax.set_ylabel("Paired ΔMCC (Final-A − Comparator)")
    ax.set_title("(b) Sample-Size Stratification Across Nine Core Datasets", fontweight="bold", loc="left")
    ax.legend(ncol=2, frameon=True, facecolor="white", fontsize=7.5, loc="upper left")
    clean_ax(ax)

    # Panel C: Controlled IR on WDBC (5/10/20 feasible; 50/100 INFEASIBLE NA explicitly shown!)
    ax = axes[1, 0]
    ir_targets = [5, 10, 20, 50, 100]
    wdbc = cir[cir["dataset"] == "WDBC"]
    branches = [("A", C_A, "o", 2.3), ("ensemble", C_TEAL, "s", 1.9), ("KD", C_KDRCF, "^", 1.7), ("CBD", C_BLUE, "D", 1.6), ("SRW-KD", C_AMBER, "v", 1.6)]
    for br, col, mk, lw in branches:
        sub = wdbc[wdbc["branch"] == br].groupby("target_IR")["MCC"].mean()
        ys = [float(sub.loc[t]) if t in sub.index else np.nan for t in ir_targets]
        valid_x = [i for i, v in enumerate(ys) if not np.isnan(v)]
        valid_y = [ys[i] for i in valid_x]
        ax.plot(valid_x, valid_y, marker=mk, lw=lw, markersize=6.5, color=col, label=nice_label(br))
    # Shade infeasible NA region (50:1, 100:1)
    ax.axvspan(2.55, 4.45, facecolor="#F1F5F9", hatch="//", edgecolor="#94A3B8", alpha=0.8)
    ax.text(3.5, 0.85, "INFEASIBLE (NA)\n20 cells: insufficient\nnegatives for 50:1/100:1", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#475569", bbox=dict(facecolor="white", edgecolor="#94A3B8", alpha=0.92))
    ax.set_xticks(range(len(ir_targets)))
    ax.set_xticklabels([f"{t}:1" for t in ir_targets])
    ax.set_xlim(-0.35, 4.45)
    ax.set_ylim(0.70, 0.98)
    ax.set_xlabel("Target Controlled Imbalance Ratio (Natural Test Prevalence)")
    ax.set_ylabel("Mean MCC (↑)")
    ax.set_title("(c) Controlled IR: WDBC (5/10/20 Feasible; 50/100 NA)", fontweight="bold", loc="left")
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=7.8)
    clean_ax(ax)

    # Panel D: Controlled IR on Sick (5/10 INFEASIBLE NA; 20/50/100 feasible — preserving Sick 100:1 ensemble > A!)
    ax = axes[1, 1]
    sick = cir[cir["dataset"] == "Sick"]
    for br, col, mk, lw in branches:
        sub = sick[sick["branch"] == br].groupby("target_IR")["MCC"].mean()
        ys = [float(sub.loc[t]) if t in sub.index else np.nan for t in ir_targets]
        valid_x = [i for i, v in enumerate(ys) if not np.isnan(v)]
        valid_y = [ys[i] for i in valid_x]
        ax.plot(valid_x, valid_y, marker=mk, lw=lw, markersize=6.5, color=col, label=nice_label(br))
    ax.axvspan(-0.45, 1.45, facecolor="#F1F5F9", hatch="//", edgecolor="#94A3B8", alpha=0.8)
    ax.text(0.5, 0.65, "INFEASIBLE (NA)\n20 cells: below\nnatural IR = 15.37:1", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#475569", bbox=dict(facecolor="white", edgecolor="#94A3B8", alpha=0.92))
    # Annotate negative result at 100:1
    s100_a = float(sick[(sick["branch"] == "A") & (sick["target_IR"] == 100)]["MCC"].mean())
    s100_e = float(sick[(sick["branch"] == "ensemble") & (sick["target_IR"] == 100)]["MCC"].mean())
    ax.annotate(f"100:1 Negative Result:\nEnsemble ({s100_e:.3f}) > A ({s100_a:.3f})",
                xy=(4, s100_e), xytext=(2.4, 0.48), fontsize=7.8, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#DC2626"))
    ax.set_xticks(range(len(ir_targets)))
    ax.set_xticklabels([f"{t}:1" for t in ir_targets])
    ax.set_xlim(-0.45, 4.45)
    ax.set_ylim(0.40, 0.90)
    ax.set_xlabel("Target Controlled Imbalance Ratio (Natural Test Prevalence)")
    ax.set_ylabel("Mean MCC (↑)")
    ax.set_title("(d) Controlled IR: Sick (5/10 NA; 20/50/100 Feasible)", fontweight="bold", loc="left")
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=7.8)
    clean_ax(ax)

    fig.suptitle("Imbalance-Ratio & Sample-Size Stratification and Controlled-IR Analysis (60 Feasible + 40 NA Preserved)",
                 fontsize=11.8, fontweight="bold", y=0.98)
    save_fig(fig, "F11_ir_size_and_controlled_ir")


# ---------------------------------------------------------------------------
# F12: External Generalization (Mammography_OpenML & Abalone19_KEEL — Strictly Separate!)
# ---------------------------------------------------------------------------
def plot_F12():
    ef = pd.read_csv(R154 / "08_EXTERNAL_FOLD_METRICS.csv.gz")
    ext = ef.groupby(["dataset", "method"])[["MCC", "F1", "GMean", "Recall", "AP", "AUC", "Brier", "Brier1", "BSS", "ECE", "NLL"]].mean().reset_index()
    ext.to_csv(SRC_DIR / "F12_external_comparison_source.csv", index=False)

    mam = ext[ext["dataset"] == "Mammography_OpenML"].copy()
    aba = ext[ext["dataset"] == "Abalone19_KEEL"].copy()

    # Select top/key 14 methods for crisp readability (all 27 are in Tables 8A & 8B)
    key_m = ["A", "KD_RCF", "noKD_RCF", "teacher_only", "ensemble", "Stacking", "XGBoost",
             "RF", "LR", "CBD", "KD", "BalancedRF", "EasyEnsemble", "supervised"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6), facecolor="white")
    plt.subplots_adjust(hspace=0.36, wspace=0.30)

    # Row 1: Mammography_OpenML (M-A, 25x27=675, IR=42.01)
    m_sub = mam[mam["method"].isin(key_m)].sort_values("MCC", ascending=True)
    y = np.arange(len(m_sub))
    ax = axes[0, 0]
    cols = [C_A if m == "A" else (C_KDRCF if m == "KD_RCF" else (C_TEAL if m in ("ensemble", "teacher_only", "XGBoost") else "#475569")) for m in m_sub["method"]]
    ax.barh(y, m_sub["MCC"], height=0.64, color=cols, edgecolor="#1E293B", lw=0.45)
    ax.set_yticks(y)
    ax.set_yticklabels([nice_label(m) for m in m_sub["method"]], fontsize=8.3)
    for tick, m in zip(ax.get_yticklabels(), m_sub["method"]):
        if m == "A":
            tick.set_fontweight("bold"); tick.set_color(C_A)
    ax.set_xlim(0.35, 0.70)
    ax.set_xlabel("25-Fold Mean MCC (↑; zoomed [0.35, 0.70])")
    ax.set_title("(a) Mammography_OpenML (M-A, IR=42.01) — MCC (A: #10/27)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(m_sub.iterrows()):
        ax.text(r["MCC"] + 0.004, idx, f"{r['MCC']:.4f}", va="center", fontsize=7.8,
                fontweight="bold" if r["method"] == "A" else "normal", color=C_A if r["method"] == "A" else "#1E293B")
    clean_ax(ax)

    # Panel B: Mammography Ranking & Minority Calibration (AUC, AP, 1-Brier1, BSS)
    ax = axes[0, 1]
    m_auc = mam[mam["method"].isin(key_m)].sort_values("AP", ascending=True)
    y2 = np.arange(len(m_auc))
    ax.barh(y2 - 0.18, m_auc["AUC"], height=0.34, color=C_BLUE, alpha=0.86, label="ROC-AUC ↑ (A #1: 0.9554)")
    ax.barh(y2 + 0.18, m_auc["AP"], height=0.34, color=C_AMBER, alpha=0.88, label="AP ↑ (A #2: 0.7657)")
    ax.set_yticks(y2)
    ax.set_yticklabels([nice_label(m) for m in m_auc["method"]], fontsize=8.2)
    for tick, m in zip(ax.get_yticklabels(), m_auc["method"]):
        if m == "A":
            tick.set_fontweight("bold"); tick.set_color(C_A)
    ax.set_xlim(0.45, 1.05)
    ax.set_xlabel("Score (↑ better; Final-A Brier1 = 0.3026, #2/27)")
    ax.set_title("(b) Mammography_OpenML — Ranking Quality (AUC & AP)", fontweight="bold", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)
    clean_ax(ax)

    # Row 2: Abalone19_KEEL (5x5, 25x27=675, 32 pos, IR=129.44 — Negative Result Preserved!)
    a_sub = aba[aba["method"].isin(key_m)].sort_values("MCC", ascending=True)
    y3 = np.arange(len(a_sub))
    ax = axes[1, 0]
    cols_a = [C_A if m == "A" else (C_KDRCF if m == "KD_RCF" else (C_TEAL if m in ("ensemble", "teacher_only", "LR") else "#64748B")) for m in a_sub["method"]]
    ax.barh(y3, a_sub["MCC"], height=0.64, color=cols_a, edgecolor="#1E293B", lw=0.45)
    ax.set_yticks(y3)
    ax.set_yticklabels([nice_label(m) for m in a_sub["method"]], fontsize=8.3)
    for tick, m in zip(ax.get_yticklabels(), a_sub["method"]):
        if m == "A":
            tick.set_fontweight("bold"); tick.set_color(C_A)
    ax.set_xlim(0.0, 0.105)
    ax.set_xlabel("25-Fold Mean MCC (↑; extreme scarcity: 32 positives total)")
    ax.set_title("(c) Abalone19_KEEL (IR=129.44) — MCC (Severe Degradation)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(a_sub.iterrows()):
        ax.text(r["MCC"] + 0.0015, idx, f"{r['MCC']:.4f}", va="center", fontsize=7.8,
                fontweight="bold" if r["method"] == "A" else "normal", color=C_A if r["method"] == "A" else "#1E293B")
    clean_ax(ax)

    # Panel D: Abalone19 AUC (Verified 0.7564, NOT old 0.8087!), AP & Brier1
    ax = axes[1, 1]
    a_auc = aba[aba["method"].isin(key_m)].sort_values("AUC", ascending=True)
    y4 = np.arange(len(a_auc))
    ax.barh(y4, a_auc["AUC"], height=0.62, color=[C_A if m == "A" else C_PURPLE for m in a_auc["method"]],
            alpha=0.86, edgecolor="#1E293B", lw=0.45)
    ax.set_yticks(y4)
    ax.set_yticklabels([nice_label(m) for m in a_auc["method"]], fontsize=8.2)
    for tick, m in zip(ax.get_yticklabels(), a_auc["method"]):
        if m == "A":
            tick.set_fontweight("bold"); tick.set_color(C_A)
    ax.set_xlim(0.50, 0.96)
    ax.set_xlabel("25-Fold Mean ROC-AUC (↑; eps=1e-8 formal metric)")
    ax.set_title("(d) Abalone19_KEEL — ROC-AUC (Final-A = 0.7564, AP = 0.0408)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(a_auc.iterrows()):
        ax.text(r["AUC"] + 0.004, idx, f"{r['AUC']:.4f} (AP={r['AP']:.3f})", va="center", fontsize=7.5,
                fontweight="bold" if r["method"] == "A" else "normal", color=C_A if r["method"] == "A" else "#1E293B")
    clean_ax(ax)

    fig.suptitle("External Benchmarks (Strictly Separate from 9 Core Datasets): Mammography_OpenML (M-A) & Abalone19_KEEL (5×5)",
                 fontsize=11.6, fontweight="bold", y=0.98)
    save_fig(fig, "F12_external_generalization")


# ---------------------------------------------------------------------------
# F13: External Failure Mechanism Diagnostics (EXPLORATORY_ONLY Clearly Labeled!)
# ---------------------------------------------------------------------------
def plot_F13():
    ab = pd.read_csv(R154 / "12_ABALONE_CAUSE_AND_STAGE_ANALYSIS.csv")
    cal = pd.read_csv(R154 / "13_EXTERNAL_CALIBRATION_THRESHOLD_2x2.csv")
    gate = pd.read_csv(R154 / "14_SUPPORT_GATE_SENSITIVITY.csv")
    ef = pd.read_csv(R154 / "08_EXTERNAL_FOLD_METRICS.csv.gz")

    ab.to_csv(SRC_DIR / "F13_abalone_stage_cause_source.csv", index=False)
    cal.to_csv(SRC_DIR / "F13_cal_thresh_2x2_source.csv", index=False)
    gate.to_csv(SRC_DIR / "F13_gate_G0_G1_G2_source.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.2), facecolor="white")
    plt.subplots_adjust(hspace=0.38, wspace=0.28)

    # Panel A: Minority Positive Support per Fold (Sub, Val, Test)
    ax = axes[0, 0]
    sup = ef[ef["method"] == "A"].groupby("dataset")[["sub_n1", "val_n1", "test_n1"]].mean().loc[["Mammography_OpenML", "Abalone19_KEEL"]]
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, sup.loc["Mammography_OpenML"].values, width=w, color=C_BLUE, label="Mammography_OpenML (260 pos)")
    ax.bar(x + w / 2, sup.loc["Abalone19_KEEL"].values, width=w, color=C_A, label="Abalone19_KEEL (32 pos)")
    ax.axhline(40, color="#DC2626", ls="--", lw=1.4, label="Frozen Teacher-Pool Gate (Sub n1 > 40)")
    for i, ds_k in enumerate(["Mammography_OpenML", "Abalone19_KEEL"]):
        for j, v in enumerate(sup.loc[ds_k].values):
            ax.text(j + (-w / 2 if i == 0 else w / 2), v + 3.5, f"{v:.1f}", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Sub-Train (n1)", "Internal Val (n1)", "Outer Test (n1)"])
    ax.set_ylim(0, 195)
    ax.set_ylabel("Mean Minority Positives per Fold")
    ax.set_title("(a) Minority Support vs. Frozen >40 Support Gate", fontweight="bold", loc="left")
    ax.legend(frameon=True, facecolor="white", fontsize=7.8)
    clean_ax(ax)

    # Panel B: Abalone19 Calibration × Threshold 2×2 Diagnosis (Final-A)
    ax = axes[0, 1]
    cal_a = cal[(cal["dataset"] == "Abalone19_KEEL") & (cal["method"] == "A")].groupby(["calibration_cell", "threshold_cell"])[["MCC", "Recall", "Brier1"]].mean().reset_index()
    cal_a["cell"] = cal_a["calibration_cell"] + "\n" + cal_a["threshold_cell"]
    x2 = np.arange(len(cal_a))
    ax.bar(x2 - 0.18, cal_a["MCC"], width=0.34, color=C_A, label="MCC ↑")
    ax.bar(x2 + 0.18, cal_a["Recall"], width=0.34, color=C_BLUE, label="Recall ↑")
    ax.set_xticks(x2)
    ax.set_xticklabels(cal_a["cell"], fontsize=7.6)
    ax.set_ylabel("25-Fold Mean Score")
    ax.set_title("(b) Abalone19 Final-A: Calibration × Threshold 2×2", fontweight="bold", loc="left")
    ax.legend(frameon=True, facecolor="white", fontsize=8.0)
    for idx, (_, r) in enumerate(cal_a.iterrows()):
        ax.text(idx - 0.18, r["MCC"] + 0.008, f"{r['MCC']:.3f}", ha="center", fontsize=7.4, fontweight="bold")
    clean_ax(ax)

    # Panel C: G0 (Frozen >40) vs G1 (Gate Open) vs G2 (Guarded Platt) — EXPLORATORY_ONLY!
    ax = axes[1, 0]
    g_ab = gate[gate["dataset"] == "Abalone19_KEEL"].groupby(["method", "gate"])["MCC"].mean().unstack()
    m_ord = ["A", "KD_RCF", "noKD_RCF", "teacher_only"]
    g_ord = ["G0_frozen_gt40", "G1_teacher_pool_open", "G2_guarded_platt_open"]
    g_ab = g_ab.loc[[m for m in m_ord if m in g_ab.index], [g for g in g_ord if g in g_ab.columns]]
    x3 = np.arange(len(g_ab))
    w3 = 0.25
    for i, (gk, col, glbl) in enumerate([
        ("G0_frozen_gt40", C_SLATE, "G0: Frozen Gate (>40)"),
        ("G1_teacher_pool_open", C_AMBER, "G1: Gate Open (EXPLORATORY)"),
        ("G2_guarded_platt_open", C_PURPLE, "G2: Guarded Platt (EXPLORATORY)"),
    ]):
        if gk in g_ab.columns:
            ax.bar(x3 + (i - 1) * w3, g_ab[gk].values, width=w3, color=col, edgecolor="#1E293B", lw=0.45, label=glbl)
    ax.set_xticks(x3)
    ax.set_xticklabels([nice_label(m) for m in g_ab.index], fontsize=8.4)
    ax.set_ylim(0, 0.092)
    ax.set_ylabel("25-Fold Mean MCC (↑)")
    ax.set_title("(c) Abalone19 Support-Gate Sensitivity [EXPLORATORY_ONLY]", fontweight="bold", loc="left", color="#92400E")
    ax.legend(frameon=True, facecolor="white", fontsize=7.3, loc="upper right")
    ax.text(0.02, 0.96, "EXPLORATORY_ONLY\nDoes NOT replace\nFrozen Final-A", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.3, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF3C7", edgecolor="#D97706"))
    clean_ax(ax)

    # Panel D: Abalone19 Teacher Ranking (AUC) vs Validation-Optimized MCC Instability
    ax = axes[1, 1]
    t_ab = ab[ab["diag_block"] == "AB02_teacher"].groupby("component")[["AUC", "AP", "MCC_val_opt", "MCC_05"]].mean().reset_index()
    y4 = np.arange(len(t_ab))
    ax.barh(y4 - 0.16, t_ab["AUC"], height=0.30, color=C_TEAL, label="Teacher ROC-AUC ↑")
    ax.barh(y4 + 0.16, t_ab["MCC_val_opt"], height=0.30, color=C_A, label="Val-Opt MCC ↑")
    ax.set_yticks(y4)
    ax.set_yticklabels([c.replace("teacher_", "") for c in t_ab["component"]], fontsize=8.1)
    ax.set_xlim(0, 0.98)
    ax.set_xlabel("25-Fold Mean Score (High AUC vs. Near-Zero MCC under ~5 Val Positives)")
    ax.set_title("(d) Abalone19 Teacher Ranking vs. Threshold Instability", fontweight="bold", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)
    clean_ax(ax)

    fig.suptitle("External Failure-Mechanism Diagnostics: Minority Support Scarcity, Threshold Instability & Exploratory Gate Sensitivity",
                 fontsize=11.4, fontweight="bold", y=0.98)
    save_fig(fig, "F13_external_failure_diagnostics")


# ---------------------------------------------------------------------------
# F14: Corrected Teacher-Quality Degradation (60 QA Tasks, 119 Flips) & Label Noise
# ---------------------------------------------------------------------------
def plot_F14():
    t14 = pd.read_csv(R153 / "T14.csv")
    t14.to_csv(SRC_DIR / "F14_degradation_and_noise_source.csv", index=False)

    deg = t14[t14["variant"].str.startswith("degrade")].copy()
    deg["rate"] = deg["variant"].str.replace("degrade", "", regex=False).astype(float) * 100.0
    noi = t14[t14["variant"].str.startswith("noise")].copy()
    noi["rate"] = noi["variant"].str.replace("noise", "", regex=False).astype(float) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), facecolor="white")
    plt.subplots_adjust(hspace=0.35, wspace=0.26)
    branch_styles = [("A", C_A, "o", 2.3), ("KD_RCF", C_KDRCF, "s", 2.0), ("REL_FIXED", C_TEAL, "^", 1.8)]

    for col_i, (met, ylbl) in enumerate([("MCC", "Mean MCC (↑)"), ("Brier", "Mean Brier Score (↓)")]):
        # Top row: Teacher Degradation (QA-corrected)
        ax = axes[0, col_i]
        for br, col, mk, lw in branch_styles:
            g = deg[deg["branch"] == br].groupby("rate")[met].agg(["mean", "std"]).reset_index()
            ax.errorbar(g["rate"], g["mean"], yerr=g["std"] / np.sqrt(20), marker=mk, lw=lw, capsize=3.5,
                        color=col, label=nice_label(br))
        ax.set_xticks([5, 10, 20])
        ax.set_xticklabels(["5%", "10%", "20%"])
        ax.set_xlabel("Teacher Probability Degradation Rate")
        ax.set_ylabel(ylbl)
        ax.set_title(f"({'a' if col_i==0 else 'b'}) QA-Corrected Teacher Degradation — {met} (60 Tasks, 119 Flips)",
                     fontweight="bold", loc="left")
        ax.legend(frameon=True, facecolor="white", fontsize=8.0)
        clean_ax(ax)

        # Bottom row: Label Noise
        ax = axes[1, col_i]
        for br, col, mk, lw in branch_styles:
            g = noi[noi["branch"] == br].groupby("rate")[met].agg(["mean", "std"]).reset_index()
            ax.errorbar(g["rate"], g["mean"], yerr=g["std"] / np.sqrt(20), marker=mk, lw=lw, capsize=3.5,
                        color=col, label=nice_label(br))
        ax.set_xticks([5, 10, 20])
        ax.set_xticklabels(["5%", "10%", "20%"])
        ax.set_xlabel("Training Label Noise Rate")
        ax.set_ylabel(ylbl)
        ax.set_title(f"({'c' if col_i==0 else 'd'}) Training Label Noise — {met}", fontweight="bold", loc="left")
        ax.legend(frameon=True, facecolor="white", fontsize=8.0)
        clean_ax(ax)

    fig.suptitle("Robustness Analysis: QA-Corrected Teacher-Quality Degradation (119 Verified Flips) & Training Label Noise",
                 fontsize=11.5, fontweight="bold", y=0.98)
    save_fig(fig, "F14_teacher_degradation_and_noise")


# ---------------------------------------------------------------------------
# F15: Parameter & Architecture Sensitivity (Classification MCC + Calibration Brier/ECE)
# ---------------------------------------------------------------------------
def plot_F15():
    e14 = pd.read_csv(R145 / "EXP14_SENSITIVITY_BY_FOLD.csv")
    # Paired comparison on the exact matched datasets/folds evaluated in sensitivity sweep
    sens_ds = e14[e14["variant"] != "A_default"]["dataset"].unique()
    sub = e14[e14["dataset"].isin(sens_ds)].copy()
    agg = sub.groupby("variant")[["MCC", "Brier", "ECE", "AP"]].mean().reset_index()
    agg.to_csv(SRC_DIR / "F15_parameter_sensitivity_source.csv", index=False)

    def_row = agg[agg["variant"] == "A_default"].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0), facecolor="white")

    # Panel A: RCF Alpha Bounds Sensitivity (MCC & Brier)
    ax = axes[0]
    al = agg[agg["variant"].str.startswith("alpha_") | (agg["variant"] == "A_default")].sort_values("MCC", ascending=True)
    y = np.arange(len(al))
    ax.barh(y, al["MCC"], height=0.60, color=[C_A if v == "A_default" else C_BLUE for v in al["variant"]], edgecolor="#1E293B", lw=0.45)
    ax.set_yticks(y)
    ax.set_yticklabels([v.replace("alpha_", r"$\alpha \in [$").replace("_", ", ") + (r"$]$" if v.startswith("alpha_") else " (Default [0.5,0.95])") for v in al["variant"]], fontsize=8.0)
    ax.axvline(def_row["MCC"], color=C_A, ls="--", lw=1.0)
    ax.set_xlim(al["MCC"].min() - 0.015, al["MCC"].max() + 0.015)
    ax.set_xlabel("Matched Mean MCC (↑)")
    ax.set_title("(a) RCF Mixing-Bound Sensitivity (α)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(al.iterrows()):
        ax.text(r["MCC"] + 0.0005, idx, f"{r['MCC']:.4f}", va="center", fontsize=7.5)
    clean_ax(ax)

    # Panel B: Distillation Grid (γ, τ) & MLP-32 vs Default MLP-64-32
    ax = axes[1]
    gr = agg[agg["variant"].str.startswith("grid_") | agg["variant"].isin(["A_default", "MLP32"])].sort_values("MCC", ascending=True)
    y2 = np.arange(len(gr))
    cols2 = [C_A if v == "A_default" else (C_AMBER if v == "MLP32" else C_TEAL) for v in gr["variant"]]
    ax.barh(y2, gr["MCC"], height=0.60, color=cols2, edgecolor="#1E293B", lw=0.45)
    ax.set_yticks(y2)
    ax.set_yticklabels([v.replace("grid_", "γ=").replace("_", ", τ=") if v.startswith("grid_") else ("MLP-32 (Simpler)" if v == "MLP32" else "Default MLP-64-32") for v in gr["variant"]], fontsize=8.0)
    ax.axvline(def_row["MCC"], color=C_A, ls="--", lw=1.0)
    ax.set_xlim(gr["MCC"].min() - 0.015, gr["MCC"].max() + 0.018)
    ax.set_xlabel("Matched Mean MCC (↑)")
    ax.set_title("(b) (γ, τ) Grid & Student Architecture (MLP-32)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(gr.iterrows()):
        ax.text(r["MCC"] + 0.0005, idx, f"{r['MCC']:.4f}", va="center", fontsize=7.5)
    clean_ax(ax)

    # Panel C: Calibration Sensitivity (ΔBrier vs ΔECE across ALL 16 Sensitivity Variants — R1-m21!)
    ax = axes[2]
    ax.axvline(0, color="#94A3B8", ls="--", lw=0.9)
    ax.axhline(0, color="#94A3B8", ls="--", lw=0.9)
    for _, r in agg.iterrows():
        db = r["Brier"] - def_row["Brier"]
        de = r["ECE"] - def_row["ECE"]
        is_def = r["variant"] == "A_default"
        col = C_A if is_def else (C_AMBER if r["variant"] == "MLP32" else (C_BLUE if r["variant"].startswith("alpha_") else C_TEAL))
        ax.scatter(db, de, s=110 if is_def else 48, marker="*" if is_def else "o", color=col, edgecolors="white", lw=0.5, zorder=5)
        if is_def or r["variant"] == "MLP32" or abs(db) > 0.0015 or abs(de) > 0.004:
            ax.annotate(r["variant"], (db, de), xytext=(4, 3), textcoords="offset points", fontsize=7.2)
    ax.set_xlabel("ΔBrier vs. Default (↓ left is better)")
    ax.set_ylabel("ΔECE vs. Default (↓ lower is better)")
    ax.set_title("(c) Calibration Sensitivity Across All Variants", fontweight="bold", loc="left")
    clean_ax(ax)

    fig.suptitle("Hyperparameter & Student Architecture Sensitivity Across Classification (MCC) and Calibration (Brier, ECE)",
                 fontsize=11.4, fontweight="bold", y=0.99)
    save_fig(fig, "F15_parameter_sensitivity")


# ---------------------------------------------------------------------------
# F16: Computational Efficiency & Deployment Cost (Historical vs Live Separated!)
# ---------------------------------------------------------------------------
def plot_F16():
    cost = pd.read_csv(R154 / "17_COST_AND_FAIRNESS_AUDIT.csv")
    cost.to_csv(SRC_DIR / "F16_cost_audit_source.csv", index=False)

    key_m = ["A", "KD_RCF", "noKD_RCF", "teacher_only", "Stacking", "CBD", "KD", "XGBoost", "RF", "LR", "supervised"]
    sub = cost[cost["method"].isin(key_m)].copy()
    sub = sub.set_index("method").loc[[m for m in key_m if m in sub["method"].values]].reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), sharey=True, gridspec_kw={"wspace": 0.12}, facecolor="white")

    # Panel A: Core Training Time Decomposition (Shared Teachers vs Model Incremental)
    ax = axes[0]
    y = np.arange(len(sub))[::-1]
    t_sh = sub["core_mean_teacher_shared_s"].fillna(0).values
    t_inc = sub["core_mean_model_train_s"].fillna(0).values
    ax.barh(y, t_sh, height=0.60, color="#93C5FD", edgecolor="#1E293B", lw=0.45, label="Shared M13 Teacher Cost (s)")
    ax.barh(y, t_inc, left=t_sh, height=0.60, color=[C_A if m == "A" else C_BLUE for m in sub["method"]],
            edgecolor="#1E293B", lw=0.45, label="Method Incremental Train (s)")
    ax.set_yticks(y)
    ax.set_yticklabels([nice_label(m) for m in sub["method"]], fontsize=8.4)
    ax.set_xlabel("Core 9-DS Mean Train Time/Fold (s, T15)")
    ax.set_title("(a) Standalone vs. Shared-Teacher Cost", fontweight="bold", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.3)
    clean_ax(ax)

    # Panel B: Inference Latency & Pickle Footprint (Disclosing Non-Single-Student Path!)
    ax = axes[1]
    ax.barh(y, sub["core_mean_single_infer_ms"].fillna(0).values, height=0.60,
            color=[C_A if m == "A" else C_TEAL for m in sub["method"]], edgecolor="#1E293B", lw=0.45)
    ax.set_xlabel("Single-Sample Latency (ms; incl. 51.6% teacher branch)")
    ax.set_title("(b) Deployment Inference Latency & Size", fontweight="bold", loc="left")
    for yi, (_, r) in zip(y, sub.iterrows()):
        kb = r["core_mean_bytes_pickle"] / 1024.0
        ax.text(r["core_mean_single_infer_ms"] + 1.8, yi, f"{r['core_mean_single_infer_ms']:.1f} ms ({kb:.0f} KB)",
                va="center", fontsize=7.4)
    ax.set_xlim(0, sub["core_mean_single_infer_ms"].max() * 1.62)
    clean_ax(ax)

    # Panel C: Live Fresh Benchmark Re-Measurement (R154.1 Live Timing — Clearly Separated)
    ax = axes[2]
    full_live = [float(v) if pd.notna(v) and str(v) != "" else 0.0 for v in sub["fresh_bench_mean_full_train_s"]]
    inc_live = [float(v) if pd.notna(v) and str(v) != "" else 0.0 for v in sub["fresh_bench_mean_incremental_s"]]
    ax.barh(y - 0.16, full_live, height=0.30, color=C_PURPLE, alpha=0.88, label="Live Full Standalone Train (s)")
    ax.barh(y + 0.16, inc_live, height=0.30, color=C_AMBER, alpha=0.90, label="Live Shared-Teacher Incr. (s)")
    ax.set_xlabel("Live Standardized Train Time (s, WDBC/Sick/Ext)")
    ax.set_title("(c) LIVE Re-Measurement (Resolves full_train_s)", fontweight="bold", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.3)
    for yi, fl in zip(y, full_live):
        if fl > 0:
            ax.text(fl + 1.0, yi - 0.16, f"{fl:.1f}s", va="center", fontsize=7.4)
    ax.set_xlim(0, max(full_live) * 1.24)
    clean_ax(ax)

    fig.suptitle("Computational Efficiency & Deployment Cost Audit (Historical T15 Recovery vs. Live Standardized Re-Measurement)",
                 fontsize=11.4, fontweight="bold", y=0.99)
    save_fig(fig, "F16_computational_efficiency")


# ---------------------------------------------------------------------------
# F17: Statistical Testing (Dataset-Level Average Ranks + Paired 95% CIs & Holm)
# ---------------------------------------------------------------------------
def plot_F17():
    t17 = pd.read_csv(R153 / "T17.csv")
    t18 = pd.read_csv(R153 / "T18.csv.gz")
    t17["group"] = t17["group"].astype(str)
    t18["group"] = t18["group"].astype(str)

    # Filter Main-20 ("2" in R153 T17/T18) MCC dataset-level Friedman ranks and A-vs-baseline paired Wilcoxon-Holm
    grp_name = "2"
    ranks = t17[(t17["group"] == grp_name) & (t17["metric"] == "MCC")].sort_values("rank", ascending=True)
    pairs = t18[(t18["group"] == grp_name) & (t18["metric"] == "MCC") & (t18["left"] == "A")].copy()
    pairs = pairs.sort_values("advantage", ascending=True)

    ranks.to_csv(SRC_DIR / "F17_friedman_ranks_source.csv", index=False)
    pairs.to_csv(SRC_DIR / "F17_wilcoxon_holm_pairs_source.csv", index=False)

    fried_stat = float(ranks["Friedman"].iloc[0])
    fried_p = float(ranks["p"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 7.2), facecolor="white")

    # Panel A: Dataset-Level Average Ranks (N = 9 blocks, lower rank = better)
    y1 = np.arange(len(ranks))[::-1]
    ax1.barh(y1, ranks["rank"].values, height=0.64,
             color=[C_A if m == "A" else (C_TEAL if r <= 6.5 else "#64748B") for m, r in zip(ranks["method"], ranks["rank"])],
             edgecolor="#1E293B", lw=0.45)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([nice_label(m) for m in ranks["method"]], fontsize=8.4)
    for tick, m in zip(ax1.get_yticklabels(), ranks["method"]):
        if m == "A":
            tick.set_fontweight("bold"); tick.set_color(C_A)
    ax1.set_xlim(0, 21.5)
    ax1.set_xlabel("Dataset-Level Average Rank (↓ lower is better; N = 9 independent dataset blocks)")
    ax1.set_title(f"(a) Friedman Average Ranks (χ² = {fried_stat:.2f}, p = {fried_p:.2e})", fontweight="bold", loc="left")
    for yi, (_, r) in zip(y1, ranks.iterrows()):
        ax1.text(r["rank"] + 0.25, yi, f"{r['rank']:.2f}", va="center", fontsize=7.8,
                 fontweight="bold" if r["method"] == "A" else "normal", color=C_A if r["method"] == "A" else "#1E293B")
    clean_ax(ax1)

    # Panel B: Paired MCC Differences (Final-A minus Baseline), 95% CIs, W/T/L & Holm p-values
    y2 = np.arange(len(pairs))
    ax2.axvline(0.0, color="#DC2626", ls="--", lw=1.2)
    err_lo = np.maximum(pairs["advantage"] - pairs["low"], 0)
    err_hi = np.maximum(pairs["high"] - pairs["advantage"], 0)
    ax2.errorbar(pairs["advantage"], y2, xerr=[err_lo, err_hi], fmt="o", color=C_A,
                 ecolor="#334155", elinewidth=1.2, capsize=3.0, markersize=5.5, zorder=5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"vs. {nice_label(m)}" for m in pairs["right"]], fontsize=8.2)
    ax2.set_xlabel("Paired ΔMCC (Final-A − Baseline) & 95% CI (N = 9 datasets)")
    ax2.set_title("(b) Paired Differences, W/T/L & Holm-Adjusted p (No Holm p < 0.05)", fontweight="bold", loc="left")
    xmax = pairs["high"].max()
    ax2.set_xlim(pairs["low"].min() - 0.01, xmax + 0.14)
    for yi, (_, r) in zip(y2, pairs.iterrows()):
        ax2.text(xmax + 0.012, yi, f"{int(r['win'])}W/{int(r['tie'])}T/{int(r['loss'])}L | pH={r['holm']:.3f}",
                 va="center", fontsize=7.3, color="#1E293B")
    clean_ax(ax2)

    fig.suptitle("Dataset-Level Non-Parametric Statistical Analysis (N = 9 Dataset Blocks; Zero Fold-Level Pseudoreplication)",
                 fontsize=11.6, fontweight="bold", y=0.98)
    save_fig(fig, "F17_statistical_analysis")


if __name__ == "__main__":
    plot_F10()
    plot_F11()
    plot_F12()
    plot_F13()
    plot_F14()
    plot_F15()
    plot_F16()
    plot_F17()
    print("DONE p5_generate_exp_figures_part2.py (F10-F17)")
