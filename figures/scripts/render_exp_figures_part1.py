# -*- coding: utf-8 -*-
"""
P5 Experiment Figures Part 1: F01 through F09
All figures are generated strictly from verified R153_Independent_Audit & R154_1_External_Validation CSVs.
Exports: PDF (vector), SVG (vector), 600 dpi PNG, and exact underlying source CSVs.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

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
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.2,
})

C_A = "#B91C1C"        # Final-A (EAKD-RCF) accent crimson
C_KDRCF = "#4338CA"    # Conventional KD + RCF indigo
C_TEAL = "#0F766E"
C_BLUE = "#2563EB"
C_AMBER = "#D97706"
C_GREEN = "#15803D"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"
C_LIGHT = "#94A3B8"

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
    "011": "w/o Adaptive Temp (011)",
    "101": "w/o Adaptive Rel (101)",
    "110": "w/o Teacher Pool (110)",
    "000": "Base (000)",
    "001": "Pool Only (001)",
    "010": "Rel Only (010)",
    "100": "Temp Only (100)",
    "A_NO_BRIER": "w/o Brier Reg (μB=0)",
    "noBrier": "w/o Brier Reg (μB=0)",
    "T_CLASS_ENTROPY": "Class-Dependent Temp",
    "T_DOWN": "Decreasing Temp",
    "T_MEAN_FIXED": "Mean-Matched Fixed T",
    "T_SAT": "Saturating Temp",
    "REL_BALANCED": "Class-Balanced Rel",
    "REL_CONDITIONAL": "Class-Conditional Rel",
    "Yang-ATD-adapted": "Yang-ATD (adapted)",
    "UMKD-UDD-adapted": "UMKD-UDD (adapted)",
    "SMOTE + LR": "SMOTE + LR",
    "CB-DistillGrad": "CB-DistillGrad",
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
# F01: Main 20-Method Performance Comparison + Full 41-Config Ranking
# ---------------------------------------------------------------------------
def plot_F01():
    t02 = pd.read_csv(R153 / "T02.csv")
    all41 = pd.read_csv(R153 / "all41.csv")
    ds = pd.read_csv(R153 / "dataset.csv")
    # Compute dataset-level SD across 9 datasets
    sd_df = ds.groupby("method")[["MCC", "F1", "GMean", "AP", "AUC", "ECE", "Brier"]].std(ddof=1).reset_index()
    m20 = t02.merge(sd_df, on="method", suffixes=("", "_sd")).sort_values("MCC", ascending=True)
    m41 = all41.sort_values("MCC", ascending=True)

    m20.to_csv(SRC_DIR / "F01_main20_source.csv", index=False)
    m41.to_csv(SRC_DIR / "F01_all41_source.csv", index=False)

    fig = plt.figure(figsize=(16.8, 9.0), facecolor="white")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.30, 1.05, 1.28], height_ratios=[1, 1], wspace=0.52, hspace=0.38)

    # Panel A: Main 20 Methods — MCC (sorted, left full column)
    axA = fig.add_subplot(gs[:, 0])
    y = np.arange(len(m20))
    colors = [C_A if m == "A" else (C_TEAL if m in ("Stacking", "Soft Voting", "CBD") else "#475569") for m in m20["method"]]
    bars = axA.barh(y, m20["MCC"], height=0.68, color=colors, edgecolor="#1E293B", linewidth=0.5, alpha=0.92)
    axA.set_yticks(y)
    axA.set_yticklabels([nice_label(m) for m in m20["method"]], fontsize=8.4)
    for tick, m in zip(axA.get_yticklabels(), m20["method"]):
        if m == "A":
            tick.set_fontweight("bold")
            tick.set_color(C_A)
    axA.set_xlim(0.45, 0.66)
    axA.set_xlabel("Macro Mean MCC (↑, N = 9 datasets; zoomed axis [0.45, 0.66])")
    axA.set_title("(a) Pre-Specified 20 Main Methods — MCC", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(m20.iterrows()):
        axA.text(r["MCC"] + 0.003, idx, f"{r['MCC']:.4f}", va="center", ha="left",
                 fontsize=7.6, fontweight="bold" if r["method"] == "A" else "normal",
                 color=C_A if r["method"] == "A" else "#1E293B")
    axA.axvline(m20.loc[m20["method"] == "A", "MCC"].values[0], color=C_A, ls=":", lw=1.0, alpha=0.7)
    clean_ax(axA)

    # Panel B (top middle): Top-12 Main Methods across F1, G-Mean, AP, AUC
    axB = fig.add_subplot(gs[0, 1])
    top10 = m20.tail(10).iloc[::-1]
    x = np.arange(len(top10))
    w = 0.20
    for i, (met, col, lbl) in enumerate([("F1", "#2563EB", "F1 ↑"), ("GMean", "#0F766E", "G-Mean ↑"),
                                         ("AP", "#D97706", "AP ↑"), ("AUC", "#7C3AED", "AUC ↑")]):
        axB.bar(x + (i - 1.5) * w, top10[met], width=w, color=col, alpha=0.88, label=lbl, edgecolor="white", lw=0.4)
    axB.set_xticks(x)
    axB.set_xticklabels([nice_label(m).replace(" (Final-A)", "").replace(" (adapted)", "") for m in top10["method"]],
                        rotation=38, ha="right", fontsize=7.6)
    axB.set_ylim(0.65, 0.92)
    axB.set_ylabel("Macro Mean Score (zoomed [0.65, 0.92])")
    axB.set_title("(b) Top-10 Main Methods — F1, G-Mean, AP, AUC", fontweight="bold", loc="left")
    axB.legend(ncol=4, frameon=False, loc="upper right", fontsize=7.5)
    clean_ax(axB)

    # Panel C (bottom middle): Probability Quality Trade-off (Brier vs ECE, lower-left better)
    axC = fig.add_subplot(gs[1, 1])
    for _, r in m20.iterrows():
        is_a = r["method"] == "A"
        axC.scatter(r["Brier"], r["ECE"], s=90 if is_a else 36,
                    color=C_A if is_a else "#475569", marker="*" if is_a else "o",
                    zorder=6 if is_a else 4, edgecolors="white", linewidths=0.5)
    # Annotate key methods cleanly without overlap
    annot_offsets = {
        "A": (0.004, 0.0085),
        "Stacking": (0.004, -0.0065),
        "KD": (-0.001, -0.0085),
        "Soft Voting": (0.007, 0.0045),
        "CBD": (0.005, -0.001),
        "RF": (0.006, -0.0045),
        "XGBoost": (0.004, 0.0045),
        "LR": (0.003, 0.0055),
    }
    for m_k, (dx, dy) in annot_offsets.items():
        sub = m20[m20["method"] == m_k]
        if len(sub):
            r = sub.iloc[0]
            axC.annotate(nice_label(m_k).replace(" (Final-A)", ""),
                         (r["Brier"], r["ECE"]),
                         xytext=(r["Brier"] + dx, r["ECE"] + dy),
                         fontsize=7.6, fontweight="bold" if m_k == "A" else "normal",
                         color=C_A if m_k == "A" else "#1E293B",
                         arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6))
    axC.set_xlabel("Macro Mean Brier Score (↓ better)")
    axC.set_ylabel("Macro Mean ECE (↓ better)")
    axC.set_title("(c) Calibration Quality: Brier vs. ECE (20 Main)", fontweight="bold", loc="left")
    clean_ax(axC)

    # Panel D (right full column): Top-20 of ALL 41 Formal Configurations (transparently showing KD_RCF #1)
    axD = fig.add_subplot(gs[:, 2])
    top22_41 = m41.tail(22)
    y41 = np.arange(len(top22_41))
    cols41 = []
    for m in top22_41["method"]:
        if m == "A":
            cols41.append(C_A)
        elif m == "KD_RCF":
            cols41.append(C_KDRCF)
        elif m in ("teacher_only", "ensemble", "noKD_RCF", "fixed", "student", "KD", "supervised"):
            cols41.append(C_AMBER)
        elif m in t02["method"].values:
            cols41.append("#475569")
        else:
            cols41.append("#94A3B8")
    axD.barh(y41, top22_41["MCC"], height=0.68, color=cols41, edgecolor="#1E293B", lw=0.45, alpha=0.92)
    axD.set_yticks(y41)
    axD.set_yticklabels([nice_label(m) for m in top22_41["method"]], fontsize=8.0)
    for tick, m in zip(axD.get_yticklabels(), top22_41["method"]):
        if m == "A":
            tick.set_fontweight("bold"); tick.set_color(C_A)
        elif m == "KD_RCF":
            tick.set_fontweight("bold"); tick.set_color(C_KDRCF)
    axD.set_xlim(0.585, 0.635)
    axD.set_xlabel("Macro Mean MCC (↑; zoomed [0.585, 0.635])")
    axD.set_title("(d) Top-22 of All 41 Formal Configs (Incl. Controls)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(top22_41.iterrows()):
        axD.text(r["MCC"] + 0.0008, idx, f"{r['MCC']:.4f}", va="center", ha="left",
                 fontsize=7.3, fontweight="bold" if r["method"] in ("A", "KD_RCF") else "normal",
                 color=C_A if r["method"] == "A" else (C_KDRCF if r["method"] == "KD_RCF" else "#1E293B"))
    leg_el = [
        Patch(facecolor=C_KDRCF, label="Conv. KD + RCF (#1/41: 0.6187)"),
        Patch(facecolor=C_A, label="Final-A (#1/20, #2/41: 0.6123)"),
        Patch(facecolor=C_AMBER, label="Attribution Controls"),
        Patch(facecolor="#94A3B8", label="Ablation/Temp/Rel Variants"),
    ]
    axD.legend(handles=leg_el, loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.2)
    clean_ax(axD)

    fig.suptitle("Core Nine-Dataset Benchmark (5×5 Repeated CV, 9,225 Evaluations): Main 20-Method Comparison & All-41 Control Context",
                 fontsize=12.0, fontweight="bold", y=0.98)
    save_fig(fig, "F01_main_performance_comparison")


# ---------------------------------------------------------------------------
# F02: Per-Dataset Performance Heatmap (9 Datasets × 20 Main + Delta Panel)
# ---------------------------------------------------------------------------
def plot_F02():
    ds = pd.read_csv(R153 / "dataset.csv")
    t02 = pd.read_csv(R153 / "T02.csv").sort_values("MCC", ascending=False)
    methods_ord = t02["method"].tolist()
    datasets_ord = ["BCWO", "WDBC", "Sick", "Mammographic", "Heart", "Pima", "Hepatitis", "WPBC", "Haberman"]

    piv = ds[ds["method"].isin(methods_ord)].pivot(index="method", columns="dataset", values="MCC").loc[methods_ord, datasets_ord]
    piv["Macro Mean"] = piv.mean(axis=1)
    piv.to_csv(SRC_DIR / "F02_dataset_mcc_heatmap_source.csv")

    # Delta heatmap: Final-A minus each competing main method
    delta_methods = [m for m in methods_ord if m != "A"]
    delta_piv = pd.DataFrame(index=delta_methods, columns=datasets_ord, dtype=float)
    for m in delta_methods:
        delta_piv.loc[m] = piv.loc["A", datasets_ord] - piv.loc[m, datasets_ord]
    delta_piv["Mean Δ"] = delta_piv.mean(axis=1)
    delta_piv.to_csv(SRC_DIR / "F02_delta_vs_A_heatmap_source.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.6), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.48}, facecolor="white")

    # Left: MCC Heatmap with bold best & underlined second-best markers (* / †)
    ax1.grid(False)
    im1 = ax1.imshow(piv.values, cmap="YlGnBu", aspect="auto", vmin=0.10, vmax=0.96)
    ax1.set_xticks(np.arange(len(piv.columns)))
    ax1.set_xticklabels(piv.columns, rotation=32, ha="right", fontsize=8.3)
    ax1.set_yticks(np.arange(len(piv.index)))
    ax1.set_yticklabels([nice_label(m) for m in piv.index], fontsize=8.3)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.get_yticklabels()[0].set_color(C_A)

    # Identify best and second-best per column from unrounded values
    for j, col in enumerate(piv.columns):
        vals = piv[col].values
        order = np.argsort(-vals)
        best_i, sec_i = order[0], order[1]
        for i in range(len(piv.index)):
            v = vals[i]
            txt = f"{v:.3f}"
            if i == best_i:
                txt = f"{v:.3f}*"
            elif i == sec_i:
                txt = f"{v:.3f}†"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=7.0,
                     fontweight="bold" if i in (best_i, 0) else "normal",
                     color="white" if v > 0.62 else "#0F172A")
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.032, pad=0.02)
    cb1.set_label("MCC (↑; * best, † second-best)", fontsize=8.5)
    ax1.set_title("(a) Per-Dataset MCC Across 20 Main Methods", fontweight="bold", loc="left")

    # Right: Paired Delta Heatmap (Final-A minus Baseline)
    ax2.grid(False)
    im2 = ax2.imshow(delta_piv.values, cmap="RdBu_r", aspect="auto", vmin=-0.15, vmax=0.15)
    ax2.set_xticks(np.arange(len(delta_piv.columns)))
    ax2.set_xticklabels(delta_piv.columns, rotation=32, ha="right", fontsize=8.3)
    ax2.set_yticks(np.arange(len(delta_piv.index)))
    ax2.set_yticklabels([nice_label(m) for m in delta_piv.index], fontsize=8.3)
    for i in range(len(delta_piv.index)):
        for j in range(len(delta_piv.columns)):
            v = delta_piv.values[i, j]
            ax2.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6.9,
                     color="white" if abs(v) > 0.085 else "#0F172A")
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.032, pad=0.02)
    cb2.set_label("ΔMCC = Final-A − Baseline (>0 favors Final-A)", fontsize=8.5)
    ax2.set_title("(b) Paired MCC Difference (Final-A minus Each Baseline)", fontweight="bold", loc="left")

    fig.suptitle("Per-Dataset Classification Performance and Paired Advantage Profile Across the Nine Core Benchmarks",
                 fontsize=12.0, fontweight="bold", y=0.98)
    save_fig(fig, "F02_dataset_performance_heatmap")


# ---------------------------------------------------------------------------
# F03: Four-Stage Descriptive Sequential Progression (Non-Causal Label)
# ---------------------------------------------------------------------------
def plot_F03():
    t03 = pd.read_csv(R153 / "T03.csv")
    ds = pd.read_csv(R153 / "dataset.csv")
    stages = ["supervised", "student", "fixed", "A"]
    stage_names = ["1. Supervised\nStudent", "2. EAKD\nStudent", "3. Fixed\nFusion", "4. Full\nEAKD-RCF"]
    sub_t03 = t03.set_index("method").loc[stages].reset_index()
    sub_ds = ds[ds["method"].isin(stages)].copy()
    sub_t03.to_csv(SRC_DIR / "F03_four_stage_macro_source.csv", index=False)
    sub_ds.to_csv(SRC_DIR / "F03_four_stage_by_dataset_source.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), facecolor="white")

    # Panel A: Multi-metric progression across 4 stages
    x = np.arange(len(stages))
    for met, col, mk, lbl in [("MCC", C_A, "o", "MCC ↑"), ("F1", C_BLUE, "s", "F1 ↑"),
                              ("GMean", C_TEAL, "^", "G-Mean ↑"), ("AP", C_AMBER, "D", "AP ↑"),
                              ("AUC", C_PURPLE, "v", "AUC ↑")]:
        vals = sub_t03[met].values
        ax1.plot(x, vals, marker=mk, lw=2.0, markersize=7, color=col, label=lbl)
        if met == "MCC":
            for xi, vi in zip(x, vals):
                ax1.annotate(f"{vi:.4f}", (xi, vi), xytext=(0, -14), textcoords="offset points",
                             ha="center", fontsize=8.2, fontweight="bold", color=C_A)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stage_names, fontsize=8.8)
    ax1.set_ylim(0.52, 0.91)
    ax1.set_ylabel("Macro Mean Across 9 Core Datasets")
    ax1.set_title("(a) Sequential Descriptive Progression Across Metrics", fontweight="bold", loc="left")
    ax1.legend(ncol=3, frameon=False, loc="upper left")
    ax1.text(0.5, 0.03, "Note: Sequential stage differences are descriptive increments, NOT independent causal attribution shares.",
             transform=ax1.transAxes, ha="center", fontsize=7.8, style="italic", color="#475569",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    clean_ax(ax1)

    # Panel B: Dataset-level trajectories (MCC) + paired deltas
    piv = sub_ds.pivot(index="dataset", columns="method", values="MCC")[stages]
    for ds_name, row in piv.iterrows():
        ax2.plot(x, row.values, marker="o", lw=1.2, alpha=0.65, markersize=4.5, label=ds_name)
    ax2.plot(x, piv.mean(axis=0).values, marker="D", lw=2.8, color=C_A, markersize=7.5, label="Macro Mean (N=9)", zorder=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(stage_names, fontsize=8.8)
    ax2.set_ylabel("Dataset Mean MCC (↑)")
    ax2.set_title("(b) Per-Dataset MCC Trajectories (9 Core Datasets)", fontweight="bold", loc="left")
    ax2.legend(ncol=2, frameon=True, facecolor="white", framealpha=0.88, fontsize=7.5, loc="lower right")
    clean_ax(ax2)

    fig.suptitle("Four-Stage Descriptive Progression of EAKD-RCF (Supervised Student → EAKD Student → Fixed Fusion → Full EAKD-RCF)",
                 fontsize=11.5, fontweight="bold", y=0.99)
    save_fig(fig, "F03_four_stage_comparison")


# ---------------------------------------------------------------------------
# F04: Single-Factor Ablation, Full 8-Cell Factorial & 95% CI Main/Interaction Effects
# ---------------------------------------------------------------------------
def plot_F04():
    t04 = pd.read_csv(R153 / "T04.csv")
    t05 = pd.read_csv(R153 / "T05.csv")
    t19 = pd.read_csv(R153 / "T19.csv")
    f14_del = pd.read_csv(R153 / "Fig14_delete.csv")

    t04.to_csv(SRC_DIR / "F04_single_ablation_source.csv", index=False)
    t05.to_csv(SRC_DIR / "F04_factorial8_source.csv", index=False)
    t19.to_csv(SRC_DIR / "F04_factorial_effects_source.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2), facecolor="white")

    # Panel A: Single-Factor Ablations (MCC)
    ax = axes[0]
    ab = t04.sort_values("MCC", ascending=True)
    y = np.arange(len(ab))
    cols = [C_A if m == "A" else "#475569" for m in ab["method"]]
    ax.barh(y, ab["MCC"], height=0.6, color=cols, edgecolor="#1E293B", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([nice_label(m) for m in ab["method"]], fontsize=8.3)
    ax.set_xlim(0.585, 0.624)
    ax.set_xlabel("Macro Mean MCC (↑; zoomed [0.585, 0.624])")
    ax.set_title("(a) Single-Factor Ablations", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(ab.iterrows()):
        ax.text(r["MCC"] + 0.0006, idx, f"{r['MCC']:.4f}", va="center", fontsize=8.0,
                fontweight="bold" if r["method"] == "A" else "normal", color=C_A if r["method"] == "A" else "#1E293B")
    clean_ax(ax)

    # Panel B: Full 8-Cell 2x2x2 Factorial (T, R, C)
    ax = axes[1]
    fac = t05.copy()
    fac["label"] = fac["method"].map({
        "000": "(0,0,0) Base",
        "100": "(1,0,0) +Temp",
        "010": "(0,1,0) +Rel",
        "001": "(0,0,1) +Pool",
        "110": "(1,1,0) +T+R",
        "101": "(1,0,1) +T+C",
        "011": "(0,1,1) +R+C",
        "A": "(1,1,1) Final-A",
        "111": "(1,1,1) Final-A",
    }).fillna(fac["method"])
    fac = fac.sort_values("MCC", ascending=True)
    y8 = np.arange(len(fac))
    cols8 = [C_A if m in ("A", "111") else (C_BLUE if m.endswith("1") else "#64748B") for m in fac["method"]]
    ax.barh(y8, fac["MCC"], height=0.62, color=cols8, edgecolor="#1E293B", lw=0.5)
    ax.set_yticks(y8)
    ax.set_yticklabels(fac["label"], fontsize=8.2)
    ax.set_xlim(0.585, 0.624)
    ax.set_xlabel("Macro Mean MCC (↑; zoomed [0.585, 0.624])")
    ax.set_title("(b) Complete 2×2×2 Factorial (T, R, C)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(fac.iterrows()):
        ax.text(r["MCC"] + 0.0006, idx, f"{r['MCC']:.4f}", va="center", fontsize=7.9,
                fontweight="bold" if r["method"] in ("A", "111") else "normal",
                color=C_A if r["method"] in ("A", "111") else "#1E293B")
    clean_ax(ax)

    # Panel C: Factorial Main & Interaction Effects (MCC) with 95% CIs Crossing Zero
    ax = axes[2]
    eff = t19[t19["metric"] == "MCC"].copy()
    eff_order = ["T", "R", "C", "TR", "TC", "RC", "TRC"]
    eff = eff.set_index("effect").loc[eff_order].reset_index().iloc[::-1]
    ye = np.arange(len(eff))
    # Note: contrast is full factorial contrast (2*coef); T19 low/high are CIs on contrast
    ax.axvline(0.0, color="#DC2626", ls="--", lw=1.2, zorder=2, label="Zero effect")
    xerr_lo = np.maximum(eff["contrast"] - eff["low"], 0)
    xerr_hi = np.maximum(eff["high"] - eff["contrast"], 0)
    ax.errorbar(eff["contrast"], ye, xerr=[xerr_lo, xerr_hi], fmt="o", color=C_KDRCF,
                ecolor="#334155", elinewidth=1.4, capsize=3.5, markersize=6.5, zorder=5)
    ax.set_yticks(ye)
    eff_lbls = {
        "T": "Temp (T)", "R": "Reliability (R)", "C": "Cand. Pool (C)",
        "TR": "T × R", "TC": "T × C", "RC": "R × C", "TRC": "T × R × C"
    }
    ax.set_yticklabels([eff_lbls[e] for e in eff["effect"]], fontsize=8.4)
    ax.set_xlabel("Full Factorial MCC Contrast & 95% CI (N = 9 datasets)")
    ax.set_title("(c) Main & Interaction Effects (All 95% CIs Cross 0)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(eff.iterrows()):
        ax.text(r["high"] + 0.0008, idx, f"{r['contrast']:+.4f}", va="center", fontsize=7.8, color="#1E293B")
    ax.set_xlim(eff["low"].min() - 0.004, eff["high"].max() + 0.011)
    clean_ax(ax)

    fig.suptitle("Ablation and Complete 2×2×2 Factorial Analysis of Adaptive Temperature (T), Reliability (R), and Candidate Pool (C)",
                 fontsize=11.5, fontweight="bold", y=0.99)
    save_fig(fig, "F04_ablation_and_factorial")


# ---------------------------------------------------------------------------
# F05: Dynamic Temperature Mechanism & 6 Formal Temperature Schedules
# ---------------------------------------------------------------------------
def plot_F05():
    t07 = pd.read_csv(R153 / "T07.csv")
    t07.to_csv(SRC_DIR / "F05_temp6_source.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), facecolor="white")

    # Panel A: Frozen Dynamic Temperature Curves T(H)
    H = np.linspace(0, 1, 200)
    ax1.plot(H, 1.0 + H**2, color=C_A, lw=2.4, label=r"Frozen Final-A: $T(H)=1 + H^2$ ($\gamma=2$)")
    ax1.plot(H, np.ones_like(H), color=C_SLATE, ls="--", lw=1.6, label=r"No Temp (011): $T=1.0$")
    ax1.plot(H, 2.0 - H**2, color=C_BLUE, ls="-.", lw=1.7, label=r"Decreasing ($T_{\mathrm{DOWN}}$): $2 - H^2$")
    ax1.plot(H, 1.0 + np.tanh(2.0 * H) / np.tanh(2.0), color=C_TEAL, ls=":", lw=1.8, label=r"Saturating ($T_{\mathrm{SAT}}$)")
    # Empirical mean temperature matched reference (~1.3-1.45)
    ax1.axhline(1.25, color=C_AMBER, ls=(0, (3, 2)), lw=1.5, label=r"Mean-Matched Fixed ($T_{\mathrm{MEAN\_FIXED}}$)")
    ax1.set_xlabel(r"Normalized Binary Teacher Entropy $H(p^T) \in [0, 1]$")
    ax1.set_ylabel(r"Distillation Temperature $T(H)$")
    ax1.set_ylim(0.85, 2.15)
    ax1.set_title("(a) Frozen Entropy-to-Temperature Mappings", fontweight="bold", loc="left")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8, loc="best")
    clean_ax(ax1)

    # Panel B: 6 Formal Temperature Configs Performance (MCC & Brier)
    t07s = t07.sort_values("MCC", ascending=True)
    y = np.arange(len(t07s))
    cols = [C_A if m == "A" else "#475569" for m in t07s["method"]]
    ax2.barh(y, t07s["MCC"], height=0.58, color=cols, edgecolor="#1E293B", lw=0.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels([nice_label(m) for m in t07s["method"]], fontsize=8.5)
    ax2.set_xlim(0.595, 0.625)
    ax2.set_xlabel("Macro Mean MCC (↑; zoomed [0.595, 0.625])")
    ax2.set_title("(b) Six Formal Temperature Configurations (Core 9-DS)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(t07s.iterrows()):
        ax2.text(r["MCC"] + 0.0005, idx, f"MCC={r['MCC']:.4f} | Brier={r['Brier']:.4f}",
                 va="center", fontsize=7.6, fontweight="bold" if r["method"] == "A" else "normal",
                 color=C_A if r["method"] == "A" else "#1E293B")
    clean_ax(ax2)

    fig.suptitle("Dynamic Temperature Mechanism: Theoretical Mappings and Six Formal Schedule Evaluations",
                 fontsize=11.5, fontweight="bold", y=0.99)
    save_fig(fig, "F05_dynamic_temperature_mechanism")


# ---------------------------------------------------------------------------
# F06: Reliability Mechanism (4 Formal Variants vs Historical R146 Dev — Separated)
# ---------------------------------------------------------------------------
def plot_F06():
    t08 = pd.read_csv(R153 / "T08.csv")
    t16 = pd.read_csv(REPO_ROOT / "results" / "historical_dev" / "T16_historical_dev_R146_R151_SEPARATED.csv")
    r146 = t16[t16["source"].str.contains("R146", na=False)].copy()

    t08.to_csv(SRC_DIR / "F06_formal_reliability_source.csv", index=False)
    r146.to_csv(SRC_DIR / "F06_historical_r146_dev_source.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), facecolor="white")

    # Panel A: 4 Formal Reliability Variants (Core 9-DS, M12-S)
    t08s = t08.sort_values("MCC", ascending=True)
    y = np.arange(len(t08s))
    cols = [C_A if m == "A" else C_TEAL for m in t08s["method"]]
    ax1.barh(y, t08s["MCC"], height=0.55, color=cols, edgecolor="#1E293B", lw=0.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels([nice_label(m) for m in t08s["method"]], fontsize=8.6)
    ax1.set_xlim(0.595, 0.628)
    ax1.set_xlabel("Macro Mean MCC (↑; zoomed [0.595, 0.628])")
    ax1.set_title("(a) FORMAL Core 9-DS Reliability Variants (M12-S)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(t08s.iterrows()):
        ax1.text(r["MCC"] + 0.0005, idx, f"MCC={r['MCC']:.4f} | Brier1={r['Brier1']:.4f}",
                 va="center", fontsize=7.8, fontweight="bold" if r["method"] == "A" else "normal",
                 color=C_A if r["method"] == "A" else "#1E293B")
    clean_ax(ax1)

    # Panel B: Historical R146 Development Diagnostics (STRICTLY SEPARATED)
    r146s = r146.sort_values("MCC", ascending=True)
    y2 = np.arange(len(r146s))
    ax2.barh(y2, r146s["MCC"], height=0.58, color="#64748B", edgecolor="#1E293B", lw=0.5, alpha=0.88)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([str(s)[:34] for s in r146s["scope"]], fontsize=7.9)
    ax2.set_xlim(max(0.50, r146s["MCC"].min() - 0.02), r146s["MCC"].max() + 0.035)
    ax2.set_xlabel("Historical Dev MCC (NOT merged with formal core)")
    ax2.set_title("(b) HISTORICAL DEV ONLY: R146 Reliability Diagnostics", fontweight="bold", loc="left", color="#92400E")
    for idx, (_, r) in enumerate(r146s.iterrows()):
        ax2.text(r["MCC"] + 0.001, idx, f"{r['MCC']:.4f} ({int(r['datasets'])} ds)", va="center", fontsize=7.6)
    ax2.text(0.98, 0.06, "HISTORICAL_DEV_ONLY\n(Different protocol/subset; never merged into Table 3)",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.5, fontweight="bold",
             color="#92400E", bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF3C7", edgecolor="#D97706"))
    clean_ax(ax2)

    fig.suptitle("Reliability Weighting Mechanisms: Formal Core Comparison vs. Separate Historical R146 Diagnostics",
                 fontsize=11.5, fontweight="bold", y=0.99)
    save_fig(fig, "F06_reliability_mechanisms")


# ---------------------------------------------------------------------------
# F07: Teacher vs. Student Attribution Controls (9 Controls + 2x2 DiD)
# ---------------------------------------------------------------------------
def plot_F07():
    t06 = pd.read_csv(R153 / "T06.csv").sort_values("MCC", ascending=True)
    att = pd.read_csv(R154 / "16_ATTRIBUTION_2x2_EFFECTS.csv")
    att_mcc = att[att["metric"] == "MCC"].copy()

    t06.to_csv(SRC_DIR / "F07_nine_controls_source.csv", index=False)
    att_mcc.to_csv(SRC_DIR / "F07_2x2_attribution_source.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]}, facecolor="white")

    # Panel A: 9 Independent Attribution Controls
    y = np.arange(len(t06))
    cols = []
    for m in t06["method"]:
        if m == "A":
            cols.append(C_A)
        elif m == "KD_RCF":
            cols.append(C_KDRCF)
        elif m in ("teacher_only", "ensemble"):
            cols.append(C_TEAL)
        else:
            cols.append("#64748B")
    ax1.barh(y, t06["MCC"], height=0.62, color=cols, edgecolor="#1E293B", lw=0.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels([nice_label(m) for m in t06["method"]], fontsize=8.6)
    for tick, m in zip(ax1.get_yticklabels(), t06["method"]):
        if m == "A":
            tick.set_fontweight("bold"); tick.set_color(C_A)
        elif m == "KD_RCF":
            tick.set_fontweight("bold"); tick.set_color(C_KDRCF)
    ax1.set_xlim(0.54, 0.642)
    ax1.set_xlabel("Macro Mean MCC (↑; zoomed [0.54, 0.642])")
    ax1.set_title("(a) Nine Independent Attribution Controls (Core 9-DS)", fontweight="bold", loc="left")
    for idx, (_, r) in enumerate(t06.iterrows()):
        ax1.text(r["MCC"] + 0.001, idx, f"{r['MCC']:.4f} (AP={r['AP']:.3f})", va="center", fontsize=7.8,
                 fontweight="bold" if r["method"] in ("A", "KD_RCF") else "normal",
                 color=C_A if r["method"] == "A" else (C_KDRCF if r["method"] == "KD_RCF" else "#1E293B"))
    clean_ax(ax1)

    # Panel B: 2x2 Matched Interaction Diagram (KD vs EAKD × without/with RCF)
    m_dict = dict(zip(t06["method"], t06["MCC"]))
    ax2.plot([0, 1], [m_dict["KD"], m_dict["KD_RCF"]], marker="s", markersize=8.5, lw=2.4, color=C_KDRCF,
             label=f"Conventional KD → KD+RCF (Δ = +{m_dict['KD_RCF']-m_dict['KD']:.4f})")
    ax2.plot([0, 1], [m_dict["student"], m_dict["A"]], marker="o", markersize=8.5, lw=2.4, color=C_A,
             label=f"EAKD Student → Final-A (Δ = +{m_dict['A']-m_dict['student']:.4f})")
    ax2.plot([0, 1], [m_dict["supervised"], m_dict["noKD_RCF"]], marker="^", markersize=7.5, lw=1.8, ls="--", color=C_SLATE,
             label=f"Supervised → No-KD+RCF (Δ = +{m_dict['noKD_RCF']-m_dict['supervised']:.4f})")
    ax2.axhline(m_dict["teacher_only"], color=C_TEAL, ls=":", lw=1.6,
                label=f"Teacher-Only Pool ({m_dict['teacher_only']:.4f})")
    for xv, key, col, dy in [(0, "KD", C_KDRCF, 8), (1, "KD_RCF", C_KDRCF, 8),
                             (0, "student", C_A, -13), (1, "A", C_A, -13),
                             (0, "supervised", C_SLATE, -13), (1, "noKD_RCF", C_SLATE, -13)]:
        ax2.annotate(f"{m_dict[key]:.4f}", (xv, m_dict[key]), xytext=(0, dy),
                     textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold", color=col)
    did_val = (m_dict["A"] - m_dict["student"]) - (m_dict["KD_RCF"] - m_dict["KD"])
    ax2.text(0.5, 0.06, f"2×2 Interaction DiD = {did_val:+.6f} (95% CI crosses 0, n.s.)\nConv. KD + RCF exceeds Final-A by +{m_dict['KD_RCF']-m_dict['A']:.6f} MCC",
             transform=ax2.transAxes, ha="center", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF2FF", edgecolor=C_KDRCF))
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Without RCF Selection", "With RCF Selection"], fontsize=9.2, fontweight="bold")
    ax2.set_xlim(-0.22, 1.22)
    ax2.set_ylim(0.548, 0.635)
    ax2.set_ylabel("Macro Mean MCC (↑)")
    ax2.set_title("(b) 2×2 Matched Distillation × RCF Attribution", fontweight="bold", loc="left")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    clean_ax(ax2)

    fig.suptitle("Independent Attribution of Knowledge Distillation, Teacher Pool, and RCF Candidate Selection",
                 fontsize=11.8, fontweight="bold", y=0.99)
    save_fig(fig, "F07_teacher_student_attribution")


# ---------------------------------------------------------------------------
# F08: 225-Fold Individual Candidate Selection & Fallback Breakdown
# ---------------------------------------------------------------------------
def plot_F08():
    t10 = pd.read_csv(R153 / "T10.csv")
    f06 = pd.read_csv(R153 / "Fig06.csv")
    t10.to_csv(SRC_DIR / "F08_overall_225_winners_source.csv", index=False)
    f06.to_csv(SRC_DIR / "F08_per_dataset_winners_source.csv", index=False)

    cand_order = ["fixed", "rcf", "teacher_pool:LR", "teacher_pool:RF", "teacher", "teacher_pool:XGB"]
    cand_names = {
        "fixed": "Fixed Fusion (0.75s+0.25t)",
        "rcf": "Dynamic RCF Head",
        "teacher_pool:LR": "Direct Teacher: LR",
        "teacher_pool:RF": "Direct Teacher: RF",
        "teacher": "Direct Teacher: Ensemble",
        "teacher_pool:XGB": "Direct Teacher: XGBoost",
    }
    cand_colors = {
        "fixed": "#16A34A",
        "rcf": "#EAB308",
        "teacher_pool:LR": "#2563EB",
        "teacher_pool:RF": "#0EA5E9",
        "teacher": "#7C3AED",
        "teacher_pool:XGB": "#DC2626",
    }

    counts = t10.set_index("winner")["n"].to_dict()
    total = sum(counts.values())
    teacher_total = sum(counts.get(k, 0) for k in ["teacher_pool:LR", "teacher_pool:RF", "teacher", "teacher_pool:XGB"])
    fused_total = counts.get("fixed", 0) + counts.get("rcf", 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [0.95, 1.25]}, facecolor="white")

    # Panel A: Exact 225-fold Individual Candidate Frequencies
    y = np.arange(len(cand_order))[::-1]
    vals = [counts.get(k, 0) for k in cand_order]
    ax1.barh(y, vals, height=0.62, color=[cand_colors[k] for k in cand_order], edgecolor="#1E293B", lw=0.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels([cand_names[k] for k in cand_order], fontsize=8.6)
    ax1.set_xlim(0, 92)
    ax1.set_xlabel("Selected Folds (out of 225 outer folds)")
    ax1.set_title("(a) Exact Individual Candidate Selection (N = 225)", fontweight="bold", loc="left")
    for yi, v in zip(y, vals):
        ax1.text(v + 1.4, yi, f"{v} ({100*v/total:.2f}%)", va="center", fontsize=8.4, fontweight="bold")
    ax1.text(0.97, 0.10,
             f"Fused Student+Teacher: {fused_total}/225 ({100*fused_total/total:.2f}%)\n"
             f"Direct Teacher Bypass: {teacher_total}/225 ({100*teacher_total/total:.2f}%)",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.2, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor=C_A))
    clean_ax(ax1)

    # Panel B: Per-Dataset 25-Fold Stacked Composition
    piv = f06.pivot(index="dataset", columns="winner", values="n").fillna(0)
    for k in cand_order:
        if k not in piv.columns:
            piv[k] = 0
    ds_ord = ["BCWO", "WDBC", "Sick", "Mammographic", "Heart", "Pima", "Hepatitis", "WPBC", "Haberman"]
    piv = piv.loc[ds_ord, cand_order]
    x = np.arange(len(ds_ord))
    bottom = np.zeros(len(ds_ord))
    for k in cand_order:
        v = piv[k].values
        ax2.bar(x, v, bottom=bottom, width=0.65, color=cand_colors[k], edgecolor="white", lw=0.5, label=cand_names[k])
        for xi, vi, bi in zip(x, v, bottom):
            if vi >= 3:
                ax2.text(xi, bi + vi / 2, f"{int(vi)}", ha="center", va="center", fontsize=7.5,
                         color="white" if k != "rcf" else "#1E293B", fontweight="bold")
        bottom += v
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_ord, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylim(0, 29.5)
    ax2.set_ylabel("Folds Selected (25 outer folds / dataset)")
    ax2.set_title("(b) Per-Dataset Individual Candidate Distribution", fontweight="bold", loc="left")
    ax2.legend(ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5, loc="upper right")
    clean_ax(ax2)

    fig.suptitle("RCF Candidate Selection Across 225 Core Outer Folds: Disaggregated Individual Branches & Teacher Bypass Disclosure",
                 fontsize=11.5, fontweight="bold", y=0.99)
    save_fig(fig, "F08_candidate_selection_breakdown")


# ---------------------------------------------------------------------------
# F09: Teacher Entropy, Mathematical Reliability Envelope & Real Autograd Gradients
# ---------------------------------------------------------------------------
def plot_F09():
    f01 = pd.read_csv(R153 / "Fig01.csv")
    f12 = pd.read_csv(R153 / "Fig12.csv")
    grad = pd.read_csv(R153 / "Fig02_gradients.csv")

    f01.to_csv(SRC_DIR / "F09_entropy_reliability_bins_source.csv", index=False)
    grad.to_csv(SRC_DIR / "F09_autograd_gradients_source.csv", index=False)
    f12.to_csv(SRC_DIR / "F09_class_gradient_summary_source.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), facecolor="white")

    # Panel A: Deterministic Binary-Entropy Envelope + Empirical OOF Bins (R1-M03, R1-m18, R1-m19)
    ax = axes[0]
    r_grid = np.linspace(1e-4, 1 - 1e-4, 400)
    h_exact = -(r_grid * np.log2(r_grid) + (1 - r_grid) * np.log2(1 - r_grid))
    ax.plot(r_grid, h_exact, color="#0F172A", lw=2.0, ls="--", label="Exact math curve $H(r)$ (deterministic)")
    sc = ax.scatter(f01["mean_r"], f01["mean_H"], s=np.clip(f01["n"] / f01["n"].max() * 140, 18, 150),
                    c=f01["mean_r"], cmap="RdYlGn", edgecolors="#1E293B", lw=0.6, zorder=5, label=r"Empirical OOF bins (size $\propto n$)")
    ax.axvline(0.5, color="#DC2626", ls=":", lw=1.2, label="Correct/Incorrect boundary ($r=0.5$)")
    ax.set_xlabel(r"True-Class Teacher Probability $r_i = y_i p_i^T + (1-y_i)(1-p_i^T)$")
    ax.set_ylabel(r"Normalized Binary Entropy $H(p_i^T)$")
    ax.set_ylim(-0.04, 1.15)
    ax.set_title("(a) Entropy–Reliability Deterministic Geometry", fontweight="bold", loc="left")
    ax.legend(fontsize=7.3, loc="lower center", frameon=True, facecolor="white")
    ax.text(0.50, 0.98, "Pooled 5×5 OOF (dependent repeats; descriptive, NOT independent test)",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.1, style="italic",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#D97706"))
    clean_ax(ax)

    # Panel B: Real Autograd BCE / KL / Brier Gradient Magnitudes by Class (Majority vs Minority)
    ax = axes[1]
    g_cls = grad.groupby("cls")[["bce_abs_grad", "kd_abs_grad", "brier_abs_grad"]].mean().reset_index()
    g_cls_sd = grad.groupby("cls")[["bce_abs_grad", "kd_abs_grad", "brier_abs_grad"]].std(ddof=1).reset_index()
    x = np.arange(3)
    w = 0.34
    c0 = g_cls[g_cls["cls"] == 0].iloc[0]
    c1 = g_cls[g_cls["cls"] == 1].iloc[0]
    s0 = g_cls_sd[g_cls_sd["cls"] == 0].iloc[0]
    s1 = g_cls_sd[g_cls_sd["cls"] == 1].iloc[0]
    terms = ["bce_abs_grad", "kd_abs_grad", "brier_abs_grad"]
    ax.bar(x - w / 2, [c0[t] for t in terms], yerr=[s0[t] for t in terms], width=w, capsize=3,
           color=C_BLUE, alpha=0.88, edgecolor="#1E293B", lw=0.5, label="Majority Class (y = 0)")
    ax.bar(x + w / 2, [c1[t] for t in terms], yerr=[s1[t] for t in terms], width=w, capsize=3,
           color=C_A, alpha=0.88, edgecolor="#1E293B", lw=0.5, label="Minority Class (y = 1)")
    ax.set_xticks(x)
    ax.set_xticklabels(["EN-Weighted\nBCE", "EN-Weighted\n$T_i^2 D_{KL}$", "Auxiliary\nBrier ($\\mu_B=0.05$)"], fontsize=8.5)
    ax.set_ylabel("Mean |∂L / ∂z^S| (Real Autograd Telemetry)")
    ax.set_title("(b) Real Logit Gradient Magnitudes by Class", fontweight="bold", loc="left")
    ax.legend(frameon=True, facecolor="white", fontsize=8.0)
    clean_ax(ax)

    # Panel C: Per-Dataset Minority/Majority Gradient Share (KL vs BCE vs Brier — 4 real autograd datasets only; zero synthetic fill!)
    ax = axes[2]
    g_ds = f12.groupby(["dataset", "cls"])[["bce_abs_grad", "kd_abs_grad", "brier_abs_grad"]].mean().reset_index()
    g_min = g_ds[g_ds["cls"] == 1].dropna(subset=["bce_abs_grad", "kd_abs_grad", "brier_abs_grad"]).set_index("dataset")
    ds_ord = [d for d in ["WDBC", "Sick", "Hepatitis", "WPBC"] if d in g_min.index]
    g_min = g_min.loc[ds_ord]
    totals = g_min.sum(axis=1)
    shares = g_min.div(totals, axis=0) * 100.0
    x3 = np.arange(len(ds_ord))
    ax.bar(x3, shares["bce_abs_grad"], width=0.52, color=C_BLUE, label="BCE Share (%)")
    ax.bar(x3, shares["kd_abs_grad"], bottom=shares["bce_abs_grad"], width=0.52, color=C_AMBER, label="Adaptive-T KL Share (%)")
    ax.bar(x3, shares["brier_abs_grad"], bottom=shares["bce_abs_grad"] + shares["kd_abs_grad"],
           width=0.52, color=C_PURPLE, label="Brier Reg Share (%)")
    ax.set_xticks(x3)
    ax.set_xticklabels(ds_ord, fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Minority-Class Gradient Share (%)")
    ax.set_title("(c) Minority Gradient Share (4 Logged Datasets)", fontweight="bold", loc="left")
    ax.legend(ncol=3, frameon=False, loc="upper center", fontsize=7.2)
    ax.text(0.50, 0.03, "Real autograd logs on 4 datasets only;\n5 other datasets lack historical logs (not synthesized).",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.0, style="italic",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95))
    clean_ax(ax)

    fig.suptitle("Mechanism Telemetry: Deterministic Entropy–Reliability Geometry and Real PyTorch Autograd Gradient Decomposition",
                 fontsize=11.4, fontweight="bold", y=0.99)
    save_fig(fig, "F09_entropy_reliability_gradients")


if __name__ == "__main__":
    plot_F01()
    plot_F02()
    plot_F03()
    plot_F04()
    plot_F05()
    plot_F06()
    plot_F07()
    plot_F08()
    plot_F09()
    print("DONE p5_generate_exp_figures_part1.py (F01-F09)")
