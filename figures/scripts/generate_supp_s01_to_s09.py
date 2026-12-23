# -*- coding: utf-8 -*-
"""
R156.2 Supplementary Figure Refinement — Batch 1: Supplementary Figs. S1, S2a, S2b, S3–S9 (10 figures).
Author-aligned Times New Roman publication style, exact R156.1 verified data, zero internal codes.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from supp_style import (
    CAND6_COLORS, COLOR_CBD, COLOR_EAKD, COLOR_KD, COLOR_KDRCF, COLOR_STACK,
    COLOR_TEACH, COLOR_TONLY, COLOR_VOTE, COLOR_XGB, DOUBLE_COL_IN,
    EFF_NEG, EFF_POS, MM_TO_IN, SD_DIR,
    add_bottom_panel_title, apply_supp_style, canon_dataset, canon_method,
    get_color, get_linestyle, get_marker, save_supp_figure,
)


# =============================================================================
# Fig. S1: Dataset-wise MCC performance heatmap (20 primary + Conventional KD+RCF)
# =============================================================================
def build_s01():
    df = pd.read_csv(SD_DIR / "FigS01_dataset_mcc_heatmap.csv")
    df["canon"] = df["method"].map(canon_method)
    df = df.sort_values("Macro Mean", ascending=False).reset_index(drop=True)

    ds_cols = ["BCWO", "Haberman", "Heart", "Hepatitis", "Mammographic", "Pima", "Sick", "WDBC", "WPBC", "Macro Mean"]
    mat = df[ds_cols].to_numpy(dtype=float)

    # Verify critical numbers
    eakd_val = float(df.loc[df["canon"] == "EAKD-RCF", "Macro Mean"].iloc[0])
    kdrcf_val = float(df.loc[df["canon"] == "Conventional KD+RCF", "Macro Mean"].iloc[0])
    assert abs(eakd_val - 0.612250435) < 1e-6
    assert abs(kdrcf_val - 0.618654308) < 1e-6

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 134.0 * MM_TO_IN))
    fig.subplots_adjust(left=0.22, right=0.88, top=0.97, bottom=0.12)

    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.05, vmax=0.96)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#333333")
        sp.set_linewidth(0.75)

    # White subtle cell gridlines + bold separator before Macro Mean
    ax.set_xticks(np.arange(len(ds_cols) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(df) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.axvline(8.5, color="#111111", lw=1.5, zorder=5)

    # Cell annotations
    for i in range(mat.shape[0]):
        is_eakd = df.loc[i, "canon"] == "EAKD-RCF"
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "#FFFFFF" if val >= 0.62 else "#111111"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=7.3, fontweight="bold" if (j == 9 or is_eakd) else "normal",
                    color=txt_col)

    ax.set_xticks(range(len(ds_cols)))
    ax.set_xticklabels(ds_cols, rotation=28, ha="right", fontsize=8.2)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["canon"].tolist(), fontsize=8.0)
    for t in ax.get_yticklabels():
        if t.get_text() == "EAKD-RCF":
            t.set_fontweight("bold")
            t.set_color(COLOR_EAKD)
        elif t.get_text() == "Conventional KD+RCF":
            t.set_fontweight("bold")
            t.set_color(COLOR_KDRCF)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025)
    cbar.set_label("MCC (decimal, 25-fold mean)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)

    return save_supp_figure(fig, "FigS01_Dataset_Wise_MCC_Heatmap")


# =============================================================================
# Fig. S2a: Comparison of alternative temperature mappings
# =============================================================================
def build_s02a():
    df = pd.read_csv(SD_DIR / "FigS02a_temperature_6configs.csv")
    temp_map = {
        "A": r"EAKD-RCF: $T(H) = 1 + H^2$",
        "T_SAT": r"Saturating: $1 + (1-e^{-2H})/(1-e^{-2})$",
        "T_CLASS_ENTROPY": "Class-normalized entropy",
        "T_MEAN_FIXED": "Mean-matched fixed T",
        "T_DOWN": r"Decreasing: $2 - H^2$",
        "011": "Fixed T = 2.0",
    }
    temp_col = {
        "A": COLOR_EAKD,
        "T_SAT": COLOR_TEACH,
        "T_CLASS_ENTROPY": COLOR_VOTE,
        "T_MEAN_FIXED": COLOR_CBD,
        "T_DOWN": COLOR_KDRCF,
        "011": COLOR_STACK,
    }
    df["clean_lbl"] = df["method"].map(temp_map)
    df = df.sort_values("MCC", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 96.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.30,
                  left=0.25, right=0.98, top=0.95, bottom=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Horizontal bars on zoomed range (explicitly noted!) with MCC + Brier labels
    y = np.arange(len(df))
    cols = [temp_col[m] for m in df["method"]]
    bars = ax_a.barh(y, df["MCC"], height=0.60, color=cols, edgecolor="#FFFFFF", lw=0.7, alpha=0.90, zorder=3)
    for yi, row in zip(y, df.itertuples()):
        ax_a.text(row.MCC + 0.0004, yi, f"{row.MCC:.4f} (BS {row.Brier:.4f})",
                  ha="left", va="center", fontsize=7.3,
                  fontweight="bold" if row.method == "A" else "normal",
                  color=COLOR_EAKD if row.method == "A" else "#222222")

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(df["clean_lbl"].tolist(), fontsize=7.8)
    for t in ax_a.get_yticklabels():
        if "EAKD-RCF" in t.get_text():
            t.set_fontweight("bold")
            t.set_color(COLOR_EAKD)
    ax_a.set_xlim(0.595, 0.6235)
    ax_a.set_xticks([0.595, 0.600, 0.605, 0.610, 0.615])
    ax_a.set_xlabel("Macro-averaged MCC (zoomed: 0.595–0.6235)", fontsize=8.3)
    ax_a.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_a, "(a) Macro-averaged MCC (six schedules)", y_offset=-0.46, fontsize=8.9)

    # Panel (b): Frozen analytical temperature functions T(H)
    H = np.linspace(0.0, 1.0, 200)
    T_eakd = 1.0 + H ** 2
    T_sat = 1.0 + (1.0 - np.exp(-2.0 * H)) / (1.0 - np.exp(-2.0))
    T_down = 2.0 - H ** 2
    T_fixed = np.full_like(H, 2.0)

    ax_b.plot(H, T_eakd, color=COLOR_EAKD, lw=2.0, ls="-", marker="o", markevery=40, markersize=4.5,
              label=r"EAKD-RCF: $1 + H^2$", zorder=5)
    ax_b.plot(H, T_sat, color=COLOR_TEACH, lw=1.7, ls="--", marker="s", markevery=40, markersize=4.2,
              label=r"Saturating: $1 + (1-e^{-2H})/(1-e^{-2})$", zorder=4)
    ax_b.plot(H, T_down, color=COLOR_KDRCF, lw=1.7, ls="-.", marker="^", markevery=40, markersize=4.5,
              label=r"Decreasing: $2 - H^2$", zorder=4)
    ax_b.plot(H, T_fixed, color=COLOR_STACK, lw=1.5, ls=":", marker="D", markevery=40, markersize=4.0,
              label="Fixed T = 2.0", zorder=3)
    ax_b.axhspan(1.01, 1.86, color="#F4F6F9", alpha=0.65, zorder=0)
    ax_b.text(0.98, 0.97, "Shaded band:\ndataset mean-T range", ha="right", va="bottom",
              fontsize=6.9, style="italic", color="#555555",
              bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.80))

    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.92, 2.10)
    ax_b.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_b.set_yticks([1.0, 1.25, 1.50, 1.75, 2.0])
    ax_b.set_xlabel("Normalized predictive entropy H", fontsize=8.4)
    ax_b.set_ylabel("Distillation temperature T(H)", fontsize=8.4)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2, frameon=False,
                fontsize=7.1, handlelength=1.8, columnspacing=0.7)
    add_bottom_panel_title(ax_b, "(b) Frozen analytical temperature functions T(H)", y_offset=-0.46, fontsize=8.9)

    return save_supp_figure(fig, "FigS02a_Temperature_Mechanisms")


# =============================================================================
# Fig. S2b: Comparison of teacher reliability-control mechanisms
# =============================================================================
def build_s02b():
    df = pd.read_csv(SD_DIR / "FigS02b_reliability_formal_4configs.csv")
    rel_map = {
        "A": "Global reliability (EAKD-RCF)",
        "REL_BALANCED": "Class-balanced reliability",
        "101": "Fixed reliability (λ = 0.275)",
        "REL_CONDITIONAL": "Class-conditional reliability",
    }
    rel_col = {
        "A": COLOR_EAKD,
        "REL_BALANCED": COLOR_TEACH,
        "101": COLOR_STACK,
        "REL_CONDITIONAL": COLOR_KDRCF,
    }
    order = ["A", "REL_BALANCED", "101", "REL_CONDITIONAL"]
    df = df.set_index("method").loc[order].reset_index()
    df["clean_lbl"] = df["method"].map(rel_map)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 96.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.0], wspace=0.25,
                  left=0.08, right=0.985, top=0.94, bottom=0.33)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Classification metrics (MCC, F1-score, G-Mean)
    mets_a = [("MCC", "MCC"), ("F1", "F1-score"), ("GMean", "G-Mean")]
    x_a = np.arange(len(mets_a))
    w = 0.18
    for idx, row in enumerate(df.itertuples()):
        offs = (idx - 1.5) * w
        vals = [getattr(row, m[0]) for m in mets_a]
        ax_a.bar(x_a + offs, vals, width=w * 0.92, color=rel_col[row.method],
                 edgecolor="#FFFFFF", lw=0.6, label=row.clean_lbl, zorder=3)
        for xi, v in zip(x_a + offs, vals):
            ax_a.text(xi, v + 0.004, f"{v:.4f}", ha="center", va="bottom",
                      rotation=90, fontsize=6.9,
                      fontweight="bold" if row.method == "A" else "normal",
                      color=COLOR_EAKD if row.method == "A" else "#222222")

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([m[1] for m in mets_a], fontsize=8.4)
    ax_a.set_ylim(0.55, 0.855)
    ax_a.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax_a.set_ylabel("Macro-averaged score (higher = better)", fontsize=8.4)
    ax_a.grid(axis="x", visible=False)
    add_bottom_panel_title(ax_a, "(a) Classification metrics across reliability schemes", y_offset=-0.16, fontsize=8.9)

    # Panel (b): Probability quality metrics (ECE, Brier, BS1)
    mets_b = [("ECE", "ECE"), ("Brier", "Brier"), ("Brier1", "BS1")]
    x_b = np.arange(len(mets_b))
    for idx, row in enumerate(df.itertuples()):
        offs = (idx - 1.5) * w
        vals = [getattr(row, m[0]) for m in mets_b]
        ax_b.bar(x_b + offs, vals, width=w * 0.92, color=rel_col[row.method],
                 edgecolor="#FFFFFF", lw=0.6, zorder=3)
        for xi, v in zip(x_b + offs, vals):
            ax_b.text(xi, v + 0.004, f"{v:.4f}", ha="center", va="bottom",
                      rotation=90, fontsize=6.9,
                      fontweight="bold" if row.method == "A" else "normal",
                      color=COLOR_EAKD if row.method == "A" else "#222222")

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([m[1] for m in mets_b], fontsize=8.4)
    ax_b.set_ylim(0.0, 0.295)
    ax_b.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax_b.set_ylabel("Probability error (lower = better)", fontsize=8.4)
    ax_b.grid(axis="x", visible=False)
    add_bottom_panel_title(ax_b, "(b) Probability quality metrics across reliability schemes", y_offset=-0.16, fontsize=8.9)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.008),
               ncol=2, frameon=False, fontsize=7.9, columnspacing=1.5)

    return save_supp_figure(fig, "FigS02b_Reliability_Mechanisms")


# =============================================================================
# Fig. S3: External failure diagnostics and support-threshold analyses on Abalone19
# =============================================================================
def build_s03():
    df_a = pd.read_csv(SD_DIR / "FigS03a_abalone_teacher_stages.csv")
    df_b = pd.read_csv(SD_DIR / "FigS03b_abalone_cal_thresh_2x2_exploratory.csv")
    df_c = pd.read_csv(SD_DIR / "FigS03c_abalone_gate_G0_G1_G2_exploratory.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 140.0 * MM_TO_IN))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.0],
                  hspace=0.52, wspace=0.28, left=0.19, right=0.985, top=0.92, bottom=0.14)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # --- Panel (a): Teacher ranking (AUC) vs. thresholded MCC on Abalone19 ---
    t_lbl = {
        "teacher_LR_raw": "LR teacher (raw)",
        "teacher_LR_calibrated": "LR teacher (Platt)",
        "teacher_RF_raw": "RF teacher (raw)",
        "teacher_RF_calibrated": "RF teacher (Platt)",
        "teacher_XGB_raw": "XGBoost teacher (raw)",
        "teacher_XGB_calibrated": "XGBoost teacher (Platt)",
        "teacher_weighted_ensemble": "Teacher Ensemble",
    }
    order_a = ["teacher_LR_raw", "teacher_LR_calibrated", "teacher_weighted_ensemble",
               "teacher_XGB_raw", "teacher_XGB_calibrated", "teacher_RF_raw", "teacher_RF_calibrated"]
    sub_a = df_a.set_index("method_or_component").loc[order_a].reset_index()
    ya = np.arange(len(sub_a))[::-1]
    h = 0.36
    ax_a.barh(ya + h / 2, sub_a["AUC"], height=h, color=COLOR_STACK, edgecolor="#FFFFFF", lw=0.5, label="AUC")
    ax_a.barh(ya - h / 2, sub_a["MCC"], height=h, color=COLOR_EAKD, edgecolor="#FFFFFF", lw=0.5, label="MCC")
    for yp, row in zip(ya, sub_a.itertuples()):
        ax_a.text(row.AUC + 0.015, yp + h / 2, f"{row.AUC:.3f}", ha="left", va="center", fontsize=6.9, color=COLOR_STACK)
        ax_a.text(row.MCC + 0.015, yp - h / 2, f"{row.MCC:.3f}", ha="left", va="center", fontsize=6.9, color=COLOR_EAKD)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([t_lbl[m] for m in sub_a["method_or_component"]], fontsize=7.6)
    ax_a.set_xlim(0.0, 1.02)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_xlabel("25-fold mean score on Abalone19", fontsize=8.2)
    ax_a.grid(axis="y", visible=False)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False, fontsize=7.6)
    add_bottom_panel_title(ax_a, "(a) Teacher ranking (AUC) vs. thresholded MCC", y_offset=-0.30, fontsize=8.8)

    # --- Panel (b): Calibration × threshold diagnostic (exploratory) ---
    cond_order = [
        ("Auto_Original | val_opt_MCC", "Auto +\nVal MCC"),
        ("RAW | val_opt_MCC", "Raw +\nVal MCC"),
        ("Platt | val_opt_MCC", "Platt +\nVal MCC"),
        ("RAW | fixed_0.5", "Raw +\nFixed 0.5"),
        ("Platt | fixed_0.5", "Platt +\nFixed 0.5"),
    ]
    meth_b = ["A", "KD_RCF", "ensemble"]
    x_b = np.arange(len(cond_order))
    wb = 0.24
    for idx, m in enumerate(meth_b):
        sub_m = df_b[df_b["method_or_component"] == m].set_index("condition")
        vals = [float(sub_m.loc[c[0], "MCC"]) for c in cond_order]
        cm = canon_method(m)
        ax_b.bar(x_b + (idx - 1) * wb, vals, width=wb * 0.92, color=get_color(cm),
                 edgecolor="#FFFFFF", lw=0.5, label=cm, zorder=3)
    ax_b.axhline(0.0, color="#444444", lw=0.75)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([c[1] for c in cond_order], fontsize=7.0)
    ax_b.set_ylim(-0.008, 0.088)
    ax_b.set_ylabel("MCC (25-fold mean)", fontsize=8.2)
    ax_b.grid(axis="x", visible=False)
    ax_b.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#D5D9E0", fontsize=7.0)
    ax_b.text(0.97, 0.44, "Fixed 0.5 collapses\nto MCC ≈ 0.000", transform=ax_b.transAxes,
              ha="right", va="center", fontsize=7.0, style="italic", color="#666666")
    add_bottom_panel_title(ax_b, "(b) Calibration and threshold sensitivity (exploratory)", y_offset=-0.30, fontsize=8.8)

    # --- Panel (c): Support-threshold gate sensitivity (exploratory, ZERO G0/G1/G2 codes!) ---
    gate_order = [
        ("G0_frozen_gt40", "Primary support gate\n(min class > 40)"),
        ("G1_teacher_pool_open", "Relaxed support gate\n(teachers admitted)"),
        ("G2_guarded_platt_open", "Relaxed gate +\nguarded Platt"),
    ]
    meth_c = ["A", "KD_RCF", "noKD_RCF", "teacher_only"]
    x_c = np.arange(len(gate_order))
    wc = 0.19
    for idx, m in enumerate(meth_c):
        sub_m = df_c[df_c["method_or_component"] == m].set_index("condition")
        vals = [float(sub_m.loc[g[0], "MCC"]) for g in gate_order]
        bs1s = [float(sub_m.loc[g[0], "Brier1"]) for g in gate_order]
        cm = canon_method(m)
        xs = x_c + (idx - 1.5) * wc
        ax_c.bar(xs, vals, width=wc * 0.88, color=get_color(cm), edgecolor="#FFFFFF", lw=0.6, label=cm, zorder=3)
        for xi, v, b1 in zip(xs, vals, bs1s):
            ax_c.text(xi, v + 0.0018, f"{v:.3f}\n({b1:.2f})", ha="center", va="bottom",
                      fontsize=6.6, fontweight="bold" if m == "A" else "normal",
                      color=COLOR_EAKD if m == "A" else "#222222", linespacing=1.08)

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([g[1] for g in gate_order], fontsize=8.0)
    ax_c.set_ylim(0.0, 0.090)
    ax_c.set_ylabel("MCC (25-fold mean)", fontsize=8.3)
    ax_c.grid(axis="x", visible=False)
    ax_c.text(0.99, 0.96, "Bar labels: MCC (BS1)", transform=ax_c.transAxes,
              ha="right", va="top", fontsize=7.2, style="italic", color="#444444",
              bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#D5D9E0", lw=0.5))
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, -0.23), ncol=4, frameon=False,
                fontsize=7.6, columnspacing=1.0)
    add_bottom_panel_title(ax_c, "(c) Candidate support-threshold sensitivity on Abalone19 (exploratory)", y_offset=-0.40, fontsize=8.8)

    return save_supp_figure(fig, "FigS03_Abalone19_Failure_Diagnostics")


# =============================================================================
# Fig. S4: Robustness under teacher-quality degradation (a) & training-label noise (b)
# =============================================================================
def build_s04():
    df_deg = pd.read_csv(SD_DIR / "FigS04a_teacher_degradation_corrected119.csv")
    df_noi = pd.read_csv(SD_DIR / "FigS04b_label_noise_robustness.csv")

    # Verify critical R156.1 authoritative values
    a10 = float(df_deg[(df_deg["branch"] == "A") & (df_deg["rate"] == 0.10)]["MCC_mean"].iloc[0])
    a20 = float(df_deg[(df_deg["branch"] == "A") & (df_deg["rate"] == 0.20)]["MCC_mean"].iloc[0])
    k20 = float(df_deg[(df_deg["branch"] == "KD_RCF") & (df_deg["rate"] == 0.20)]["MCC_mean"].iloc[0])
    assert abs(a10 - 0.893005) < 1e-5
    assert abs(a20 - 0.891511) < 1e-5
    assert abs(k20 - 0.893132) < 1e-5

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 92.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, wspace=0.24, left=0.085, right=0.985, top=0.95, bottom=0.27)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    branches = ["A", "KD_RCF", "REL_FIXED"]
    rates_pct = [5, 10, 20]

    # Panel (a): Teacher-quality degradation + zoomed inset for closely spaced curves
    for b in branches:
        sub = df_deg[df_deg["branch"] == b].sort_values("rate")
        cm = canon_method(b)
        ax_a.plot(sub["rate"] * 100.0, sub["MCC_mean"], color=get_color(cm),
                  ls=get_linestyle(cm), marker=get_marker(cm), lw=1.9 if b == "A" else 1.6,
                  markersize=5.6 if b == "A" else 5.0, markeredgecolor="#FFFFFF", markeredgewidth=0.6,
                  label=cm, zorder=5 if b == "A" else 4)

    ax_a.set_xlim(3.5, 21.5)
    ax_a.set_xticks(rates_pct)
    ax_a.set_xticklabels(["5%", "10%", "20%"])
    ax_a.set_ylim(0.795, 0.920)
    ax_a.set_xlabel("Teacher-degradation rate (%)", fontsize=8.5)
    ax_a.set_ylabel("Mean MCC (20 matched folds)", fontsize=8.5)

    # Highlight box & non-occluding zoomed inset in lower empty region [0.795..0.875]
    ax_a.add_patch(Rectangle((4.2, 0.888), 16.6, 0.017, fc="none", ec="#555555", lw=0.75, ls="--", zorder=3))
    ax_ain = ax_a.inset_axes([0.11, 0.09, 0.82, 0.50])
    ax_ain.set_facecolor("#FAFBFD")
    for sp in ax_ain.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#555555"); sp.set_linewidth(0.7)
    ax_ain.grid(True, color="#E5E9F0", lw=0.45, ls="--")
    for b in branches:
        sub = df_deg[df_deg["branch"] == b].sort_values("rate")
        cm = canon_method(b)
        ax_ain.plot(sub["rate"] * 100.0, sub["MCC_mean"], color=get_color(cm),
                    ls=get_linestyle(cm), marker=get_marker(cm), lw=1.6, markersize=4.8,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5)
    ax_ain.set_xlim(4.0, 21.0)
    ax_ain.set_xticks([5, 10, 20])
    ax_ain.set_xticklabels(["5%", "10%", "20%"], fontsize=7.0)
    ax_ain.set_ylim(0.8885, 0.9045)
    ax_ain.set_yticks([0.890, 0.895, 0.900])
    ax_ain.tick_params(labelsize=7.0, length=2.0, pad=1.5)
    ax_ain.set_title(r"Zoomed view: MCC $\in$ [0.8885, 0.9045]", fontsize=7.2, pad=2.0, color="#333333")
    add_bottom_panel_title(ax_a, "(a) Teacher-quality degradation", y_offset=-0.22, fontsize=9.0)

    # Panel (b): Training-label noise + zoomed inset at 5%-10%
    for b in branches:
        sub = df_noi[df_noi["branch"] == b].sort_values("rate")
        cm = canon_method(b)
        ax_b.plot(sub["rate"] * 100.0, sub["MCC_mean"], color=get_color(cm),
                  ls=get_linestyle(cm), marker=get_marker(cm), lw=1.9 if b == "A" else 1.6,
                  markersize=5.6 if b == "A" else 5.0, markeredgecolor="#FFFFFF", markeredgewidth=0.6,
                  zorder=5 if b == "A" else 4)

    ax_b.set_xlim(3.5, 21.5)
    ax_b.set_xticks(rates_pct)
    ax_b.set_xticklabels(["5%", "10%", "20%"])
    ax_b.set_ylim(0.795, 0.920)
    ax_b.set_xlabel("Training-label noise rate (%)", fontsize=8.5)
    ax_b.set_ylabel("Mean MCC (20 matched folds)", fontsize=8.5)

    # Zoomed inset at 5%-10% placed cleanly in lower-left empty area (ZERO curve overlap!)
    ax_b.add_patch(Rectangle((4.3, 0.863), 6.4, 0.020, fc="none", ec="#555555", lw=0.75, ls="--", zorder=3))
    ax_bin = ax_b.inset_axes([0.10, 0.06, 0.38, 0.35])
    ax_bin.set_facecolor("#FAFBFD")
    for sp in ax_bin.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#555555"); sp.set_linewidth(0.7)
    ax_bin.grid(True, color="#E5E9F0", lw=0.45, ls="--")
    for b in branches:
        sub = df_noi[(df_noi["branch"] == b) & (df_noi["rate"] <= 0.11)].sort_values("rate")
        cm = canon_method(b)
        ax_bin.plot(sub["rate"] * 100.0, sub["MCC_mean"], color=get_color(cm),
                    ls=get_linestyle(cm), marker=get_marker(cm), lw=1.5, markersize=4.5,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5)
    ax_bin.set_xlim(4.4, 10.6)
    ax_bin.set_xticks([5, 10])
    ax_bin.set_xticklabels(["5%", "10%"], fontsize=7.0)
    ax_bin.set_ylim(0.863, 0.883)
    ax_bin.set_yticks([0.865, 0.873, 0.881])
    ax_bin.tick_params(labelsize=7.0, length=2.0, pad=1.5)
    ax_bin.set_title("Zoom: 5%–10% noise", fontsize=7.1, pad=2.0, color="#333333")
    add_bottom_panel_title(ax_b, "(b) Training-label noise", y_offset=-0.22, fontsize=9.0)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.015),
               ncol=3, frameon=False, fontsize=8.0, columnspacing=1.3)

    return save_supp_figure(fig, "FigS04_Robustness_Analysis")


# =============================================================================
# Fig. S5: Hyperparameter and student-architecture sensitivity (40 matched folds)
# =============================================================================
def build_s05():
    df = pd.read_csv(SD_DIR / "FigS05_hyperparameter_sensitivity.csv").set_index("variant")
    assert abs(float(df.loc["A_default", "MCC_mean"]) - 0.656158) < 1e-5
    assert abs(float(df.loc["MLP32", "MCC_mean"]) - 0.658260) < 1e-5

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 98.0 * MM_TO_IN))
    gs_outer = GridSpec(1, 3, figure=fig, width_ratios=[1.34, 1.08, 0.90], wspace=0.30,
                        left=0.075, right=0.985, top=0.94, bottom=0.25)

    # --- Panel (a): (gamma, tau) 2x4 heatmap ---
    ax_a = fig.add_subplot(gs_outer[0, 0])
    gammas = [0.5, 2.0]
    taus = [0.4, 0.5, 0.6, 0.7]
    mat_a = np.full((2, 4), np.nan)
    bs_a = np.full((2, 4), np.nan)
    lookup_a = {
        (0.5, 0.4): "grid_0.5_0.4", (0.5, 0.6): "grid_0.5_0.6", (0.5, 0.7): "grid_0.5_0.7",
        (2.0, 0.4): "grid_2_0.4", (2.0, 0.5): "A_default", (2.0, 0.6): "grid_2_0.6", (2.0, 0.7): "grid_2_0.7",
    }
    for i, g in enumerate(gammas):
        for j, t in enumerate(taus):
            key = lookup_a.get((g, t))
            if key is not None:
                mat_a[i, j] = df.loc[key, "MCC_mean"]
                bs_a[i, j] = df.loc[key, "Brier_mean"]

    cmap_a = plt.cm.YlGnBu.copy()
    cmap_a.set_bad(color="#ECEFF3")
    im_a = ax_a.imshow(mat_a, aspect="auto", cmap=cmap_a, vmin=0.625, vmax=0.660)
    ax_a.grid(False)
    for sp in ax_a.spines.values():
        sp.set_visible(True); sp.set_color("#333333"); sp.set_linewidth(0.75)

    for i in range(2):
        for j in range(4):
            if np.isnan(mat_a[i, j]):
                ax_a.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///", ec="#9AA5B4", lw=0.5))
                ax_a.text(j, i, "N/E", ha="center", va="center", fontsize=7.5, style="italic", color="#666666")
            else:
                v = mat_a[i, j]
                is_def = (i == 1 and j == 1)
                col_t = "#FFFFFF" if v >= 0.646 else "#111111"
                tag = "\nDefault" if is_def else ""
                ax_a.text(j, i, f"{v:.4f}\n(BS {bs_a[i, j]:.4f}){tag}", ha="center", va="center",
                          fontsize=6.1, fontweight="bold" if is_def else "normal", color=col_t, linespacing=1.15)
                if is_def:
                    ax_a.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=COLOR_EAKD, lw=2.0, zorder=6))

    ax_a.set_xticks(range(4))
    ax_a.set_xticklabels([f"{t:.1f}" for t in taus], fontsize=8.0)
    ax_a.set_yticks(range(2))
    ax_a.set_yticklabels(["γ = 0.5", "γ = 2.0"], fontsize=8.0)
    ax_a.set_xlabel("Reliability threshold τ", fontsize=8.3)
    add_bottom_panel_title(ax_a, "(a) Entropy exponent & reliability threshold", y_offset=-0.24, fontsize=8.6)

    # --- Panel (b): (alpha_min, alpha_max) 3x3 heatmap ---
    ax_b = fig.add_subplot(gs_outer[0, 1])
    amins = [0.1, 0.3, 0.5]
    amaxs = [0.7, 0.9, 0.95]
    mat_b = np.zeros((3, 3))
    bs_b = np.zeros((3, 3))
    for i, ami in enumerate(amins):
        for j, ama in enumerate(amaxs):
            key = "A_default" if (ami == 0.5 and ama == 0.95) else f"alpha_{ami}_{ama}"
            mat_b[i, j] = df.loc[key, "MCC_mean"]
            bs_b[i, j] = df.loc[key, "Brier_mean"]

    ax_b.imshow(mat_b, aspect="auto", cmap="YlGnBu", vmin=0.625, vmax=0.660)
    ax_b.grid(False)
    for sp in ax_b.spines.values():
        sp.set_visible(True); sp.set_color("#333333"); sp.set_linewidth(0.75)

    for i in range(3):
        for j in range(3):
            v = mat_b[i, j]
            is_def = (i == 2 and j == 2)
            col_t = "#FFFFFF" if v >= 0.646 else "#111111"
            tag = "\nDefault" if is_def else ""
            ax_b.text(j, i, f"{v:.4f}\n(BS {bs_b[i, j]:.4f}){tag}", ha="center", va="center",
                      fontsize=6.6, fontweight="bold" if is_def else "normal", color=col_t, linespacing=1.12)
            if is_def:
                ax_b.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=COLOR_EAKD, lw=2.0, zorder=6))

    ax_b.set_xticks(range(3))
    ax_b.set_xticklabels(["0.70", "0.90", "0.95"], fontsize=8.0)
    ax_b.set_yticks(range(3))
    ax_b.set_yticklabels(["0.10", "0.30", "0.50"], fontsize=8.0)
    ax_b.set_xlabel(r"Upper fusion bound $\alpha_{\max}$", fontsize=8.3)
    ax_b.set_ylabel(r"Lower bound $\alpha_{\min}$", fontsize=8.2)
    add_bottom_panel_title(ax_b, "(b) Fusion-weight bounds", y_offset=-0.24, fontsize=8.6)

    # --- Panel (c): Student architecture (split stacked axes so MCC and Brier/ECE never share a unit scale!) ---
    gs_c = gs_outer[0, 2].subgridspec(2, 1, hspace=0.45)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])

    arch_keys = ["A_default", "MLP32"]
    arch_lbls = ["MLP-64-32\n(Default)", "MLP-32"]
    arch_cols = [COLOR_EAKD, COLOR_STACK]
    xc = np.arange(2)

    mccs = [df.loc[k, "MCC_mean"] for k in arch_keys]
    ax_c1.bar(xc, mccs, width=0.50, color=arch_cols, edgecolor="#FFFFFF", lw=0.7, zorder=3)
    for xi, v, col in zip(xc, mccs, arch_cols):
        ax_c1.text(xi, v + 0.0008, f"{v:.4f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)
    ax_c1.set_xticks(xc)
    ax_c1.set_xticklabels(arch_lbls, fontsize=7.6)
    ax_c1.set_ylim(0.640, 0.665)
    ax_c1.set_yticks([0.645, 0.655, 0.665])
    ax_c1.set_ylabel("MCC", fontsize=8.2)
    ax_c1.grid(axis="x", visible=False)

    w2 = 0.30
    briers = [df.loc[k, "Brier_mean"] for k in arch_keys]
    eces = [df.loc[k, "ECE_mean"] for k in arch_keys]
    ax_c2.bar(xc - w2 / 2, briers, width=w2 * 0.9, color=COLOR_TEACH, edgecolor="#FFFFFF", lw=0.6, label="Brier", zorder=3)
    ax_c2.bar(xc + w2 / 2, eces, width=w2 * 0.9, color=COLOR_CBD, edgecolor="#FFFFFF", lw=0.6, label="ECE", zorder=3)
    for xi, b_v, e_v in zip(xc, briers, eces):
        ax_c2.text(xi - w2 / 2, b_v + 0.0012, f"{b_v:.4f}", ha="center", va="bottom", fontsize=6.6, color="#222222")
        ax_c2.text(xi + w2 / 2, e_v + 0.0012, f"{e_v:.4f}", ha="center", va="bottom", fontsize=6.6, color="#222222")
    ax_c2.set_xticks(xc)
    ax_c2.set_xticklabels(arch_lbls, fontsize=7.6)
    ax_c2.set_ylim(0.068, 0.084)
    ax_c2.set_yticks([0.070, 0.075, 0.080])
    ax_c2.set_ylabel("Error", fontsize=8.2)
    ax_c2.grid(axis="x", visible=False)
    ax_c2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.35), ncol=2, frameon=False,
                 fontsize=7.2, handlelength=1.1, columnspacing=0.8)
    add_bottom_panel_title(ax_c2, "(c) Student architecture", y_offset=-0.65, fontsize=8.6)

    return save_supp_figure(fig, "FigS05_Hyperparameter_Architecture_Sensitivity")


# =============================================================================
# Fig. S6: Computational cost and deployment efficiency (cohorts strictly separated!)
# =============================================================================
def build_s06():
    df_cpu = pd.read_csv(SD_DIR / "FigS06a_fresh_cpu_3ds_benchmark.csv")
    df_hist = pd.read_csv(SD_DIR / "FigS06b_historical_225fold_cost.csv")
    df_br = pd.read_csv(SD_DIR / "FigS06c_deployment_branch_cost.csv")

    df_cpu["canon"] = df_cpu["method"].map(canon_method)
    df_hist["canon"] = df_hist["method"].map(canon_method)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 150.0 * MM_TO_IN))
    gs = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.62,
                  left=0.185, right=0.985, top=0.96, bottom=0.10)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel (a): Matched single-threaded CPU training breakdown (s) ---
    sub_a = df_cpu.sort_values("standalone_full_train_s", ascending=True).reset_index(drop=True)
    ya = np.arange(len(sub_a))
    shared_t = sub_a["shared_teacher_s"].to_numpy()
    inc_t = sub_a["shared_teacher_incremental_s"].to_numpy()
    ax_a.barh(ya, shared_t, height=0.62, color="#B8C4D0", edgecolor="#FFFFFF", lw=0.6, label="Shared teachers")
    ax_a.barh(ya, inc_t, left=shared_t, height=0.62,
              color=[COLOR_EAKD if m == "EAKD-RCF" else COLOR_STACK for m in sub_a["canon"]],
              edgecolor="#FFFFFF", lw=0.6, label="Incremental train/cal.")
    for yi, row in zip(ya, sub_a.itertuples()):
        tot = row.standalone_full_train_s
        ax_a.text(tot + 2.2, yi, f"{tot:.1f} s", ha="left", va="center", fontsize=7.2,
                  fontweight="bold" if row.canon == "EAKD-RCF" else "normal",
                  color=COLOR_EAKD if row.canon == "EAKD-RCF" else "#222222")

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(sub_a["canon"].tolist(), fontsize=7.6)
    for t in ax_a.get_yticklabels():
        if t.get_text() == "EAKD-RCF":
            t.set_fontweight("bold"); t.set_color(COLOR_EAKD)
    ax_a.set_xlim(0, 168)
    ax_a.set_xlabel("Training time per fold (s; matched CPU)", fontsize=8.2)
    ax_a.grid(axis="y", visible=False)
    ax_a.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#D5D9E0", fontsize=7.1)
    add_bottom_panel_title(ax_a, "(a) Matched CPU training time breakdown", y_offset=-0.27, fontsize=8.8)

    # --- Panel (b): Matched CPU inference latency vs. serialized model size (log-log) ---
    df_cpu["kb"] = df_cpu["deployed_pickle_bytes"] / 1024.0
    for row in df_cpu.itertuples():
        col = get_color(row.canon)
        mk = "*" if row.canon == "EAKD-RCF" else get_marker(row.canon)
        ms = 110 if row.canon == "EAKD-RCF" else 48
        ax_b.scatter(row.single_infer_ms, row.kb, s=ms, marker=mk, color=col,
                     edgecolor="#FFFFFF", lw=0.6, zorder=6 if row.canon == "EAKD-RCF" else 4)

    # Zero-overlap label placements in log-log space
    lbl_pos_b = {
        "LR": (6.2, 6.8, "left", "bottom"),
        "CBD": (7.2, 16.0, "left", "top"),
        "KD": (10.5, 52.0, "left", "bottom"),
        "XGBoost": (6.8, 360.0, "left", "bottom"),
        "Soft Voting": (16.5, 2500.0, "right", "bottom"),
        "Stacking": (22.0, 290.0, "center", "top"),
        "Conventional KD+RCF": (52.0, 5800.0, "right", "bottom"),
        "EAKD-RCF": (105.0, 7400.0, "center", "bottom"),
        "Teacher-only selection": (44.0, 560.0, "center", "top"),
        "Teacher Ensemble": (132.0, 380.0, "center", "top"),
    }
    for row in df_cpu.itertuples():
        if row.canon in lbl_pos_b:
            tx, ty, ha, va = lbl_pos_b[row.canon]
            ax_b.annotate(
                row.canon, xy=(row.single_infer_ms, row.kb), xytext=(tx, ty),
                fontsize=6.8, fontweight="bold" if row.canon == "EAKD-RCF" else "normal",
                color=COLOR_EAKD if row.canon == "EAKD-RCF" else "#222222",
                ha=ha, va=va,
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5, shrinkA=0, shrinkB=2.5),
                zorder=7,
            )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(3.5, 220)
    ax_b.set_ylim(2.5, 14000)
    ax_b.set_xlabel("Single-sample inference latency (ms, log scale)", fontsize=8.2)
    ax_b.set_ylabel("Deployed model size (KB, log scale)", fontsize=8.2)
    add_bottom_panel_title(ax_b, "(b) Matched CPU latency vs. deployed model size", y_offset=-0.27, fontsize=8.8)

    # --- Panel (c): Historical 225-fold recovered training time (s, log scale; separate cohort!) ---
    sub_c = df_hist.sort_values("core_mean_full_train_s_recovered", ascending=True).reset_index(drop=True)
    yc = np.arange(len(sub_c))
    cols_c = [get_color(m) for m in sub_c["canon"]]
    ax_c.barh(yc, sub_c["core_mean_full_train_s_recovered"], height=0.62, color=cols_c, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for yi, row in zip(yc, sub_c.itertuples()):
        v = row.core_mean_full_train_s_recovered
        ax_c.text(v * 1.15, yi, f"{v:.1f} s", ha="left", va="center", fontsize=7.2,
                  fontweight="bold" if row.canon == "EAKD-RCF" else "normal",
                  color=COLOR_EAKD if row.canon == "EAKD-RCF" else "#222222")

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.6, 560)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(sub_c["canon"].tolist(), fontsize=7.6)
    for t in ax_c.get_yticklabels():
        if t.get_text() == "EAKD-RCF":
            t.set_fontweight("bold"); t.set_color(COLOR_EAKD)
    ax_c.set_xlabel("Recovered full training time (s, log; 225 folds)", fontsize=8.2)
    ax_c.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_c, "(c) Historical 225-fold training cost (separate cohort)", y_offset=-0.27, fontsize=8.8)

    # --- Panel (d): Actual deployed branch latency (ms ± SD) with serialized size annotation ---
    w_map = {
        "fixed": "Fixed fusion (74)",
        "rcf": "Adaptive fusion (35)",
        "teacher": "Teacher Ensemble (27)",
        "teacher_pool:LR": "LR teacher (39)",
        "teacher_pool:RF": "RF teacher (28)",
        "teacher_pool:XGB": "XGBoost teacher (22)",
    }
    c_key = {
        "fixed": "Fixed fusion", "rcf": "Adaptive fusion", "teacher": "Teacher Ensemble",
        "teacher_pool:LR": "LR teacher", "teacher_pool:RF": "RF teacher", "teacher_pool:XGB": "XGBoost teacher",
    }
    sub_d = df_br.sort_values("mean_single_infer_ms", ascending=True).reset_index(drop=True)
    yd = np.arange(len(sub_d))
    cols_d = [CAND6_COLORS[c_key[w]] for w in sub_d["winner"]]
    ax_d.barh(yd, sub_d["mean_single_infer_ms"], xerr=sub_d["sd_single_infer_ms"],
              height=0.58, color=cols_d, edgecolor="#FFFFFF", lw=0.6,
              error_kw=dict(ecolor="#444444", elinewidth=1.0, capsize=2.2), zorder=3)
    for yi, row in zip(yd, sub_d.itertuples()):
        end_x = row.mean_single_infer_ms + row.sd_single_infer_ms + 4.0
        kb_s = f"{row.mean_pickle_kb:.0f} KB" if row.mean_pickle_kb < 1000 else f"{row.mean_pickle_kb/1024:.2f} MB"
        ax_d.text(end_x, yi, f"{row.mean_single_infer_ms:.1f} ms\n({kb_s})", ha="left", va="center",
                  fontsize=6.8, color="#222222", linespacing=1.05)

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([w_map[w] for w in sub_d["winner"]], fontsize=7.5)
    ax_d.set_xlim(0, 265)
    ax_d.set_xlabel("Single-sample latency (ms; mean ± SD, 225 folds)", fontsize=8.2)
    ax_d.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_d, "(d) Deployment-branch latency and serialized size", y_offset=-0.27, fontsize=8.8)

    return save_supp_figure(fig, "FigS06_Computational_Cost_Deployment")


# =============================================================================
# Fig. S7: Class-wise and entropy-stratified training gradient contributions
# =============================================================================
def build_s07():
    df_a = pd.read_csv(SD_DIR / "FigS07a_gradients_by_dataset_class.csv")
    df_b = pd.read_csv(SD_DIR / "FigS07b_gradients_by_entropy_interval.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 102.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.05], wspace=0.30,
                  left=0.14, right=0.985, top=0.94, bottom=0.33)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Class-wise relative gradient shares across 4 datasets
    df_a["lbl"] = df_a.apply(lambda r: f"{r['dataset']} ({'y=1' if r['cls']==1 else 'y=0'})", axis=1)
    df_a = df_a.iloc[::-1].reset_index(drop=True)
    ya = np.arange(len(df_a))
    bce = df_a["bce_grad_share_pct"].to_numpy()
    kd = df_a["kd_grad_share_pct"].to_numpy()
    br = df_a["brier_grad_share_pct"].to_numpy()

    ax_a.barh(ya, bce, height=0.65, color=COLOR_STACK, edgecolor="#FFFFFF", lw=0.6, label="Class-balanced BCE")
    ax_a.barh(ya, kd, left=bce, height=0.65, color=COLOR_TEACH, edgecolor="#FFFFFF", lw=0.6, label="Temp.-scaled KL")
    ax_a.barh(ya, br, left=bce + kd, height=0.65, color=COLOR_EAKD, edgecolor="#FFFFFF", lw=0.6, label="Brier regularizer")

    for i in range(len(df_a)):
        ax_a.text(bce[i] / 2, i, f"{bce[i]:.1f}%", ha="center", va="center", fontsize=7.2, color="#FFFFFF", fontweight="bold")
        ax_a.text(bce[i] + kd[i] / 2, i, f"{kd[i]:.1f}%", ha="center", va="center", fontsize=7.2, color="#FFFFFF", fontweight="bold")
        ax_a.text(101.2, i, f"{br[i]:.1f}%", ha="left", va="center", fontsize=6.9, color=COLOR_EAKD, fontweight="bold")

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(df_a["lbl"].tolist(), fontsize=7.8)
    ax_a.set_xlim(0, 113)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Relative gradient share (%)", fontsize=8.4)
    ax_a.text(101.2, len(df_a) - 0.35, "Brier", ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=COLOR_EAKD)
    ax_a.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_a, "(a) Class-wise gradient shares (4 datasets)", y_offset=-0.27, fontsize=8.9)

    # Panel (b): Real entropy-stratified gradient magnitudes (log scale, ZERO blank!)
    h_order = ["Low_H (<0.4)", "Mid_H [0.4,0.7)", "High_H (>=0.7)"]
    h_clean = {"Low_H (<0.4)": "Low H\n(<0.4)", "Mid_H [0.4,0.7)": "Mid H\n[0.4,0.7)", "High_H (>=0.7)": "High H\n(≥0.7)"}
    rows_b = []
    for h_raw in h_order:
        for cls in (0, 1):
            r = df_b[(df_b["H_interval"] == h_raw) & (df_b["cls"] == cls)].iloc[0]
            rows_b.append(r)
    sub_b = pd.DataFrame(rows_b).reset_index(drop=True)
    xb = np.arange(len(sub_b))
    w = 0.25
    ax_b.bar(xb - w, sub_b["bce_abs_grad_mean"], width=w * 0.92, color=COLOR_STACK, edgecolor="#FFFFFF", lw=0.5, zorder=3)
    ax_b.bar(xb, sub_b["kd_abs_grad_mean"], width=w * 0.92, color=COLOR_TEACH, edgecolor="#FFFFFF", lw=0.5, zorder=3)
    ax_b.bar(xb + w, sub_b["brier_abs_grad_mean"], width=w * 0.92, color=COLOR_EAKD, edgecolor="#FFFFFF", lw=0.5, zorder=3)

    ax_b.set_yscale("log")
    ax_b.set_ylim(1.5e-6, 1.4e-2)
    ax_b.set_xticks(xb)
    xt_b = [f"{'y=0' if r.cls==0 else 'y=1'}\n{h_clean[r.H_interval]}\n(n={int(r.n_batch_records):,})"
            for r in sub_b.itertuples()]
    ax_b.set_xticklabels(xt_b, fontsize=6.6, linespacing=1.08)
    ax_b.set_ylabel(r"Mean $|\partial L / \partial z|$ (log scale)", fontsize=8.4)
    ax_b.grid(axis="x", visible=False)
    ax_b.axvline(1.5, color="#CCCCCC", lw=0.8, ls=":")
    ax_b.axvline(3.5, color="#CCCCCC", lw=0.8, ls=":")
    ax_b.text(0.03, 0.96, "Descriptive autograd telemetry\n(n = 134,369 batch-class records)",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=6.9, style="italic", color="#333333",
              bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#D5D9E0", lw=0.55))
    add_bottom_panel_title(ax_b, "(b) Entropy-stratified gradient magnitudes", y_offset=-0.27, fontsize=8.9)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.55, 0.008),
               ncol=3, frameon=False, fontsize=8.0, columnspacing=1.4)

    return save_supp_figure(fig, "FigS07_Training_Gradient_Contributions")


# =============================================================================
# Fig. S8: Multi-metric Friedman average ranks (a) & paired MCC 95% CIs (b)
# =============================================================================
def build_s08():
    df_a = pd.read_csv(SD_DIR / "FigS08a_mean_ranks_all9_metrics.csv")
    df_b = pd.read_csv(SD_DIR / "FigS08b_mcc_paired_ci_A_vs_19.csv")

    df_a["canon"] = df_a["method"].map(canon_method)
    df_a = df_a.sort_values("MCC", ascending=True).reset_index(drop=True)
    met_cols = ["MCC", "F1", "GMean", "AP", "AUC", "ECE", "Brier", "NLL", "BSS"]
    met_lbls = ["MCC", "F1", "G-Mean", "AP", "AUC", "ECE", "Brier", "NLL", "BSS"]
    mat = df_a[met_cols].to_numpy(dtype=float)

    df_b["canon"] = df_b["right"].map(canon_method)
    df_b = df_b.sort_values("oriented_advantage_left", ascending=False).reset_index(drop=True)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 136.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.58,
                  left=0.135, right=0.985, top=0.96, bottom=0.20)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): 20x9 Friedman average rank heatmap (1 = best, 20 = worst)
    im = ax_a.imshow(mat, aspect="auto", cmap="YlGnBu_r", vmin=2.0, vmax=19.5)
    ax_a.grid(False)
    for sp in ax_a.spines.values():
        sp.set_visible(True); sp.set_color("#333333"); sp.set_linewidth(0.75)

    ax_a.set_xticks(np.arange(len(met_cols) + 1) - 0.5, minor=True)
    ax_a.set_yticks(np.arange(len(df_a) + 1) - 0.5, minor=True)
    ax_a.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.6)
    ax_a.tick_params(which="minor", bottom=False, left=False)

    for i in range(mat.shape[0]):
        is_eakd = df_a.loc[i, "canon"] == "EAKD-RCF"
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_c = "#FFFFFF" if v <= 9.2 else "#111111"
            ax_a.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.9,
                      fontweight="bold" if is_eakd else "normal", color=txt_c)

    ax_a.set_xticks(range(len(met_cols)))
    ax_a.set_xticklabels(met_lbls, rotation=32, ha="right", fontsize=7.8)
    ax_a.set_yticks(range(len(df_a)))
    ax_a.set_yticklabels(df_a["canon"].tolist(), fontsize=7.6)
    for t in ax_a.get_yticklabels():
        if t.get_text() == "EAKD-RCF":
            t.set_fontweight("bold"); t.set_color(COLOR_EAKD)

    cbar = fig.colorbar(im, ax=ax_a, fraction=0.045, pad=0.025)
    cbar.set_label("Average rank (lower = better)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)
    add_bottom_panel_title(ax_a, "(a) Multi-metric Friedman average ranks (N = 9)", y_offset=-0.20, fontsize=8.8)

    # Panel (b): Paired MCC differences & nominal 95% CIs (zero line retained!)
    yb = np.arange(len(df_b))[::-1]
    ax_b.axvline(0.0, color="#333333", lw=0.95, ls="--", zorder=1)
    for yp, row in zip(yb, df_b.itertuples()):
        d, l, h = row.oriented_advantage_left, row.ci95_lo, row.ci95_hi
        raw_sig = row.wilcoxon_p_raw < 0.05
        col = EFF_POS if raw_sig else "#5D6D7E"
        ax_b.plot([l, h], [yp, yp], color=col, lw=1.4, solid_capstyle="round", zorder=2)
        ax_b.scatter(d, yp, s=30, marker="o",
                     facecolor=col if raw_sig else "#FFFFFF", edgecolor=col, lw=1.1, zorder=4)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(df_b["canon"].tolist(), fontsize=7.6)
    ax_b.set_xlim(-0.045, 0.175)
    ax_b.set_xticks([-0.04, 0.00, 0.04, 0.08, 0.12, 0.16])
    ax_b.set_ylim(-0.65, len(df_b) - 0.35)
    ax_b.set_xlabel("Paired ΔMCC (EAKD-RCF − baseline; N = 9)", fontsize=8.2)
    ax_b.grid(axis="y", visible=False)
    ax_b.text(0.97, 0.03, "Holm-190 adjusted:\nmin p = 0.7422 (all n.s.)",
              transform=ax_b.transAxes, ha="right", va="bottom", fontsize=7.1, color="#333333",
              bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#D5D9E0", lw=0.6))

    b_leg = [
        Line2D([0], [0], marker="o", color=EFF_POS, markerfacecolor=EFF_POS, markersize=5.0, lw=1.3, label="Raw Wilcoxon p < 0.05 (Holm n.s.)"),
        Line2D([0], [0], marker="o", color="#5D6D7E", markerfacecolor="#FFFFFF", markersize=5.0, lw=1.3, label="Raw Wilcoxon p ≥ 0.05"),
    ]
    ax_b.legend(handles=b_leg, loc="upper center", bbox_to_anchor=(0.45, -0.095), ncol=1,
                frameon=False, fontsize=7.3, handletextpad=0.35)
    add_bottom_panel_title(ax_b, "(b) Paired MCC differences & 95% CIs", y_offset=-0.22, fontsize=8.8)

    return save_supp_figure(fig, "FigS08_Multi_Metric_Friedman_Paired_CI")


# =============================================================================
# Fig. S9: Reliability diagrams and predicted probability histograms (4 datasets)
# =============================================================================
def build_s09():
    df_cal = pd.read_csv(SD_DIR / "FigS09_calibration_bins_4datasets.csv")
    df_his = pd.read_csv(SD_DIR / "FigS09_probability_histograms_4datasets.csv")

    ds_specs = [
        ("Mammographic", "(a) Mammographic (Core, IR = 1.16)", None),
        ("Sick", "(b) Sick (Core, IR = 15.37)", (0.0, 0.25, 0.0, 0.28, [0.11, 0.51, 0.43, 0.42])),
        ("Mammography_OpenML", "(c) Mammography (External, IR = 42.01)", (0.0, 0.25, 0.0, 0.25, [0.11, 0.49, 0.44, 0.44])),
        ("Abalone19_KEEL", "(d) Abalone19 (External, IR = 129.44)", (0.0, 0.14, 0.0, 0.06, [0.11, 0.43, 0.52, 0.49])),
    ]
    methods_8 = ["A", "KD_RCF", "KD", "CBD", "Stacking", "Soft Voting", "ensemble", "XGBoost"]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 168.0 * MM_TO_IN))
    gs_outer = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.22,
                        left=0.08, right=0.985, top=0.97, bottom=0.19)

    for idx, (ds_raw, panel_title, zoom_spec) in enumerate(ds_specs):
        r_i, c_i = divmod(idx, 2)
        gs_cell = gs_outer[r_i, c_i].subgridspec(2, 1, height_ratios=[2.8, 1.0], hspace=0.08)
        ax_top = fig.add_subplot(gs_cell[0, 0])
        ax_bot = fig.add_subplot(gs_cell[1, 0], sharex=ax_top)

        # Ideal calibration line
        ax_top.plot([0, 1], [0, 1], color="#111111", lw=1.0, ls="--", zorder=2,
                    label="Perfect calibration" if idx == 0 else None)

        sub_c = df_cal[(df_cal["dataset"] == ds_raw) & (~df_cal["is_empty"])]
        for m in methods_8:
            sm = sub_c[sub_c["method"] == m].sort_values("mean_pred_prob")
            if len(sm) == 0:
                continue
            cm = canon_method(m)
            is_a = (m == "A")
            ax_top.plot(
                sm["mean_pred_prob"], sm["obs_pos_freq"],
                color=get_color(cm), ls=get_linestyle(cm), marker=get_marker(cm),
                lw=1.9 if is_a else 1.15, markersize=4.6 if is_a else 3.4,
                markeredgecolor="#FFFFFF", markeredgewidth=0.35, alpha=0.95 if is_a else 0.85,
                label=cm if idx == 0 else None, zorder=6 if is_a else 4,
            )

        ax_top.set_xlim(-0.02, 1.02)
        ax_top.set_ylim(-0.03, 1.04)
        ax_top.set_ylabel("Observed positive freq.", fontsize=8.2)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        # Non-occluding magnified inset on overlapped low-probability region
        if zoom_spec is not None:
            zx0, zx1, zy0, zy1, box_rect = zoom_spec
            ax_top.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                                       fc="none", ec="#555555", lw=0.7, ls=":", zorder=3))
            ax_in = ax_top.inset_axes(box_rect)
            ax_in.set_facecolor("#FAFBFD")
            for sp in ax_in.spines.values():
                sp.set_visible(True); sp.set_edgecolor("#555555"); sp.set_linewidth(0.65)
            ax_in.grid(True, color="#E5E9F0", lw=0.4, ls="--")
            ax_in.plot([zx0, zx1], [zx0, zx1], color="#111111", lw=0.8, ls="--", zorder=2)
            for m in methods_8:
                sm = sub_c[sub_c["method"] == m].sort_values("mean_pred_prob")
                if len(sm) == 0:
                    continue
                cm = canon_method(m)
                is_a = (m == "A")
                ax_in.plot(
                    sm["mean_pred_prob"], sm["obs_pos_freq"],
                    color=get_color(cm), ls=get_linestyle(cm), marker=get_marker(cm),
                    lw=1.5 if is_a else 0.95, markersize=3.8 if is_a else 2.8,
                    alpha=0.95 if is_a else 0.82, zorder=5 if is_a else 3,
                )
            ax_in.set_xlim(zx0, zx1)
            ax_in.set_ylim(zy0, zy1)
            ax_in.tick_params(labelsize=6.5, length=1.8, pad=1.2)
            ax_in.set_title(f"Zoom: $p \\in [{zx0:.2f}, {zx1:.2f}]$", fontsize=6.8, pad=1.5, color="#333333")

        # Bottom probability histogram (EAKD-RCF filled coral + Conventional KD+RCF outline)
        ha = df_his[(df_his["dataset"] == ds_raw) & (df_his["method"] == "A")].sort_values("bin_low")
        hk = df_his[(df_his["dataset"] == ds_raw) & (df_his["method"] == "KD_RCF")].sort_values("bin_low")
        widths = ha["bin_high"].to_numpy() - ha["bin_low"].to_numpy()
        ax_bot.bar(ha["bin_low"], ha["density_prop"] * 100.0, width=widths, align="edge",
                   facecolor=COLOR_EAKD, alpha=0.42, edgecolor="#FFFFFF", lw=0.4, zorder=2)
        if len(hk):
            xs_step = np.append(hk["bin_low"].to_numpy(), hk["bin_high"].to_numpy()[-1])
            ys_step = np.append(hk["density_prop"].to_numpy() * 100.0, hk["density_prop"].to_numpy()[-1] * 100.0)
            ax_bot.step(xs_step, ys_step, where="post", color=COLOR_KDRCF, lw=1.0, zorder=3)

        ax_bot.set_xlim(-0.02, 1.02)
        ax_bot.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_bot.set_ylabel("Density (%)", fontsize=7.6)
        ax_bot.set_xlabel("Predicted probability p", fontsize=8.2)
        ax_bot.tick_params(labelsize=7.5)
        add_bottom_panel_title(ax_bot, panel_title, y_offset=-0.70, fontsize=8.8)

    # Collect unified legend cleanly outside below all 4 panels
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.008),
               ncol=5, frameon=False, fontsize=7.6, handlelength=2.0, columnspacing=1.0)

    return save_supp_figure(fig, "FigS09_Reliability_Diagrams_Histograms")


def main():
    apply_supp_style()
    builders = [
        build_s01, build_s02a, build_s02b, build_s03, build_s04,
        build_s05, build_s06, build_s07, build_s08, build_s09,
    ]
    for fn in builders:
        paths = fn()
        print("Generated:", paths[0].name)


if __name__ == "__main__":
    main()
