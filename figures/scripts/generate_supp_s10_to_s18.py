# -*- coding: utf-8 -*-
"""
R156.2 Supplementary Figure Refinement — Batch 2: Supplementary Figs. S10–S18 (9 figures).
Author-aligned Times New Roman publication style, exact R156.1 verified data, zero internal codes.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from supp_style import (
    CAND6_COLORS, CAND_ADAPT, CAND_FIXED, CAND_TEACH,
    COLOR_CBD, COLOR_EAKD, COLOR_KD, COLOR_KDRCF, COLOR_STACK,
    COLOR_TEACH, COLOR_VOTE, DOUBLE_COL_IN, EFF_NEG, EFF_POS,
    FACTORIAL_CELL_MAP, MM_TO_IN, PROTOCOL_MAP, SD_DIR, VIOLIN_21_ORDER_RAW,
    add_bottom_panel_title, apply_supp_style, canon_dataset, canon_method,
    get_color, get_linestyle, get_marker, save_supp_figure,
)


# =============================================================================
# Fig. S10: Single-factor ablation (a), 8 factorial cells (b), main/interaction effects (c)
# =============================================================================
def build_s10():
    df_a = pd.read_csv(SD_DIR / "FigS10a_single_factor_removal.csv")
    df_b = pd.read_csv(SD_DIR / "FigS10b_factorial_8cells.csv")
    df_c = pd.read_csv(SD_DIR / "FigS10c_factorial_effects_95ci.csv")
    df_c = df_c[df_c["metric"] == "MCC"].reset_index(drop=True)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 160.0 * MM_TO_IN))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.12, 1.0], width_ratios=[1.0, 1.08],
                  hspace=0.48, wspace=0.78, left=0.215, right=0.98, top=0.96, bottom=0.14)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # --- Panel (a): Single-factor ablation ---
    df_a["canon"] = df_a["method"].map(canon_method)
    df_a = df_a.sort_values("MCC_mean", ascending=True).reset_index(drop=True)
    ya = np.arange(len(df_a))
    cols_a = [COLOR_EAKD if m == "A" else (COLOR_KDRCF if m == "noBrier" else COLOR_STACK) for m in df_a["method"]]
    ax_a.barh(ya, df_a["MCC_mean"], height=0.58, color=cols_a, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    base_mcc = float(df_a.loc[df_a["method"] == "A", "MCC_mean"].iloc[0])
    for yi, row in zip(ya, df_a.itertuples()):
        delta = row.MCC_mean - base_mcc
        tag = f"{row.MCC_mean:.4f}" if row.method == "A" else f"{row.MCC_mean:.4f} ({delta:+.4f})"
        ax_a.text(row.MCC_mean + 0.0004, yi, tag, ha="left", va="center", fontsize=7.0,
                  fontweight="bold" if row.method == "A" else "normal",
                  color=COLOR_EAKD if row.method == "A" else "#222222")

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(df_a["canon"].tolist(), fontsize=7.6)
    for t in ax_a.get_yticklabels():
        if t.get_text() == "EAKD-RCF":
            t.set_fontweight("bold"); t.set_color(COLOR_EAKD)
    ax_a.set_xlim(0.592, 0.629)
    ax_a.set_xticks([0.595, 0.605, 0.615])
    ax_a.set_xlabel("Macro-averaged MCC", fontsize=8.3)
    ax_a.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_a, "(a) Single-factor ablation", y_offset=-0.27, fontsize=8.9)

    # --- Panel (b): Eight 2^3 factorial cells (T / R / C On/Off, ZERO binary codes!) ---
    def norm_cell(m):
        s = str(m).strip()
        if s == "0.0" or s == "0":
            return "000"
        if s == "1.0" or s == "1":
            return "001"
        if s == "10.0" or s == "10":
            return "010"
        if s == "11.0" or s == "11":
            return "011"
        if s.endswith(".0"):
            s = s[:-2]
        return s.zfill(3) if s.isdigit() else s

    df_b["cell_key"] = df_b["method"].map(norm_cell)
    df_b["cell_lbl"] = df_b["cell_key"].map(FACTORIAL_CELL_MAP)
    df_b = df_b.sort_values("MCC", ascending=True).reset_index(drop=True)
    yb = np.arange(len(df_b))
    cols_b = [COLOR_EAKD if k in ("A", "111") else "#4E79A7" for k in df_b["cell_key"]]
    ax_b.barh(yb, df_b["MCC"], height=0.62, color=cols_b, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for yi, row in zip(yb, df_b.itertuples()):
        is_full = row.cell_key in ("A", "111")
        ax_b.text(row.MCC + 0.0005, yi, f"{row.MCC:.4f}", ha="left", va="center", fontsize=7.2,
                  fontweight="bold" if is_full else "normal",
                  color=COLOR_EAKD if is_full else "#222222")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(df_b["cell_lbl"].tolist(), fontsize=7.1)
    for t in ax_b.get_yticklabels():
        if "EAKD-RCF" in t.get_text():
            t.set_fontweight("bold"); t.set_color(COLOR_EAKD)
    ax_b.set_xlim(0.588, 0.620)
    ax_b.set_xticks([0.590, 0.600, 0.610, 0.620])
    ax_b.set_xlabel("Macro-averaged MCC", fontsize=8.3)
    ax_b.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_b, "(b) Factorial ablation results (T, R, C)", y_offset=-0.27, fontsize=8.9)

    # --- Panel (c): Factorial main and interaction effects forest plot (zero line retained!) ---
    eff_names = {
        "T": "Dynamic temperature (T)",
        "R": "Global reliability (R)",
        "C": "Candidate-pool selection (C)",
        "TR": "T × R interaction",
        "TC": "T × C interaction",
        "RC": "R × C interaction",
        "TRC": "T × R × C interaction",
    }
    yc = np.arange(len(df_c))[::-1]
    ax_c.axvline(0.0, color="#333333", lw=0.95, ls="--", zorder=1)
    for yp, row in zip(yc, df_c.itertuples()):
        d, l, h = row.contrast, row.low, row.high
        col = EFF_POS if row.effect in ("T", "R", "C") else COLOR_STACK
        if row.effect in ("T", "R", "C"):
            ax_c.axhspan(yp - 0.42, yp + 0.42, color="#F7F9FB", zorder=0)
        ax_c.plot([l, h], [yp, yp], color=col, lw=1.65, solid_capstyle="round", zorder=3)
        ax_c.scatter(d, yp, s=38, color=col, edgecolor="#FFFFFF", lw=0.6,
                     marker="o" if row.effect in ("T", "R", "C") else "D", zorder=4)
        ax_c.text(0.0285, yp, f"{d:+.4f} [{l:+.4f}, {h:+.4f}]", ha="left", va="center",
                  fontsize=7.5, fontweight="bold" if row.effect in ("T", "R", "C") else "normal",
                  color="#222222")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([eff_names[e] for e in df_c["effect"]], fontsize=7.9)
    ax_c.set_xlim(-0.013, 0.049)
    ax_c.set_xticks([-0.01, 0.00, 0.01, 0.02])
    ax_c.set_ylim(-0.65, len(df_c) - 0.35)
    ax_c.set_xlabel("Standard factorial contrast (= 2 × coded slope) on MCC (nominal 95% CI, N = 9 datasets; all CIs span zero)", fontsize=8.0)
    ax_c.text(0.0285, len(df_c) - 0.28, "Contrast [95% CI]", ha="left", va="bottom",
              fontsize=7.6, fontweight="bold", color="#333333")
    ax_c.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_c, "(c) Main and interaction effects", y_offset=-0.27, fontsize=8.9)

    fig.text(0.56, 0.006,
             r"Factor definitions: T = Dynamic Temperature (On: $1 + H^2$, Off: fixed $T = 2.0$); R = Global Reliability (On: adaptive $\bar{\lambda}$, Off: fixed $\lambda = 0.275$); C = Candidate-pool Selection (Off: adaptive head if eligible, else fixed).",
             ha="center", va="bottom", fontsize=6.9, style="italic", color="#444444")

    return save_supp_figure(fig, "FigS10_Ablation_and_Factorial_Analysis")


# =============================================================================
# Fig. S11: Natural IR stratification (a), Controlled IR on WDBC (b) & Sick (c)
# =============================================================================
def build_s11():
    df_nat = pd.read_csv(SD_DIR / "FigS11a_natural_ir_strata.csv")
    df_cir = pd.read_csv(SD_DIR / "FigS11b_controlled_ir_authoritative_10fold.csv")

    # Verify Sick 100:1 critical authoritative numbers
    s100_a = float(df_cir[(df_cir["dataset"] == "Sick") & (df_cir["target_IR"] == 100) & (df_cir["branch"] == "A")]["MCC_10fold_AUTHORITATIVE"].iloc[0])
    s100_e = float(df_cir[(df_cir["dataset"] == "Sick") & (df_cir["target_IR"] == 100) & (df_cir["branch"] == "ensemble")]["MCC_10fold_AUTHORITATIVE"].iloc[0])
    assert abs(s100_a - 0.717287) < 1e-5
    assert abs(s100_e - 0.791605) < 1e-5

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 108.0 * MM_TO_IN))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.22, 1.04, 1.0], wspace=0.27,
                  left=0.075, right=0.985, top=0.94, bottom=0.33)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # --- Panel (a): Natural IR stratification ---
    strata = [
        ("IR<3", "IR < 3\n(n=6)"),
        ("3<=IR<10", "3≤IR<10\n(n=2)"),
        ("IR>=10", "IR ≥ 10\n(Sick)"),
        ("All_9", "All 9\ndatasets"),
        ("Leave_Sick_Out_8", "No Sick\n(n=8)"),
    ]
    meth_nat = ["A", "KD_RCF", "Stacking", "ensemble", "CBD", "KD"]
    x_a = np.arange(len(strata))
    w = 0.13
    for idx, m in enumerate(meth_nat):
        sub = df_nat[df_nat["method"] == m].set_index("stratum")
        vals = [float(sub.loc[s[0], "MCC_mean"]) for s in strata]
        cm = canon_method(m)
        ax_a.bar(x_a + (idx - 2.5) * w, vals, width=w * 0.90, color=get_color(cm),
                 edgecolor="#FFFFFF", lw=0.4, label=cm, zorder=3)

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([s[1] for s in strata], fontsize=7.0)
    ax_a.set_ylim(0.32, 0.90)
    ax_a.set_ylabel("Mean MCC", fontsize=8.4)
    ax_a.grid(axis="x", visible=False)
    add_bottom_panel_title(ax_a, "(a) Natural IR stratification", y_offset=-0.26, fontsize=8.8)

    # --- Panel (b): Controlled IR on WDBC (5:1, 10:1, 20:1; 50:1 & 100:1 NA) ---
    cir_methods = ["A", "ensemble", "CBD", "KD", "SRW-KD"]
    all_irs = [5, 10, 20, 50, 100]
    x_pos = np.arange(len(all_irs))
    sub_w = df_cir[df_cir["dataset"] == "WDBC"]

    # Shade infeasible NA slots (50:1, 100:1)
    ax_b.axvspan(2.5, 4.5, facecolor="#ECEFF3", alpha=0.85, hatch="///", edgecolor="#B8C2CE", lw=0.5, zorder=0)
    ax_b.text(3.5, 0.785, "NA\n(infeasible\nminority\nsupport)", ha="center", va="center",
              fontsize=7.2, style="italic", color="#555555",
              bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#CCCCCC", lw=0.5))

    for m in cir_methods:
        sm = sub_w[sub_w["branch"] == m].set_index("target_IR")
        xs = [0, 1, 2]
        ys = [float(sm.loc[ir, "MCC_10fold_AUTHORITATIVE"]) for ir in [5, 10, 20]]
        cm = canon_method(m)
        ax_b.plot(xs, ys, color=get_color(cm), ls=get_linestyle(cm), marker=get_marker(cm),
                  lw=1.9 if m == "A" else 1.4, markersize=5.2 if m == "A" else 4.2,
                  markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=5 if m == "A" else 4)

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(["5:1", "10:1", "20:1", "50:1", "100:1"], fontsize=7.4)
    ax_b.set_xlim(-0.4, 4.5)
    ax_b.set_ylim(0.65, 0.96)
    ax_b.set_xlabel("Target IR (WDBC)", fontsize=8.3)
    ax_b.set_ylabel("10-fold mean MCC", fontsize=8.3)

    # Zoomed inset for closely clustered 5:1-20:1 region (shifted right so y-ticks never overlap main spine!)
    ax_bin = ax_b.inset_axes([0.19, 0.08, 0.43, 0.41])
    ax_bin.set_facecolor("#FAFBFD")
    for sp in ax_bin.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#555555"); sp.set_linewidth(0.65)
    ax_bin.grid(True, color="#E5E9F0", lw=0.4, ls="--")
    for m in cir_methods:
        sm = sub_w[sub_w["branch"] == m].set_index("target_IR")
        ys = [float(sm.loc[ir, "MCC_10fold_AUTHORITATIVE"]) for ir in [5, 10, 20]]
        cm = canon_method(m)
        ax_bin.plot([0, 1, 2], ys, color=get_color(cm), ls=get_linestyle(cm), marker=get_marker(cm),
                    lw=1.4, markersize=3.8)
    ax_bin.set_xlim(-0.2, 2.2)
    ax_bin.set_xticks([0, 1, 2])
    ax_bin.set_xticklabels(["5:1", "10:1", "20:1"], fontsize=6.6)
    ax_bin.set_ylim(0.86, 0.945)
    ax_bin.tick_params(labelsize=6.5, length=1.8, pad=1.0)
    ax_bin.set_title("Zoom: 5:1–20:1", fontsize=6.8, pad=1.5, color="#333333")
    add_bottom_panel_title(ax_b, "(b) Controlled imbalance on WDBC", y_offset=-0.26, fontsize=8.8)

    # --- Panel (c): Controlled IR on Sick (20:1, 50:1, 100:1; 5:1 & 10:1 NA) ---
    sub_s = df_cir[df_cir["dataset"] == "Sick"]
    ax_c.axvspan(-0.5, 1.5, facecolor="#ECEFF3", alpha=0.85, hatch="///", edgecolor="#B8C2CE", lw=0.5, zorder=0)
    ax_c.text(0.5, 0.785, "NA\n(below\nnatural\nIR 15.37)", ha="center", va="center",
              fontsize=7.0, style="italic", color="#555555",
              bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#CCCCCC", lw=0.5))

    for m in cir_methods:
        sm = sub_s[sub_s["branch"] == m].set_index("target_IR")
        xs = [2, 3, 4]
        ys = [float(sm.loc[ir, "MCC_10fold_AUTHORITATIVE"]) for ir in [20, 50, 100]]
        cm = canon_method(m)
        ax_c.plot(xs, ys, color=get_color(cm), ls=get_linestyle(cm), marker=get_marker(cm),
                  lw=1.9 if m == "A" else 1.4, markersize=5.2 if m == "A" else 4.2,
                  markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=5 if m == "A" else 4)

    # Annotate Sick 100:1 gap honestly (Teacher Ensemble 0.792 vs EAKD-RCF 0.717)
    ax_c.annotate("0.792", xy=(4, s100_e), xytext=(3.68, 0.822), fontsize=7.0, fontweight="bold",
                  color=COLOR_TEACH, arrowprops=dict(arrowstyle="-", color=COLOR_TEACH, lw=0.6))
    ax_c.annotate("0.717", xy=(4, s100_a), xytext=(3.55, 0.678), fontsize=7.0, fontweight="bold",
                  color=COLOR_EAKD, arrowprops=dict(arrowstyle="-", color=COLOR_EAKD, lw=0.6))

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(["5:1", "10:1", "20:1", "50:1", "100:1"], fontsize=7.4)
    ax_c.set_xlim(-0.5, 4.45)
    ax_c.set_ylim(0.64, 0.87)
    ax_c.set_xlabel("Target IR (Sick)", fontsize=8.3)
    ax_c.set_ylabel("10-fold mean MCC", fontsize=8.3)
    add_bottom_panel_title(ax_c, "(c) Controlled imbalance on Sick", y_offset=-0.26, fontsize=8.8)

    # Unified shared bottom legend covering all methods plotted across (a)-(c)
    leg_methods = ["EAKD-RCF", "Conventional KD+RCF", "Teacher Ensemble", "Stacking", "CBD", "KD", "SRW-KD"]
    leg_h = [Line2D([0], [0], color=get_color(m), marker=get_marker(m), ls=get_linestyle(m),
                    lw=1.6, markersize=5.0, label=m) for m in leg_methods]
    fig.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.53, 0.008),
               ncol=4, frameon=False, fontsize=7.6, handlelength=2.0, columnspacing=1.1)

    return save_supp_figure(fig, "FigS11_Natural_and_Controlled_Imbalance")


# =============================================================================
# Fig. S12: External evaluation across all 27 configurations (Mammography & Abalone19)
# =============================================================================
def build_s12():
    df = pd.read_csv(SD_DIR / "FigS12_external_all27_configs.csv")
    df["ds"] = df["dataset"].map(canon_dataset)
    df["canon"] = df["method"].map(canon_method)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 168.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, wspace=0.52, left=0.175, right=0.985, top=0.965, bottom=0.09)

    specs = [
        ("Mammography", "(a) Mammography (IR = 42.01; 27 configurations)", (0.0, 1.24), [0.0, 0.2, 0.4, 0.6, 0.8], 0.87),
        ("Abalone19",   "(b) Abalone19 (IR = 129.44; 27 configurations)", (-0.06, 0.285), [-0.05, 0.00, 0.05, 0.10, 0.15], 0.175),
    ]

    for c_i, (ds, subtitle, xlim, xticks, txt_x) in enumerate(specs):
        ax = fig.add_subplot(gs[0, c_i])
        sub = df[df["ds"] == ds].sort_values("MCC_mean", ascending=True).reset_index(drop=True)
        y = np.arange(len(sub))

        for yi, row in zip(y, sub.itertuples()):
            is_eakd = row.canon == "EAKD-RCF"
            col = get_color(row.canon)
            if is_eakd:
                ax.axhspan(yi - 0.44, yi + 0.44, color="#FDF0EE", zorder=0)
            ax.errorbar(row.MCC_mean, yi, xerr=row.MCC_sd, fmt="none", ecolor=col,
                        elinewidth=1.0, capsize=1.8, alpha=0.82, zorder=2)
            ax.scatter(row.MCC_mean, yi, s=54 if is_eakd else 24,
                       marker="*" if is_eakd else get_marker(row.canon),
                       color=col, edgecolor="#FFFFFF", lw=0.4, zorder=4 if is_eakd else 3)
            ax.text(txt_x, yi, f"{row.MCC_mean:.3f} | {row.AUC_mean:.3f}",
                    ha="left", va="center", fontsize=6.6,
                    fontweight="bold" if is_eakd else "normal",
                    color=COLOR_EAKD if is_eakd else "#333333")

        ax.set_yticks(y)
        ax.set_yticklabels(sub["canon"].tolist(), fontsize=7.0)
        for t in ax.get_yticklabels():
            if t.get_text() == "EAKD-RCF":
                t.set_fontweight("bold"); t.set_color(COLOR_EAKD)
            elif t.get_text() == "Conventional KD+RCF":
                t.set_fontweight("bold"); t.set_color(COLOR_KDRCF)

        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(-0.65, len(sub) - 0.35)
        ax.set_xlabel("MCC (25-fold mean ± SD)", fontsize=8.3)
        ax.text(txt_x, len(sub) - 0.3, "MCC | AUC", ha="left", va="bottom",
                fontsize=6.8, fontweight="bold", color="#333333")
        ax.grid(axis="y", visible=False)
        add_bottom_panel_title(ax, subtitle, y_offset=-0.085, fontsize=8.8)

    return save_supp_figure(fig, "FigS12_External_All27_Configurations")


# =============================================================================
# Fig. S13: Matched teacher-student attribution analysis
# =============================================================================
def build_s13():
    df_9 = pd.read_csv(SD_DIR / "FigS13_9_attribution_controls.csv")
    df_p = pd.read_csv(SD_DIR / "Fig05a_matched_attribution_mcc_forest.csv")

    df_9["canon"] = df_9["method"].map(canon_method)
    df_9 = df_9.sort_values("MCC_mean", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 108.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.90, 1.25], wspace=0.78,
                  left=0.190, right=0.985, top=0.94, bottom=0.18)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Nine matched attribution controls
    ya = np.arange(len(df_9))
    cols_a = [get_color(m) for m in df_9["canon"]]
    ax_a.barh(ya, df_9["MCC_mean"], height=0.62, color=cols_a, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for yi, row in zip(ya, df_9.itertuples()):
        is_a = row.canon == "EAKD-RCF"
        ax_a.text(row.MCC_mean + 0.0012, yi, f"{row.MCC_mean:.4f}", ha="left", va="center",
                  fontsize=7.2, fontweight="bold" if is_a else "normal",
                  color=COLOR_EAKD if is_a else "#222222")

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(df_9["canon"].tolist(), fontsize=7.6)
    for t in ax_a.get_yticklabels():
        if t.get_text() == "EAKD-RCF":
            t.set_fontweight("bold"); t.set_color(COLOR_EAKD)
        elif t.get_text() == "Conventional KD+RCF":
            t.set_fontweight("bold"); t.set_color(COLOR_KDRCF)
    ax_a.set_xlim(0.54, 0.650)
    ax_a.set_xticks([0.55, 0.58, 0.61, 0.64])
    ax_a.set_xlabel("Macro-averaged MCC (9 datasets)", fontsize=8.3)
    ax_a.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_a, "(a) Nine matched attribution controls", y_offset=-0.20, fontsize=8.9)

    # Panel (b): Paired contrasts with 95% CIs (decimal, matching SI Table S13)
    lbls_b = [f"{canon_method(r['left'])} − {canon_method(r['right'])}" for _, r in df_p.iterrows()]
    yb = np.arange(len(df_p))[::-1]
    ax_b.axvline(0.0, color="#333333", lw=0.95, ls="--", zorder=1)
    for idx, (yp, row) in enumerate(zip(yb, df_p.itertuples())):
        d, l, h = row.mean_diff, row.ci95_lo, row.ci95_hi
        col = EFF_POS if d >= 0 else EFF_NEG
        if idx in (2, 7):
            ax_b.axhspan(yp - 0.42, yp + 0.42, color="#FDF0EE" if idx == 2 else "#F5F0FA", zorder=0)
        ax_b.plot([l, h], [yp, yp], color=col, lw=1.6, solid_capstyle="round", zorder=3)
        ax_b.scatter(d, yp, s=34, color=col, edgecolor="#FFFFFF", lw=0.55,
                     marker="D" if d < 0 else "o", zorder=4)
        ax_b.text(0.084, yp, f"{d:+.4f} [{l:+.4f}, {h:+.4f}]", ha="left", va="center",
                  fontsize=6.9, color=col if d < 0 else "#222222")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(lbls_b, fontsize=7.0)
    ax_b.set_xlim(-0.036, 0.165)
    ax_b.set_xticks([-0.02, 0.00, 0.02, 0.04, 0.06, 0.08])
    ax_b.set_ylim(-0.65, len(df_p) - 0.35)
    ax_b.set_xlabel("Paired dataset-mean ΔMCC (95% CI, N = 9)", fontsize=8.3)
    ax_b.text(0.084, len(df_p) - 0.30, "Mean [95% CI]", ha="left", va="bottom",
              fontsize=7.1, fontweight="bold", color="#333333")
    ax_b.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_b, "(b) Paired attribution contrasts (95% CI)", y_offset=-0.20, fontsize=8.9)

    return save_supp_figure(fig, "FigS13_Matched_Attribution_Analysis")


# =============================================================================
# Fig. S14: Detailed candidate-selection frequencies and minority-class support
# =============================================================================
def build_s14():
    df_a = pd.read_csv(SD_DIR / "FigS14a_6candidate_selection_by_dataset.csv")
    df_b = pd.read_csv(SD_DIR / "FigS14b_selection_by_minority_support.csv")

    df_a["ds"] = df_a["dataset"].map(canon_dataset)
    df_a = df_a.sort_values("teacher_total_pct", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 114.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.66,
                  left=0.125, right=0.985, top=0.94, bottom=0.31)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Six-candidate frequencies by dataset
    ya = np.arange(len(df_a))
    seg_cols = [
        ("fixed_pct", "Fixed fusion", CAND6_COLORS["Fixed fusion"], "#1A1A1A"),
        ("rcf_pct", "Adaptive fusion", CAND6_COLORS["Adaptive fusion"], "#FFFFFF"),
        ("teacher_ens_pct", "Teacher Ensemble", CAND6_COLORS["Teacher Ensemble"], "#FFFFFF"),
        ("LR_pct", "LR teacher", CAND6_COLORS["LR teacher"], "#FFFFFF"),
        ("RF_pct", "RF teacher", CAND6_COLORS["RF teacher"], "#FFFFFF"),
        ("XGB_pct", "XGBoost teacher", CAND6_COLORS["XGBoost teacher"], "#1A1A1A"),
    ]
    lefts = np.zeros(len(df_a))
    for col_k, lbl, color, txt_c in seg_cols:
        vals = df_a[col_k].to_numpy()
        ax_a.barh(ya, vals, left=lefts, height=0.66, color=color, edgecolor="#FFFFFF", lw=0.6, label=lbl, zorder=3)
        for i, v in enumerate(vals):
            if v >= 12.0:
                ax_a.text(lefts[i] + v / 2.0, i, f"{v:.0f}%", ha="center", va="center",
                          fontsize=7.0, fontweight="bold", color=txt_c)
        lefts += vals

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(df_a["ds"].tolist(), fontsize=7.9)
    ax_a.set_xlim(0, 100)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Candidate selection share (%)", fontsize=8.4)
    ax_a.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_a, "(a) Candidate-selection frequencies by dataset", y_offset=-0.24, fontsize=8.9)

    # Panel (b): Candidate selection by minority-class support regime (Core vs External separated!)
    reg_lbls = [
        r"Core: Sub $n_1 \leq 40$" + "\n(Hepatitis, WPBC; 50 folds)",
        r"Core: $40 <$ Sub $n_1 \leq 100$" + "\n(Haberman, Heart; 50 folds)",
        r"Core: Sub $n_1 > 100$" + "\n(5 datasets; 125 folds)",
        r"External: Sub $n_1 \leq 40$" + "\n(Abalone19; 25 folds)",
        r"External: Sub $n_1 > 100$" + "\n(Mammography; 25 folds)",
    ]
    yb = np.arange(len(df_b))[::-1]
    fp = df_b["fixed_pct"].to_numpy()
    rp = df_b["rcf_pct"].to_numpy()
    tp = df_b["teacher_branch_pct"].to_numpy()

    ax_b.barh(yb, fp, height=0.60, color=CAND_FIXED, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax_b.barh(yb, rp, left=fp, height=0.60, color=CAND_ADAPT, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax_b.barh(yb, tp, left=fp + rp, height=0.60, color=CAND_TEACH, edgecolor="#FFFFFF", lw=0.6, zorder=3)

    for idx, yp in enumerate(yb):
        if fp[idx] >= 12:
            ax_b.text(fp[idx] / 2, yp, f"{fp[idx]:.0f}%", ha="center", va="center", fontsize=7.3, color="#1A1A1A", fontweight="bold")
        if rp[idx] >= 12:
            ax_b.text(fp[idx] + rp[idx] / 2, yp, f"{rp[idx]:.0f}%", ha="center", va="center", fontsize=7.3, color="#FFFFFF", fontweight="bold")
        if tp[idx] >= 12:
            ax_b.text(fp[idx] + rp[idx] + tp[idx] / 2, yp, f"{tp[idx]:.0f}%", ha="center", va="center", fontsize=7.3, color="#FFFFFF", fontweight="bold")

    ax_b.axhline(1.5, color="#444444", lw=0.9, ls="--", zorder=4)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(reg_lbls, fontsize=7.2)
    ax_b.set_xlim(0, 100)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Candidate selection share (%)", fontsize=8.4)
    ax_b.grid(axis="y", visible=False)
    add_bottom_panel_title(ax_b, "(b) Candidate selection by minority-class support", y_offset=-0.24, fontsize=8.9)

    # Shared external bottom legend (all 6 candidates + Teacher-related summary note)
    handles, labels = ax_a.get_legend_handles_labels()
    handles.append(Patch(facecolor=CAND_TEACH, edgecolor="#FFFFFF", label="Teacher-related (panel b)"))
    labels.append("Teacher-related (panel b)")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.008),
               ncol=4, frameon=False, fontsize=7.6, handlelength=1.2, columnspacing=1.0)

    return save_supp_figure(fig, "FigS14_Candidate_Selection_and_Support")


# =============================================================================
# Figs. S15, S16, S17: 21-method Probability Error Violin Plots (author Fig. 4b style!)
# =============================================================================
def _build_violin_21(df_full_all: pd.DataFrame, summary_csv: str, y_filter, ylabel: str,
                     expected_n: int, stem: str):
    df_sum = pd.read_csv(SD_DIR / summary_csv).set_index("method")
    if y_filter is None:
        df_sub_cls = df_full_all
    else:
        df_sub_cls = df_full_all[df_full_all["y_true"] == y_filter]

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 110.0 * MM_TO_IN))
    fig.subplots_adjust(left=0.075, right=0.988, top=0.915, bottom=0.28)

    n_grid = 250
    y_grid = np.linspace(0.0, 1.0, n_grid)
    rng = np.random.default_rng(2026)
    sub_n_pts = 200

    canon_labels = []
    for idx, m_raw in enumerate(VIOLIN_21_ORDER_RAW):
        row_s = df_sum.loc[m_raw]
        n_rec = int(row_s["n_records_pooled_5x5"])
        assert n_rec == expected_n, f"{stem} {m_raw}: expected {expected_n}, got {n_rec}"

        vals = df_sub_cls.loc[df_sub_cls["method"] == m_raw, "abs_err"].to_numpy(dtype=float)
        assert len(vals) == expected_n, f"{stem} {m_raw}: array len {len(vals)} != {expected_n}"

        cm = canon_method(m_raw)
        canon_labels.append(cm)
        col = get_color(cm)

        # Exact full-data KDE via fine 250-bin empirical density + Silverman Gaussian smoothing
        # (uses 100% of all real records; smooth and strictly bounded on [0, 1])
        counts, _ = np.histogram(vals, bins=n_grid, range=(0.0, 1.0), density=True)
        sd_v = max(float(np.std(vals)), 0.04)
        bw_data = 1.06 * sd_v * (len(vals) ** (-0.2))
        sigma_bins = max(bw_data * n_grid, 4.5)
        dens = gaussian_filter1d(counts, sigma=sigma_bins, mode="reflect")
        dens = dens / max(dens.max(), 1e-12) * 0.36

        ax.fill_betweenx(y_grid, idx - dens, idx + dens, facecolor=col, alpha=0.26,
                         edgecolor=col, linewidth=0.75, zorder=2)

        # Deterministic real subsample scatter (seed = 2026, n = 200 per method)
        sample_idx = rng.choice(len(vals), size=sub_n_pts, replace=False)
        pts = vals[sample_idx]
        jitter = rng.uniform(-0.18, 0.18, size=sub_n_pts)
        ax.scatter(idx + jitter, pts, s=2.6, color=col, alpha=0.24, edgecolors="none",
                   rasterized=True, zorder=3)

        # Exact full-data IQR bar, white median tick, white-bordered diamond mean
        q25 = float(row_s["pooled_abs_err_q25"])
        q75 = float(row_s["pooled_abs_err_q75"])
        med = float(row_s["pooled_abs_err_median"])
        mean_v = float(row_s["pooled_abs_err_mean"])

        ax.plot([idx, idx], [q25, q75], color="#222222", lw=2.1, solid_capstyle="round", zorder=5)
        ax.plot([idx - 0.14, idx + 0.14], [med, med], color="#FFFFFF", lw=1.4, zorder=6)
        ax.scatter(idx, mean_v, s=28, marker="D",
                   facecolor=COLOR_EAKD if cm == "EAKD-RCF" else "#222222",
                   edgecolor="#FFFFFF", linewidth=0.6, zorder=7)

        ax.text(idx, 1.028, f"{mean_v:.3f}", ha="center", va="bottom", rotation=55,
                fontsize=6.9, fontweight="bold" if cm in ("EAKD-RCF", "Conventional KD+RCF") else "normal",
                color=COLOR_EAKD if cm == "EAKD-RCF" else (COLOR_KDRCF if cm == "Conventional KD+RCF" else "#222222"))

    ax.set_xlim(-0.65, len(VIOLIN_21_ORDER_RAW) - 0.35)
    ax.set_ylim(-0.025, 1.16)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(range(len(canon_labels)))
    ax.set_xticklabels(canon_labels, rotation=40, ha="right", fontsize=7.6)
    for t in ax.get_xticklabels():
        if t.get_text() == "EAKD-RCF":
            t.set_fontweight("bold"); t.set_color(COLOR_EAKD)
        elif t.get_text() == "Conventional KD+RCF":
            t.set_fontweight("bold"); t.set_color(COLOR_KDRCF)

    ax.set_ylabel(ylabel, fontsize=8.6)
    ax.grid(axis="x", visible=False)

    fig.text(0.53, 0.975,
             f"21 plotted methods (of 27 in Table S9b)  |  Full-data KDE: n = {expected_n:,}/method  |  Display scatter: n = {sub_n_pts}/method (seed 2026)",
             ha="center", va="top", fontsize=7.5, style="italic", color="#333333")

    leg_h = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#222222", markeredgecolor="#FFFFFF", markersize=5.5, label="Exact pooled mean"),
        Line2D([0], [0], color="#222222", lw=2.2, label="Interquartile range (Q25–Q75)"),
        Line2D([0], [0], color="#888888", lw=1.5, label="White tick: exact median"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#7E8C9A", alpha=0.55, markersize=4.5, label="Real subsample scatter (n = 200)"),
    ]
    ax.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.50, -0.27),
              ncol=4, frameon=False, fontsize=7.3, handletextpad=0.35, columnspacing=0.9)

    return save_supp_figure(fig, stem)


def build_s15_to_s17():
    df_all = pd.read_csv(SD_DIR / "FigS15_S17_abs_err_21methods_complete.csv.gz")
    p15 = _build_violin_21(
        df_all, "FigS15_all_sample_abs_prob_error_violin_21methods_summary_stats.csv",
        y_filter=None, ylabel="All-sample absolute error |p − y| (lower = better)",
        expected_n=33795, stem="FigS15_All_Sample_Probability_Error",
    )
    print("Generated:", p15[0].name)
    p16 = _build_violin_21(
        df_all, "FigS16_positive_class_abs_prob_error_violin_21methods_summary_stats.csv",
        y_filter=1, ylabel="Positive-class absolute error |p − y| (lower = better)",
        expected_n=8180, stem="FigS16_Positive_Class_Probability_Error",
    )
    print("Generated:", p16[0].name)
    p17 = _build_violin_21(
        df_all, "FigS17_negative_class_abs_prob_error_violin_21methods_summary_stats.csv",
        y_filter=0, ylabel="Negative-class absolute error |p − y| (lower = better)",
        expected_n=25615, stem="FigS17_Negative_Class_Probability_Error",
    )
    print("Generated:", p17[0].name)


# =============================================================================
# Fig. S18: Sensitivity to validation and base-model refitting protocols
# =============================================================================
def build_s18():
    df = pd.read_csv(SD_DIR / "FigS18_validation_protocol_sensitivity_40tasks.csv")
    order = ["M11-CF", "M12-S", "M12-O", "M12-F"]
    df = df.set_index("protocol").loc[order].reset_index()
    p_lbls = {
        "M11-CF": "Cross-fitted validation\n(sensitivity)",
        "M12-S":  "Same-model validation\n(Primary)",
        "M12-O":  "Full refit with OOF calibration\n(sensitivity)",
        "M12-F":  "Full refit with retained calibration\n(sensitivity)",
    }
    p_cols = {
        "M11-CF": COLOR_KDRCF,
        "M12-S":  COLOR_EAKD,
        "M12-O":  COLOR_TEACH,
        "M12-F":  COLOR_STACK,
    }
    df["lbl"] = df["protocol"].map(p_lbls)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 94.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, wspace=0.26, left=0.085, right=0.985, top=0.94, bottom=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Classification & discrimination metrics
    mets_a = [("MCC_mean", "MCC"), ("F1_mean", "F1-score"), ("GMean_mean", "G-Mean"), ("AP_mean", "AP")]
    x_a = np.arange(len(mets_a))
    w = 0.18
    for idx, row in enumerate(df.itertuples()):
        offs = (idx - 1.5) * w
        vals = [getattr(row, m[0]) for m in mets_a]
        is_p = row.protocol == "M12-S"
        ax_a.bar(x_a + offs, vals, width=w * 0.90, color=p_cols[row.protocol],
                 edgecolor="#FFFFFF", lw=0.6, label=row.lbl.replace("\n", " "), zorder=3)
        for xi, v in zip(x_a + offs, vals):
            ax_a.text(xi, v + 0.005, f"{v:.3f}", ha="center", va="bottom", rotation=90,
                      fontsize=6.6, fontweight="bold" if is_p else "normal",
                      color=COLOR_EAKD if is_p else "#222222")

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([m[1] for m in mets_a], fontsize=8.3)
    ax_a.set_ylim(0.55, 0.885)
    ax_a.set_ylabel("Mean score (40 matched folds)", fontsize=8.3)
    ax_a.grid(axis="x", visible=False)
    add_bottom_panel_title(ax_a, "(a) Classification & discrimination metrics", y_offset=-0.22, fontsize=8.8)

    # Panel (b): Probability quality metrics (ECE, Brier, BS1)
    mets_b = [("ECE_mean", "ECE"), ("Brier_mean", "Brier"), ("Brier1_mean", "BS1")]
    x_b = np.arange(len(mets_b))
    for idx, row in enumerate(df.itertuples()):
        offs = (idx - 1.5) * w
        vals = [getattr(row, m[0]) for m in mets_b]
        is_p = row.protocol == "M12-S"
        ax_b.bar(x_b + offs, vals, width=w * 0.90, color=p_cols[row.protocol],
                 edgecolor="#FFFFFF", lw=0.6, zorder=3)
        for xi, v in zip(x_b + offs, vals):
            ax_b.text(xi, v + 0.004, f"{v:.4f}", ha="center", va="bottom", rotation=90,
                      fontsize=6.6, fontweight="bold" if is_p else "normal",
                      color=COLOR_EAKD if is_p else "#222222")

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([m[1] for m in mets_b], fontsize=8.3)
    ax_b.set_ylim(0.0, 0.315)
    ax_b.set_ylabel("Probability error (lower = better)", fontsize=8.3)
    ax_b.grid(axis="x", visible=False)
    add_bottom_panel_title(ax_b, "(b) Probability quality metrics", y_offset=-0.22, fontsize=8.8)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.012),
               ncol=2, frameon=False, fontsize=7.6, columnspacing=1.2)

    return save_supp_figure(fig, "FigS18_Validation_Protocol_Sensitivity")


def main():
    apply_supp_style()
    for fn in (build_s10, build_s11, build_s12, build_s13, build_s14):
        paths = fn()
        print("Generated:", paths[0].name)
    build_s15_to_s17()
    p18 = build_s18()
    print("Generated:", p18[0].name)


if __name__ == "__main__":
    main()
