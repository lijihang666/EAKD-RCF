# -*- coding: utf-8 -*-
"""
Self-Contained Nature / Scientific Reports Main Figures Generator (Fig. 4 - Fig. 8, R1.5.6.2).
- Uses 100% relative repo-local paths (`figures/source_data/` and `results/r156_verified/`).
- ZERO external or hardcoded author drive paths.
- Incorporates R1.5.6.2 Fig. 6b exact 4,000-record subsample fix (3,637 correct + 363 incorrect)
  with non-overlapping legend ("Correct prediction", "Incorrect prediction", "Theoretical entropy curve").
- Exports editable vector PDF (fonttype 42), SVG (fonttype none), and 600 DPI PNG at 180 mm width.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DATA_DIR = REPO_ROOT / "figures" / "source_data"
RES_DIR = REPO_ROOT / "results" / "r156_verified"
DEFAULT_OUT = REPO_ROOT / "figures" / "main"
sys.path.insert(0, str(HERE))

from nature_style import (
    DISPLAY_NAME, SHORT_NAME, NPG_METHOD_COLOR, NPG_CAND_COLORS, NPG_WTL_COLORS,
    HERO_HIGHLIGHT_BG, DOUBLE_COL_MM, USE_SERIF,
    mm_figsize, apply_nature_style, style_nature_ax, add_panel_label, save_nature_figure
)


def make_fig4(out_dir: Path):
    apply_nature_style()
    df_a = pd.read_csv(DATA_DIR / "Fig04a_mcc_brier_20main_plus_kdrcf.csv")
    pos_df = pd.read_csv(DATA_DIR / "Fig04b_positive_abs_error_8methods_complete.csv.gz")
    sub_scatter = pd.read_csv(DATA_DIR / "Fig04b_positive_abs_error_scatter_subsample_seed2026.csv")
    sum8 = pd.read_csv(DATA_DIR / "Fig04b_positive_abs_error_summary_8methods.csv")

    n_pos_a = int((pos_df["method"] == "A").sum())
    assert n_pos_a == 8180, f"Fig. 4b positive count mismatch: {n_pos_a} != 8180"
    assert (sum8["n_records_pooled_5x5"] == 8180).all()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=mm_figsize(DOUBLE_COL_MM, 84.0),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.27},
    )

    # --- Panel a: MCC vs. Brier scatter + non-occluding bottom-left zoom ---
    style_nature_ax(ax1, grid_axis="both")
    zoom_x = (0.1009, 0.1063)
    zoom_y = (0.5950, 0.6225)

    for _, row in df_a.iterrows():
        m = row["method"]
        bx, my = float(row["Brier"]), float(row["MCC"])
        col = NPG_METHOD_COLOR.get(m, "#7E8C9A")
        if m == "A":
            ax1.scatter(bx, my, s=120, color=col, marker="*", edgecolor="#FFFFFF", linewidth=0.8, zorder=8)
            ax1.scatter(bx, my, s=125, facecolors="none", edgecolor="#222222", marker="*", linewidth=0.35, zorder=9)
        elif m == "KD_RCF":
            ax1.scatter(bx, my, s=75, color=col, marker="D", edgecolor="#FFFFFF", linewidth=0.75, zorder=7)
        elif m in ("Stacking", "Soft Voting"):
            ax1.scatter(bx, my, s=46, color=col, marker="s", edgecolor="#FFFFFF", linewidth=0.6, zorder=6)
        else:
            ax1.scatter(bx, my, s=36, color=col, marker="o", alpha=0.90, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)

    outer_lbl = {
        "AdaBoost": (0.1494, 0.5408, -2, 8, "center"),
        "CB-DistillGrad": (0.1259, 0.5355, 5, 5, "left"),
        "RUSBoost": (0.1460, 0.5041, -3, -11, "center"),
        "EasyEnsemble": (0.1161, 0.5838, 6, 3, "left"),
        "XGBoost": (0.1121, 0.5779, 7, -7, "left"),
    }
    for m, (bx, my, dx, dy, ha) in outer_lbl.items():
        ax1.annotate(SHORT_NAME[m], (bx, my), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.8, color="#4A5568", ha=ha, va="center")

    ax1.set_xlim(0.088, 0.158)
    ax1.set_ylim(0.440, 0.630)
    ax1.set_xticks([0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15])
    ax1.set_xlabel("Brier score (← better probability quality)")
    ax1.set_ylabel("Macro-averaged MCC")
    add_panel_label(ax1, "a", x=-0.16, y=1.04)

    rect = Rectangle((zoom_x[0], zoom_y[0]), zoom_x[1] - zoom_x[0], zoom_y[1] - zoom_y[0],
                     facecolor="#F8FAFC", edgecolor="#4A5568", lw=0.75, ls="--", zorder=2)
    ax1.add_patch(rect)

    axins = ax1.inset_axes([0.115, 0.085, 0.390, 0.470])
    style_nature_ax(axins, grid_axis="both")
    for sp in ("top", "right", "left", "bottom"):
        axins.spines[sp].set_visible(True)
        axins.spines[sp].set_color("#8A96A3")
        axins.spines[sp].set_linewidth(0.65)
    axins.set_facecolor("#FCFDFE")

    for _, row in df_a.iterrows():
        m = row["method"]
        bx, my = float(row["Brier"]), float(row["MCC"])
        if zoom_x[0] <= bx <= zoom_x[1] and zoom_y[0] <= my <= zoom_y[1]:
            col = NPG_METHOD_COLOR.get(m, "#7E8C9A")
            if m == "A":
                axins.scatter(bx, my, s=110, color=col, marker="*", edgecolor="#FFFFFF", lw=0.7, zorder=8)
                axins.scatter(bx, my, s=115, facecolors="none", edgecolor="#222222", marker="*", lw=0.35, zorder=9)
            elif m == "KD_RCF":
                axins.scatter(bx, my, s=64, color=col, marker="D", edgecolor="#FFFFFF", lw=0.65, zorder=7)
            elif m in ("Stacking", "Soft Voting"):
                axins.scatter(bx, my, s=40, color=col, marker="s", edgecolor="#FFFFFF", lw=0.55, zorder=6)
            else:
                axins.scatter(bx, my, s=30, color=col, marker="o", edgecolor="#FFFFFF", lw=0.45, zorder=5)

    frontier_xy = {
        "KD_RCF":      (0.10612, 0.6195, "right"),
        "A":           (0.10612, 0.6138, "right"),
        "BKD":         (0.10612, 0.6022, "right"),
        "Stacking":    (0.10105, 0.6186, "left"),
        "Soft Voting": (0.10105, 0.6122, "left"),
        "SRW-KD":      (0.10105, 0.6068, "left"),
        "CBD":         (0.10105, 0.6012, "left"),
        "KD":          (0.10105, 0.5966, "left"),
    }
    for m, (tx, ty, ha) in frontier_xy.items():
        r = df_a[df_a["method"] == m].iloc[0]
        bx, my = float(r["Brier"]), float(r["MCC"])
        fw = "bold" if m in ("A", "KD_RCF") else "normal"
        col_t = NPG_METHOD_COLOR[m] if m in ("A", "KD_RCF", "Stacking") else "#222222"
        lbl = "KD + RCF" if m == "KD_RCF" else ("KD" if m == "KD" else SHORT_NAME[m])
        axins.annotate(
            lbl, xy=(bx, my), xytext=(tx, ty), textcoords="data",
            fontsize=6.1, fontweight=fw, color=col_t, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1.0, shrinkB=2.8),
            zorder=10,
        )

    axins.set_xlim(zoom_x)
    axins.set_ylim(zoom_y)
    axins.set_xticks([0.101, 0.1035, 0.106])
    axins.set_xticklabels(["0.101", "0.1035", "0.106"])
    axins.set_yticks([0.60, 0.61, 0.62])
    axins.tick_params(labelsize=6.1, length=2.0, pad=1.5)
    axins.set_title("Frontier cluster zoom", fontsize=6.9, fontweight="bold", color="#222222", pad=2.5)

    ax1.plot([zoom_x[0], 0.09605], [zoom_y[0], 0.5455], color="#8A96A3", lw=0.6, ls=":", zorder=3)
    ax1.plot([zoom_x[1], 0.12335], [zoom_y[0], 0.5455], color="#8A96A3", lw=0.6, ls=":", zorder=3)

    leg_a = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=NPG_METHOD_COLOR["A"], markeredgecolor="#222", markersize=8.5, label="EAKD-RCF"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=NPG_METHOD_COLOR["KD_RCF"], markeredgecolor="#FFF", markersize=5.5, label="KD + RCF (ctrl)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=NPG_METHOD_COLOR["Stacking"], markeredgecolor="#FFF", markersize=5.0, label="Stacking / Voting"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#8491B4", markeredgecolor="#FFF", markersize=5.0, label="Other comparators"),
    ]
    ax1.legend(handles=leg_a, loc="upper right", fontsize=6.9, handletextpad=0.35, borderpad=0.35, labelspacing=0.28)

    # --- Panel b: Vertical Violin + Real Jittered Scatter (n=350) + IQR + Mean Diamond ---
    style_nature_ax(ax2, grid_axis="y")
    sum8_ord = sum8.sort_values("pooled_abs_err_mean", ascending=True).reset_index(drop=True)
    m_order = sum8_ord["method"].tolist()
    assert m_order[0] == "A"

    xs_pos = np.arange(len(m_order))
    y_grid = np.linspace(0.0, 1.0, 220)
    rng = np.random.default_rng(2026)

    for i, m in enumerate(m_order):
        vals = pos_df.loc[pos_df["method"] == m, "abs_err"].to_numpy(dtype=float)
        assert len(vals) == 8180
        col = NPG_METHOD_COLOR.get(m, "#7E8C9A")

        kde = gaussian_kde(vals, bw_method=0.22)
        dens = kde(y_grid)
        dens = dens / dens.max() * 0.36
        ax2.fill_betweenx(y_grid, i - dens, i + dens, color=col, alpha=0.35, linewidth=0, zorder=2)
        ax2.plot(i - dens, y_grid, color=col, lw=0.75, alpha=0.85, zorder=3)
        ax2.plot(i + dens, y_grid, color=col, lw=0.75, alpha=0.85, zorder=3)

        sv = sub_scatter.loc[sub_scatter["method"] == m, "abs_err"].to_numpy(dtype=float)
        jit = rng.uniform(-0.17, 0.17, size=len(sv))
        ax2.scatter(i + jit, sv, s=5.5, color=col, alpha=0.32, edgecolors="none", rasterized=True, zorder=4)

        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax2.plot([i, i], [q25, q75], color="#222222", lw=2.1, solid_capstyle="butt", zorder=5)
        ax2.plot([i - 0.10, i + 0.10], [med, med], color="#FFFFFF", lw=1.4, zorder=6)

        mu = float(vals.mean())
        d_col = "#B91C1C" if m == "A" else "#1A1A1A"
        ax2.scatter([i], [mu], s=28, color=d_col, marker="D", edgecolor="#FFFFFF", lw=0.75, zorder=7)
        ax2.text(i, 1.025, f"{mu:.4f}", ha="center", va="bottom", fontsize=5.8,
                 fontweight="bold" if m == "A" else "normal",
                 color=NPG_METHOD_COLOR["A"] if m == "A" else "#222222")

    short_rot_lbl = {
        "A": "EAKD-RCF", "KD_RCF": "KD + RCF", "Stacking": "Stacking",
        "Soft Voting": "Soft Voting", "CBD": "CBD", "XGBoost": "XGBoost",
        "KD": "Conv. KD", "LR": "LR",
    }
    ax2.set_xticks(xs_pos)
    ax2.set_xticklabels([short_rot_lbl[m] for m in m_order], fontsize=7.3,
                        rotation=30, ha="right", rotation_mode="anchor")
    for lbl, m in zip(ax2.get_xticklabels(), m_order):
        if m == "A":
            lbl.set_fontweight("bold"); lbl.set_color(NPG_METHOD_COLOR["A"])
        elif m == "KD_RCF":
            lbl.set_fontweight("bold"); lbl.set_color(NPG_METHOD_COLOR["KD_RCF"])

    ax2.set_xlim(-0.62, len(m_order) - 0.38)
    ax2.set_ylim(-0.02, 1.12)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel(r"Positive-class absolute error $|p - y|$")
    ax2.set_title(f"n = {n_pos_a:,} positive predictions / method", fontsize=7.8, color="#4A5568", loc="right", pad=4)
    add_panel_label(ax2, "b", x=-0.16, y=1.04)

    save_nature_figure(fig, out_dir / "Fig04_performance_and_error_distributions")


def make_fig5(out_dir: Path):
    apply_nature_style()
    eff = pd.read_csv(DATA_DIR / "Fig05a_matched_attribution_mcc_forest.csv")
    sel_ds = pd.read_csv(DATA_DIR / "Fig05b_candidate_selection_by_dataset.csv")
    tot = pd.read_csv(DATA_DIR / "Fig05c_overall_225fold_selection.csv")

    n_fix = int(tot.loc[tot["category"] == "Fixed fusion", "count"].iloc[0])
    n_rcf = int(tot.loc[tot["category"] == "Adaptive fusion", "count"].iloc[0])
    n_tea = int(tot.loc[~tot["category"].isin(["Fixed fusion", "Adaptive fusion"]), "count"].sum())
    assert (n_fix, n_rcf, n_tea) == (74, 35, 116) and (n_fix + n_rcf + n_tea == 225)

    fig = plt.figure(figsize=mm_figsize(DOUBLE_COL_MM, 135.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.62, 1.0], hspace=0.34, wspace=0.14)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    style_nature_ax(ax_a, grid_axis="x")
    y_pos = np.arange(len(eff))[::-1]
    ax_a.axvline(0.0, color="#4A5568", ls="--", lw=0.95, zorder=2)

    for i, (_, r) in enumerate(eff.iterrows()):
        yp = y_pos[i]
        d, lo, hi = float(r["mean_diff"]), float(r["ci95_lo"]), float(r["ci95_hi"])
        col = "#00A087" if d >= 0 else "#6A4C93"
        if r["contrast_id"] == "A_minus_KD_RCF":
            ax_a.axhspan(yp - 0.42, yp + 0.42, color="#F6F2FA", zorder=0)
        elif r["contrast_id"] == "A_minus_student":
            ax_a.axhspan(yp - 0.42, yp + 0.42, color=HERO_HIGHLIGHT_BG, zorder=0)
        ax_a.plot([lo, hi], [yp, yp], color=col, lw=1.6, zorder=4)
        ax_a.plot([lo, lo], [yp - 0.16, yp + 0.16], color=col, lw=1.0, zorder=4)
        ax_a.plot([hi, hi], [yp - 0.16, yp + 0.16], color=col, lw=1.0, zorder=4)
        ax_a.scatter([d], [yp], s=36, color=col, edgecolor="#FFFFFF", lw=0.65, zorder=5)
        ax_a.text(0.084, yp, f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]", va="center", ha="left", fontsize=7.3, color="#222222")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(eff["expression"].tolist(), fontsize=7.9)
    ax_a.set_xlim(-0.038, 0.140)
    ax_a.set_xticks([-0.02, 0.00, 0.02, 0.04, 0.06, 0.08])
    ax_a.set_xlabel("Paired dataset-mean ΔMCC (95% CI, N = 9 datasets)")
    ax_a.text(0.084, len(eff) - 0.15, "ΔMCC [95% CI]", ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="#333333")
    add_panel_label(ax_a, "a", x=-0.22, y=1.05)

    style_nature_ax(ax_b, grid_axis="x")
    ds_ord = sel_ds.sort_values(["teacher_total_pct", "rcf_pct"], ascending=[True, True]).reset_index(drop=True)
    y_b = np.arange(len(ds_ord))
    pf = ds_ord["fixed_pct"].to_numpy()
    pr = ds_ord["rcf_pct"].to_numpy()
    pt = ds_ord["teacher_total_pct"].to_numpy()

    ax_b.barh(y_b, pf, height=0.68, color=NPG_CAND_COLORS["Fixed fusion"], edgecolor="#FFFFFF", lw=0.75, label="Fixed fusion")
    ax_b.barh(y_b, pr, left=pf, height=0.68, color=NPG_CAND_COLORS["Adaptive fusion"], edgecolor="#FFFFFF", lw=0.75, label="Adaptive fusion")
    ax_b.barh(y_b, pt, left=pf + pr, height=0.68, color=NPG_CAND_COLORS["Teacher-related"], edgecolor="#FFFFFF", lw=0.75, label="Teacher-related")

    for yi, (vf, vr, vt) in enumerate(zip(pf, pr, pt)):
        if vf >= 12.0:
            ax_b.text(vf / 2.0, yi, f"{int(round(vf))}%", ha="center", va="center", fontsize=7.2, color="#1A1A1A", fontweight="bold")
        if vr >= 12.0:
            ax_b.text(vf + vr / 2.0, yi, f"{int(round(vr))}%", ha="center", va="center", fontsize=7.2, color="#FFFFFF", fontweight="bold")
        if vt >= 12.0:
            ax_b.text(vf + vr + vt / 2.0, yi, f"{int(round(vt))}%", ha="center", va="center", fontsize=7.2, color="#FFFFFF", fontweight="bold")

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(ds_ord["dataset"].tolist(), fontsize=8.0)
    ax_b.set_xlim(0, 100)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Candidate selection share (%)")
    add_panel_label(ax_b, "b", x=-0.22, y=1.04)

    ax_c.set_aspect("equal")
    ax_c.axis("off")
    sizes = [n_fix, n_rcf, n_tea]
    labels_3 = [
        f"Fixed fusion\n{100*n_fix/225:.2f}% ({n_fix})",
        f"Adaptive fusion\n{100*n_rcf/225:.2f}% ({n_rcf})",
        f"Teacher-related\n{100*n_tea/225:.2f}% ({n_tea})",
    ]
    cols_3 = [
        NPG_CAND_COLORS["Fixed fusion"],
        NPG_CAND_COLORS["Adaptive fusion"],
        NPG_CAND_COLORS["Teacher-related"],
    ]
    wedges, _ = ax_c.pie(
        sizes, startangle=90, counterclock=False, colors=cols_3,
        wedgeprops=dict(width=0.36, edgecolor="#FFFFFF", linewidth=1.4),
        radius=0.80,
    )
    ax_c.text(0, 0.04, "225", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1A1A1A")
    ax_c.text(0, -0.14, "folds", ha="center", va="center", fontsize=8.5, color="#4A5568")

    callout_pos = [
        (0.86, 0.72, "left"),
        (0.76, -0.78, "left"),
        (-0.88, -0.10, "right"),
    ]
    for w, txt, (tx, ty, ha) in zip(wedges, labels_3, callout_pos):
        ang = np.deg2rad(0.5 * (w.theta1 + w.theta2))
        x0, y0 = 0.78 * np.cos(ang), 0.78 * np.sin(ang)
        ax_c.annotate(
            txt, xy=(x0, y0), xytext=(tx, ty),
            fontsize=7.3, color="#222222", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75, connectionstyle="angle3,angleA=0,angleB=90"),
        )
    ax_c.set_xlim(-1.55, 1.55)
    ax_c.set_ylim(-1.12, 1.12)
    add_panel_label(ax_c, "c", x=0.02, y=1.04)

    leg_h = [
        Patch(facecolor=NPG_CAND_COLORS["Fixed fusion"], edgecolor="#FFFFFF", lw=0.5, label="Fixed fusion (74 / 225)"),
        Patch(facecolor=NPG_CAND_COLORS["Adaptive fusion"], edgecolor="#FFFFFF", lw=0.5, label="Adaptive fusion (35 / 225)"),
        Patch(facecolor=NPG_CAND_COLORS["Teacher-related"], edgecolor="#FFFFFF", lw=0.5, label="Teacher-related: LR 39, RF 28, Ens 27, XGB 22 (116 / 225)"),
    ]
    fig.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.50, -0.025), ncol=3,
               fontsize=7.4, frameon=True, columnspacing=1.0, handlelength=1.2)

    save_nature_figure(fig, out_dir / "Fig05_attribution_and_candidate_selection")


def make_fig6(out_dir: Path):
    """
    Fig. 6 (R1.5.6.2 Corrected):
      - Panel a: 5 entropy bins (108,130 total OOF records; [0, 0.2) errors = 139) + real mean_T.
      - Panel b: Exact 4,000-record subsample (3,637 correct, 363 incorrect); legend uses
        'Correct prediction', 'Incorrect prediction', and 'Theoretical entropy curve'
        positioned cleanly outside below Panel b so ZERO scatter dots or curves are occluded!
    """
    apply_nature_style()
    b5 = pd.read_csv(DATA_DIR / "Fig06a_five_entropy_bins.csv")
    b50 = pd.read_csv(DATA_DIR / "Fig06b_empirical_50bin_means.csv")
    oof_sub = pd.read_csv(DATA_DIR / "Fig06b_real_oof_scatter_subsample_seed2026.csv")

    tot_n = int(b5["n_records"].sum())
    low_err = int(b5.loc[0, "n_error"])
    assert tot_n == 108130, f"Fig. 6a total OOF mismatch: {tot_n}"
    assert low_err == 139, f"Fig. 6a low-entropy error mismatch: {low_err}"

    cor = oof_sub[oof_sub["correct"] == 1]
    inc = oof_sub[oof_sub["correct"] == 0]
    n_sub_tot, n_sub_cor, n_sub_inc = len(oof_sub), len(cor), len(inc)
    assert (n_sub_tot, n_sub_cor, n_sub_inc) == (4000, 3637, 363), (
        f"Fig. 6b subsample mismatch: {(n_sub_tot, n_sub_cor, n_sub_inc)}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=mm_figsize(DOUBLE_COL_MM, 80.0),
        gridspec_kw={"width_ratios": [1.10, 1.0], "wspace": 0.54},
    )

    # --- Panel a ---
    style_nature_ax(ax1, grid_axis="y", right_spine=False)
    x = np.arange(len(b5))
    err_pct = b5["error_rate_pct"].to_numpy(dtype=float)
    cnt = b5["n_records"].to_numpy(dtype=int)
    coral_grad = ["#FADBD8", "#F5B7B1", "#F1948A", "#EC7063", "#E64B35"]

    ax1.bar(x, err_pct, width=0.58, color=coral_grad, edgecolor="#222222", lw=0.6, zorder=3)
    for xi, (ev, nv) in enumerate(zip(err_pct, cnt)):
        ax1.text(xi, ev + 1.0, f"{ev:.2f}%", ha="center", va="bottom", fontsize=7.3,
                 fontweight="bold" if xi in (0, 4) else "normal", color="#991B1B")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{eb}\nn={int(n):,}" for eb, n in zip(b5["entropy_bin"], cnt)], fontsize=6.5)
    ax1.set_ylim(0, 46.5)
    ax1.set_xlabel("Normalized teacher entropy bin, H")
    ax1.set_ylabel("Teacher error rate (%)", color="#991B1B")
    ax1.tick_params(axis="y", colors="#991B1B")

    if "mean_T" in b5.columns:
        ax1_r = ax1.twinx()
        ax1_r.spines["top"].set_visible(False)
        ax1_r.spines["left"].set_visible(False)
        ax1_r.spines["bottom"].set_visible(False)
        ax1_r.spines["right"].set_color("#3C5488")
        ax1_r.spines["right"].set_linewidth(0.8)
        ax1_r.grid(False)
        t_vals = b5["mean_T"].to_numpy(dtype=float)
        ax1_r.plot(x, t_vals, color="#3C5488", lw=1.6, marker="o", markersize=5.2,
                   markerfacecolor="#3C5488", markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=6)
        for xi, tv in enumerate(t_vals):
            if xi < 3:
                ax1_r.annotate(f"{tv:.2f}", (xi, tv), xytext=(0, 7), textcoords="offset points",
                               ha="center", fontsize=6.7, color="#3C5488", fontweight="bold")
            elif xi == 3:
                ax1_r.annotate(f"{tv:.2f}", (xi, tv), xytext=(-5, 7), textcoords="offset points",
                               ha="right", fontsize=6.7, color="#3C5488", fontweight="bold")
            else:
                ax1_r.annotate(
                    f"{tv:.2f}", (xi, tv), xytext=(-14, -4), textcoords="offset points",
                    ha="right", va="top", fontsize=6.7, color="#3C5488", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.92),
                )
        ax1_r.set_ylim(0.90, 2.08)
        ax1_r.set_ylabel(r"Mean distillation temperature, $T_i$", color="#3C5488", labelpad=5)
        ax1_r.tick_params(axis="y", colors="#3C5488", direction="out", length=3.0, width=0.8)

    ax1.set_title(f"Total OOF records: n = {tot_n:,}", fontsize=7.6, color="#4A5568", loc="right", pad=4)
    add_panel_label(ax1, "a", x=-0.16, y=1.05)

    # --- Panel b (R1.5.6.2 corrected counts + zero-occlusion legend below axis!) ---
    style_nature_ax(ax2, grid_axis="both")
    ax2.scatter(cor["H"], cor["r_i"], s=7.0, color="#3C5488", alpha=0.28, edgecolors="none",
                label="Correct prediction", rasterized=True, zorder=3)
    ax2.scatter(inc["H"], inc["r_i"], s=9.5, color="#E64B35", alpha=0.45, edgecolors="none",
                label="Incorrect prediction", rasterized=True, zorder=4)

    r_grid = np.linspace(1e-4, 1.0 - 1e-4, 500)
    h_theo = -(r_grid * np.log2(r_grid) + (1.0 - r_grid) * np.log2(1.0 - r_grid))
    ax2.plot(h_theo, r_grid, color="#1A1A1A", lw=1.2, ls="--", label="Theoretical entropy curve", zorder=5)
    ax2.axhline(0.5, color="#94A3B8", lw=0.85, ls=":", zorder=2)
    ax2.text(0.98, 0.515, "r = 0.5", ha="right", va="bottom", fontsize=7.0, color="#64748B")

    zx0, zx1, zy0, zy1 = 0.0, 0.35, 0.0, 0.15
    ax2.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                            facecolor="#FDF2F0", edgecolor="#E64B35", lw=0.8, ls="--", zorder=2))

    axins = ax2.inset_axes([0.145, 0.34, 0.455, 0.36])
    style_nature_ax(axins, grid_axis="both")
    for sp in ("top", "right", "left", "bottom"):
        axins.spines[sp].set_visible(True)
        axins.spines[sp].set_color("#E64B35")
        axins.spines[sp].set_linewidth(0.7)
    axins.set_facecolor("#FFFDFC")

    mask_lo = r_grid <= 0.16
    axins.plot(h_theo[mask_lo], r_grid[mask_lo], color="#1A1A1A", lw=1.0, ls="--", zorder=3)
    inc_z = inc[(inc["H"] <= zx1) & (inc["r_i"] <= zy1)]
    axins.scatter(inc_z["H"], inc_z["r_i"], s=14, color="#E64B35", alpha=0.65, edgecolor="#FFFFFF", lw=0.35, zorder=5)
    b50_z = b50[(b50["mean_H"] <= zx1) & (b50["mean_r"] <= zy1)]
    axins.scatter(b50_z["mean_H"], b50_z["mean_r"], s=18, color="#6A4C93", marker="D", edgecolor="#FFFFFF", lw=0.4, zorder=6)
    axins.axvline(0.20, color="#E64B35", lw=0.7, ls=":", zorder=2)
    axins.text(0.015, 0.125, f"Confident errors\nin [0, 0.2): {low_err}", fontsize=6.3, fontweight="bold",
               color="#B91C1C", ha="left", va="top",
               bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#F5B7B1", lw=0.5, alpha=0.95))
    axins.set_xlim(zx0, zx1)
    axins.set_ylim(zy0, zy1)
    axins.set_xticks([0.0, 0.1, 0.2, 0.3])
    axins.set_yticks([0.00, 0.05, 0.10, 0.15])
    axins.tick_params(labelsize=6.0, length=2.0, pad=1.5)
    axins.set_title("Low-entropy error zoom", fontsize=6.7, fontweight="bold", color="#B91C1C", pad=2.0)

    ax2.plot([zx0, 0.132], [zy1, 0.335], color="#E64B35", lw=0.6, ls=":", zorder=3)
    ax2.plot([zx1, 0.610], [zy1, 0.335], color="#E64B35", lw=0.6, ls=":", zorder=3)

    ax2.set_xlim(-0.02, 1.03)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_xlabel("Normalized predictive entropy, H")
    ax2.set_ylabel(r"True-class reliability, $r_i$")
    ax2.set_title(f"Subsample: n = {n_sub_tot:,} ({n_sub_cor:,} correct, {n_sub_inc:,} incorrect)",
                  fontsize=7.0, color="#4A5568", loc="right", pad=4)

    # Legend placed cleanly below Panel b (ZERO occlusion of any scatter point or curve!)
    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3C5488", markersize=5.0, alpha=0.75, label="Correct prediction"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#E64B35", markersize=5.0, alpha=0.85, label="Incorrect prediction"),
        Line2D([0], [0], color="#1A1A1A", lw=1.2, ls="--", label="Theoretical entropy curve"),
    ]
    ax2.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.48, -0.22),
        ncol=2, fontsize=6.6, handletextpad=0.35, columnspacing=0.85, borderpad=0.32, frameon=True,
    )
    add_panel_label(ax2, "b", x=-0.16, y=1.05)

    save_nature_figure(fig, out_dir / "Fig06_entropy_and_teacher_reliability")


def make_fig7(out_dir: Path):
    apply_nature_style()
    ext = pd.read_csv(DATA_DIR / "Fig07_external_2x3_representative_10methods.csv")

    method_order = [
        "A", "KD_RCF", "KD", "CBD",
        "ensemble", "teacher_only",
        "Stacking", "Soft Voting", "XGBoost", "BalancedRF",
    ]
    y_pos = np.arange(len(method_order))[::-1]

    fig, axes = plt.subplots(
        2, 3, figsize=mm_figsize(DOUBLE_COL_MM, 122.0),
        gridspec_kw={"hspace": 0.50, "wspace": 0.13},
    )

    row_cfg = [
        ("Mammography_OpenML", "Mammography_OpenML (IR = 42.01, M-A)", 260.0 / 11183.0, ["a", "b", "c"]),
        ("Abalone19_KEEL", "Abalone19_KEEL (IR = 129.44, Original)", 32.0 / 4174.0, ["d", "e", "f"]),
    ]
    col_cfg = [
        ("MCC", "MCC (25-fold mean ± SD)"),
        ("AP", "AP (25-fold mean ± SD)"),
        ("AUC", "ROC-AUC (25-fold mean ± SD)"),
    ]

    for ri, (ds, row_title, prev, p_lbls) in enumerate(row_cfg):
        g = ext[ext["dataset"] == ds].set_index("method").loc[method_order]
        for ci, (mcol, xlabel) in enumerate(col_cfg):
            ax = axes[ri, ci]
            style_nature_ax(ax, grid_axis="x")
            ax.axhspan(y_pos[0] - 0.45, y_pos[0] + 0.45, color=HERO_HIGHLIGHT_BG, zorder=0)

            vals = g[f"{mcol}_mean"].to_numpy(dtype=float)
            sds = g[f"{mcol}_sd"].to_numpy(dtype=float)

            for yp in y_pos:
                ax.axhline(yp, color="#F1F4F8", lw=0.6, zorder=1)

            for idx_m, m in enumerate(method_order):
                yp = y_pos[idx_m]
                v, s = vals[idx_m], sds[idx_m]
                col = NPG_METHOD_COLOR.get(m, "#5A6978")
                if m == "A":
                    lw_e, ms, mk, z = 1.6, 54, "o", 6
                elif m == "KD_RCF":
                    lw_e, ms, mk, z = 1.3, 40, "D", 5
                elif m == "ensemble":
                    lw_e, ms, mk, z = 1.2, 36, "s", 5
                else:
                    lw_e, ms, mk, z = 1.0, 28, "o", 4

                ax.errorbar(v, yp, xerr=s, fmt="none", ecolor=col, elinewidth=lw_e, capsize=2.0, alpha=0.90, zorder=z)
                ax.scatter([v], [yp], s=ms, color=col, marker=mk, edgecolor="#FFFFFF", lw=0.65, zorder=z + 1)

            if mcol == "AP":
                ax.axvline(prev, color="#4A5568", ls="--", lw=0.95, zorder=2)
                if ri == 0:
                    ax.text(prev + 0.03, 0.70, f"Prevalence\n{prev:.4f}", fontsize=6.5, color="#4A5568",
                            ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#D5DBE3", alpha=0.95))
                else:
                    ax.annotate(
                        f"Prevalence\n{prev:.4f}", xy=(prev, 6.5), xytext=(0.076, 6.9),
                        fontsize=6.4, color="#4A5568", ha="left", va="center",
                        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#D5DBE3", alpha=0.95),
                        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.7, shrinkB=2.0),
                        zorder=8,
                    )

            if ri == 1 and mcol == "MCC":
                ax.axvline(0.0, color="#94A3B8", ls=":", lw=0.8, zorder=2)

            if ri == 0:
                if mcol == "MCC": ax.set_xlim(0.32, 0.86)
                elif mcol == "AP": ax.set_xlim(0.0, 0.90)
                else: ax.set_xlim(0.90, 0.985)
            else:
                if mcol == "MCC": ax.set_xlim(-0.045, 0.165)
                elif mcol == "AP": ax.set_xlim(-0.012, 0.135)
                else: ax.set_xlim(0.54, 0.94)

            ax.set_yticks(y_pos)
            if ci == 0:
                ax.set_yticklabels([SHORT_NAME[m] for m in method_order], fontsize=7.7)
                for lbl, m in zip(ax.get_yticklabels(), method_order):
                    if m == "A": lbl.set_fontweight("bold"); lbl.set_color(NPG_METHOD_COLOR["A"])
                    elif m == "KD_RCF": lbl.set_fontweight("bold"); lbl.set_color(NPG_METHOD_COLOR["KD_RCF"])
                    elif m == "ensemble": lbl.set_color(NPG_METHOD_COLOR["ensemble"])
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)

            ax.set_ylim(-0.65, len(method_order) - 0.35)
            ax.set_xlabel(xlabel, fontsize=8.2)
            ax.tick_params(axis="x", labelsize=7.5)
            add_panel_label(ax, p_lbls[ci], x=-0.10 if ci > 0 else -0.34, y=1.01)
            if ci == 1:
                ax.set_title(row_title, fontsize=8.8, fontweight="bold", color="#1A1A1A", pad=18)

    save_nature_figure(fig, out_dir / "Fig07_external_severe_imbalance_2x3")


def make_fig8(out_dir: Path):
    apply_nature_style()
    mr = pd.read_csv(DATA_DIR / "Fig08a_mcc_friedman_mean_ranks.csv").sort_values("friedman_mean_rank", ascending=True).reset_index(drop=True)
    wtl = pd.read_csv(DATA_DIR / "Fig08b_mcc_win_tie_loss.csv")
    fr = pd.read_csv(RES_DIR / "EXP10_FRIEDMAN_ALL_METRICS.csv")
    fr_mcc = fr[fr["metric"] == "MCC"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=mm_figsize(DOUBLE_COL_MM, 106.0),
        gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 0.42},
    )

    style_nature_ax(ax1, grid_axis="x")
    y1 = np.arange(len(mr))[::-1]
    top3 = set(mr["method"].iloc[:3].tolist())

    for i, (_, r) in enumerate(mr.iterrows()):
        m = r["method"]
        rk = float(r["friedman_mean_rank"])
        yp = y1[i]
        if m == "A":
            ax1.axhspan(yp - 0.44, yp + 0.44, color=HERO_HIGHLIGHT_BG, zorder=0)
            col, lw, ms = NPG_METHOD_COLOR["A"], 1.8, 52
        elif m in top3:
            col, lw, ms = "#3C5488", 1.3, 34
        else:
            col, lw, ms = "#8491B4", 1.0, 26

        ax1.hlines(yp, 1.0, rk, color=col, lw=lw, alpha=0.85, zorder=3)
        ax1.scatter([rk], [yp], s=ms, color=col, edgecolor="#FFFFFF", lw=0.6, zorder=4)
        ax1.text(rk + 0.40, yp, f"{rk:.2f}", va="center", ha="left", fontsize=7.3,
                 fontweight="bold" if m == "A" else "normal",
                 color=NPG_METHOD_COLOR["A"] if m == "A" else "#222222")

    ax1.set_yticks(y1)
    ax1.set_yticklabels([SHORT_NAME[m] for m in mr["method"]], fontsize=7.6)
    for lbl, m in zip(ax1.get_yticklabels(), mr["method"]):
        if m == "A": lbl.set_fontweight("bold"); lbl.set_color(NPG_METHOD_COLOR["A"])
        elif m in top3: lbl.set_color("#3C5488")

    ax1.set_xlim(1.0, 21.8)
    ax1.set_ylim(-0.65, len(mr) - 0.35)
    ax1.set_xticks([1, 5, 10, 15, 20])
    ax1.set_xlabel("Friedman mean rank (lower is better)")
    ax1.set_title(rf"Friedman $\chi^2$ = {fr_mcc['friedman_chi2']:.2f}, df = 19, $p = 2.55 \times 10^{{-7}}$",
                  fontsize=7.6, color="#4A5568", loc="left", pad=5)
    add_panel_label(ax1, "a", x=-0.34, y=1.04)

    style_nature_ax(ax2, grid_axis="x")
    wtl_s = wtl.sort_values(["wins", "oriented_advantage"], ascending=[False, False]).reset_index(drop=True)
    y2 = np.arange(len(wtl_s))[::-1]
    w_arr = wtl_s["wins"].to_numpy()
    t_arr = wtl_s["ties"].to_numpy()
    l_arr = wtl_s["losses"].to_numpy()

    ax2.barh(y2, w_arr, height=0.68, color=NPG_WTL_COLORS["Win"], edgecolor="#FFFFFF", lw=0.6, label="Win")
    ax2.barh(y2, t_arr, left=w_arr, height=0.68, color=NPG_WTL_COLORS["Tie"], edgecolor="#FFFFFF", lw=0.6, label="Tie")
    ax2.barh(y2, l_arr, left=w_arr + t_arr, height=0.68, color=NPG_WTL_COLORS["Loss"], edgecolor="#FFFFFF", lw=0.6, label="Loss")

    for i, (wv, tv, lv) in enumerate(zip(w_arr, t_arr, l_arr)):
        yp = y2[i]
        if wv > 0:
            ax2.text(wv / 2.0, yp, str(int(wv)), ha="center", va="center", fontsize=7.4, color="#FFFFFF", fontweight="bold")
        if tv > 0:
            ax2.text(wv + tv / 2.0, yp, str(int(tv)), ha="center", va="center", fontsize=7.2, color="#222222", fontweight="bold")
        if lv > 0:
            ax2.text(wv + tv + lv / 2.0, yp, str(int(lv)), ha="center", va="center", fontsize=7.4, color="#FFFFFF", fontweight="bold")

    min_holm = float(wtl["holm_p_full_190"].min())
    ax2.set_yticks(y2)
    ax2.set_yticklabels([SHORT_NAME[m] for m in wtl_s["right"]], fontsize=7.6)
    ax2.set_xlim(0, 9.0)
    ax2.set_ylim(-0.65, len(wtl_s) - 0.35)
    ax2.set_xticks([0, 3, 6, 9])
    ax2.set_xlabel("Dataset count (N = 9 core datasets)")
    ax2.set_title(rf"Wilcoxon–Holm (190 pairs): min $p_{{\mathrm{{adj}}}}$ = {min_holm:.4f} (all n.s.)",
                  fontsize=7.6, color="#4A5568", loc="left", pad=5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=7.8, frameon=True, handlelength=1.2)
    add_panel_label(ax2, "b", x=-0.34, y=1.04)

    save_nature_figure(fig, out_dir / "Fig08_statistical_comparison")


def make_contact_sheet(out_dir: Path):
    apply_nature_style()
    pngs = [
        ("Fig. 4 — Performance & Positive-Class Probability Error", out_dir / "Fig04_performance_and_error_distributions.png"),
        ("Fig. 5 — Matched Attribution & Candidate Selection", out_dir / "Fig05_attribution_and_candidate_selection.png"),
        ("Fig. 6 — Entropy & Teacher Reliability (3,637 / 363 Subsample)", out_dir / "Fig06_entropy_and_teacher_reliability.png"),
        ("Fig. 7 — External Generalization under Severe Class Imbalance", out_dir / "Fig07_external_severe_imbalance_2x3.png"),
        ("Fig. 8 — Dataset-Block Statistical Comparison", out_dir / "Fig08_statistical_comparison.png"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(15.0, 17.5), facecolor="#F8FAFC")
    axes_flat = axes.ravel()
    for i, (title, p) in enumerate(pngs):
        ax = axes_flat[i]
        img = mpimg.imread(str(p))
        ax.imshow(img)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#111111", pad=6)
        ax.axis("off")
    axes_flat[5].axis("off")
    axes_flat[5].text(
        0.5, 0.5,
        "EAKD-RCF (Final-A) R1.5.6.2 Release\nMain Experimental Figures (Fig. 4 – Fig. 8)\n\n"
        "• Width: 180 mm (double-column)\n"
        "• Font: Arial (editable PDF type 42 / SVG none)\n"
        "• Palette: Unified NPG Semantic\n"
        "• Resolution: 600 DPI PNG + PDF + SVG\n"
        "• Source Data: R156.1 Verified (100% Repo-Local)",
        ha="center", va="center", fontsize=11, color="#334155",
        bbox=dict(boxstyle="round,pad=0.8", fc="#FFFFFF", ec="#CBD5E1", lw=1.0),
    )
    plt.tight_layout(pad=1.2)
    fig.savefig(str(out_dir / "ALL_FIG04_TO_FIG08_CONTACT_SHEET.png"), dpi=220, bbox_inches="tight", facecolor="#F8FAFC")
    plt.close(fig)


DISPATCH = {
    "Fig04": make_fig4,
    "Fig05": make_fig5,
    "Fig06": make_fig6,
    "Fig07": make_fig7,
    "Fig08": make_fig8,
}


def main():
    ap = argparse.ArgumentParser(description="Generate Nature-style Main Figures (Fig. 4 - Fig. 8) from repo-local data.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", nargs="+", choices=list(DISPATCH.keys()), default=None)
    ap.add_argument("--no-contact-sheet", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = args.only if args.only else list(DISPATCH.keys())
    for k in targets:
        DISPATCH[k](args.out_dir)
        print(f"Generated {k} -> {args.out_dir}")
    if (args.only is None) and (not args.no_contact_sheet):
        make_contact_sheet(args.out_dir)
        print(f"Generated ALL_FIG04_TO_FIG08_CONTACT_SHEET.png -> {args.out_dir}")


if __name__ == "__main__":
    main()
