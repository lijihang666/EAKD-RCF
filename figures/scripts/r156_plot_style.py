# -*- coding: utf-8 -*-
"""
R1.5.6 Unified Publication Figure Style & Color Palette (P14 Strict Compliance)
- White background, Times New Roman font, crisp black axes, thin light gray grid.
- Consistent method colors across ALL Main (Fig. 4-8) & Supplementary (Fig. S1-S18) figures:
    * EAKD-RCF (Final-A): Red (#C62828)
    * Conventional KD + RCF: Purple (#6A1B9A)
    * Conventional KD: Blue (#1565C0)
- Candidate selection palette: Gray (#64748B / #94A3B8) / Blue (#1D4ED8) / Purple (#6A1B9A)
- Win/Tie/Loss palette: Green (#2E7D32) / Yellow-Amber (#F9A825) / Red (#C62828)
- Exports PDF + SVG + 600 dpi PNG cleanly.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DISPLAY_NAME = {
    "A": "EAKD-RCF",
    "KD_RCF": "Conventional KD + RCF",
    "KD": "Conventional KD",
    "CBD": "CBD",
    "Stacking": "Stacking",
    "Soft Voting": "Soft Voting",
    "SRW-KD": "SRW-KD",
    "BKD": "BKD",
    "CCKD": "CCKD",
    "CalibKD": "CalibKD",
    "UMKD-UDD-adapted": "UMKD-UDD-adapted",
    "Yang-ATD-adapted": "Yang-ATD-adapted",
    "CB-DistillGrad": "CB-DistillGrad",
    "XGBoost": "XGBoost",
    "RF": "RF",
    "LR": "LR",
    "BalancedRF": "BalancedRF",
    "EasyEnsemble": "EasyEnsemble",
    "AdaBoost": "AdaBoost",
    "RUSBoost": "RUSBoost",
    "SMOTE + LR": "SMOTE + LR",
    "ensemble": "Teacher Ensemble",
    "teacher_only": "Teacher-only selection",
    "noKD_RCF": "Supervised MLP + RCF",
    "fixed": "EAKD + Fixed fusion",
    "student": "EAKD student",
    "supervised": "Supervised MLP",
}

SHORT_NAME = {
    "A": "EAKD-RCF",
    "KD_RCF": "KD + RCF",
    "KD": "Conventional KD",
    "CBD": "CBD",
    "Stacking": "Stacking",
    "Soft Voting": "Soft Voting",
    "SRW-KD": "SRW-KD",
    "BKD": "BKD",
    "CCKD": "CCKD",
    "CalibKD": "CalibKD",
    "UMKD-UDD-adapted": "UMKD-UDD",
    "Yang-ATD-adapted": "Yang-ATD",
    "CB-DistillGrad": "CB-DistillGrad",
    "XGBoost": "XGBoost",
    "RF": "RF",
    "LR": "LR",
    "BalancedRF": "BalancedRF",
    "EasyEnsemble": "EasyEnsemble",
    "AdaBoost": "AdaBoost",
    "RUSBoost": "RUSBoost",
    "SMOTE + LR": "SMOTE + LR",
    "ensemble": "Teacher Ensemble",
    "teacher_only": "Teacher-only sel.",
    "noKD_RCF": "NoKD + RCF",
    "fixed": "Fixed fusion",
    "student": "EAKD student",
    "supervised": "Supervised MLP",
}

METHOD_COLOR = {
    "A": "#C62828",                 # Red (Mandatory P14)
    "KD_RCF": "#6A1B9A",            # Purple (Mandatory P14)
    "KD": "#1565C0",                # Blue (Mandatory P14)
    "CBD": "#00838F",               # Teal
    "Stacking": "#2E7D32",          # Forest green
    "Soft Voting": "#EF6C00",       # Orange
    "XGBoost": "#37474F",           # Charcoal
    "RF": "#558B2F",                # Olive green
    "LR": "#4E342E",                # Brown
    "BalancedRF": "#0277BD",        # Steel blue
    "EasyEnsemble": "#AD1457",      # Magenta-crimson
    "AdaBoost": "#795548",          # Warm brown
    "RUSBoost": "#D84315",          # Rust orange
    "SMOTE + LR": "#6D4C41",        # Taupe
    "SRW-KD": "#00695C",            # Deep teal
    "BKD": "#283593",               # Indigo
    "CCKD": "#4527A0",              # Deep violet
    "CalibKD": "#5D4037",           # Dark earth
    "UMKD-UDD-adapted": "#0097A7",  # Cyan-teal
    "Yang-ATD-adapted": "#9E9D24",  # Olive-gold
    "CB-DistillGrad": "#7B1FA2",    # Plum
    "ensemble": "#1E88E5",          # Bright blue
    "teacher_only": "#546E7A",      # Slate
    "noKD_RCF": "#8E24AA",          # Medium purple
    "fixed": "#455A64",             # Blue-gray
    "student": "#1976D2",           # Medium blue
    "supervised": "#78909C",        # Cool gray
}

CAND_COLORS = {
    "Fixed fusion": "#64748B",        # Slate gray
    "Adaptive fusion": "#1D4ED8",     # Royal blue
    "Teacher-related": "#6A1B9A",     # Purple
    "Teacher Ensemble": "#7B1FA2",    # Purple 1
    "LR Teacher": "#9C27B0",          # Purple 2
    "RF Teacher": "#BA68C8",          # Purple 3
    "XGBoost Teacher": "#CE93D8",     # Purple 4
}

WTL_COLORS = {
    "Win": "#2E7D32",   # Green
    "Tie": "#F9A825",   # Yellow-Amber
    "Loss": "#C62828",  # Red
}


def apply_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#D9DDE3",
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
        "grid.alpha": 0.85,
        "axes.axisbelow": True,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_ax(ax, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#111111")
    ax.spines["bottom"].set_color("#111111")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors="#111111", width=0.8, length=3.5)
    ax.grid(True, axis=grid_axis, color="#E2E6EC", linewidth=0.55, linestyle="-", alpha=0.9)


def save_pub_fig(fig, stem_path: Path):
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(stem_path) + ".pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(str(stem_path) + ".svg", bbox_inches="tight", facecolor="white")
    fig.savefig(str(stem_path) + ".png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
