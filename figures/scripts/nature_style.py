# -*- coding: utf-8 -*-
"""
Nature / Scientific Reports Publication Visual Specification (NPG Palette & Typography)
- Global sans-serif font: Arial (fallbacks: Helvetica, Liberation Sans, DejaVu Sans).
  Toggle USE_SERIF = True at top to switch cleanly to Times New Roman.
- Editable vector output: pdf.fonttype = 42, ps.fonttype = 42, svg.fonttype = "none".
- Minimalist axes: left & bottom spines only (0.8 pt, #222222), outward ticks (3 pt),
  white background (#FFFFFF), very subtle dashed grid (#E5E9F0, 0.5 pt).
- Unified NPG semantic palette shared strictly across Fig. 4 - Fig. 8.
- Fixed double-column width 180 mm (7.0866 in), exported at 600 DPI PNG + PDF + SVG.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One-click typography toggle: False -> Arial (Nature default), True -> Times New Roman
USE_SERIF = False

MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_MM = 180.0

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

# Unified NPG Semantic Color Palette (strictly consistent across all 5 figures)
NPG_METHOD_COLOR = {
    "A": "#E64B35",                 # NPG Vermilion Red (Hero method)
    "KD_RCF": "#6A4C93",            # Deep Violet (Key attribution control)
    "Stacking": "#3C5488",          # NPG Deep Navy Blue
    "Soft Voting": "#4DBBD5",       # NPG Ice Cyan Blue
    "ensemble": "#00A087",          # NPG Teal Green
    "teacher_only": "#3B9AB2",      # Blue-Teal
    # Other KD comparators (soft NPG family)
    "CBD": "#E69F00",               # Soft Amber Gold
    "SRW-KD": "#91D1C2",            # Soft Mint Teal
    "BKD": "#8491B4",               # Soft Slate Blue
    "CCKD": "#F39B7F",              # Soft Coral Peach
    "KD": "#5C78A8",                # Medium NPG Blue (distinct from Stacking)
    "CalibKD": "#9FA8C2",           # Muted Periwinkle
    "UMKD-UDD-adapted": "#7AB8B0",  # Muted Seafoam
    "Yang-ATD-adapted": "#D4A373",  # Soft Ochre
    "CB-DistillGrad": "#C48B7B",    # Muted Terracotta
    # Classical / Imbalance baselines (neutral gray-slate family)
    "XGBoost": "#5A6978",           # Cool Slate
    "RF": "#7E8C9A",                # Medium Cool Gray
    "LR": "#8E9AA8",                # Neutral Gray
    "BalancedRF": "#7E8C9A",        # Cool Gray
    "EasyEnsemble": "#98A4B0",      # Soft Steel Gray
    "SMOTE + LR": "#A2ADB8",        # Light Cool Gray
    "AdaBoost": "#B0BAC5",          # Pale Slate
    "RUSBoost": "#B0BAC5",          # Pale Slate
}

NPG_CAND_COLORS = {
    "Fixed fusion": "#A6B1BD",      # Neutral Silver-Gray
    "Adaptive fusion": "#3C5488",   # NPG Deep Navy
    "Teacher-related": "#8E5B9A",   # Muted Plum Violet
}

NPG_WTL_COLORS = {
    "Win": "#00A087",   # NPG Teal Green
    "Tie": "#F4D35E",   # Soft Warm Yellow
    "Loss": "#E64B35",  # NPG Vermilion Red
}

HERO_HIGHLIGHT_BG = "#FDF2F0"  # Ultra-soft blush tint for EAKD-RCF rows


def mm_figsize(width_mm: float, height_mm: float):
    return (width_mm * MM_TO_IN, height_mm * MM_TO_IN)


def apply_nature_style(use_serif: bool = None):
    if use_serif is None:
        use_serif = USE_SERIF
    if use_serif:
        font_rc = {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
        }
    else:
        font_rc = {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
        }

    plt.rcParams.update({
        **font_rc,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E5E9F0",
        "grid.linewidth": 0.5,
        "grid.linestyle": "--",
        "grid.alpha": 1.0,
        "axes.axisbelow": True,
        "axes.titlesize": 9.0,
        "axes.titleweight": "normal",
        "axes.labelsize": 9.5,
        "axes.labelcolor": "#1A1A1A",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#D5DBE3",
        "legend.framealpha": 0.96,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_nature_ax(ax, grid_axis="both", right_spine=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(right_spine)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    if right_spine:
        ax.spines["right"].set_color("#3C5488")
        ax.spines["right"].set_linewidth(0.8)
    ax.tick_params(direction="out", length=3.0, width=0.8, colors="#222222")
    ax.set_axisbelow(True)
    if grid_axis is None:
        ax.grid(False)
    else:
        ax.grid(True, axis=grid_axis, color="#E5E9F0", linewidth=0.5, linestyle="--", zorder=0)


def add_panel_label(ax, label: str, x: float = -0.14, y: float = 1.07):
    """Nature-style lowercase bold 11 pt corner panel label (no parentheses), outside top-left."""
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=11.0, fontweight="bold", color="#111111",
        ha="left", va="bottom", clip_on=False,
    )


def save_nature_figure(fig, stem_path: Path):
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(stem_path) + ".pdf", bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    fig.savefig(str(stem_path) + ".svg", bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    fig.savefig(str(stem_path) + ".png", dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    plt.close(fig)
