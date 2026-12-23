# -*- coding: utf-8 -*-
"""
R156.2 Supplementary Figure Refinement — Shared Author-Aligned Publication Style.
Inherits the exact visual language, Times New Roman typography, and NPG-aligned method
color palette from the author's latest Main Manuscript Figs. 4-8.

Hard guarantees:
- Verifies real installed `Times New Roman` TTF fonts; raises RuntimeError if unavailable.
- TrueType PDF font embedding (pdf.fonttype=42) & editable SVG text (svg.fonttype="none").
- White background, thin light-gray dashed grid, outward ticks, left/bottom spines only.
- Canonical display names strictly aligned with the latest revised manuscript (ZERO internal codes).
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

MM_TO_IN = 1.0 / 25.4
SINGLE_COL_IN = 85.0 * MM_TO_IN
DOUBLE_COL_IN = 175.0 * MM_TO_IN

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_ROOT = REPO_ROOT / "figures"
PNG_DIR = REPO_ROOT / "figures" / "supplementary"
PDF_DIR = REPO_ROOT / "figures" / "supplementary"
SVG_DIR = REPO_ROOT / "figures" / "supplementary"
SRC_OUT_DIR = REPO_ROOT / "figures" / "source_data"
SD_DIR = REPO_ROOT / "figures" / "source_data"
RES_DIR = REPO_ROOT / "results" / "r156_verified"


def verify_times_new_roman():
    hits = [f for f in fm.fontManager.ttflist if f.name == "Times New Roman"]
    if not hits:
        raise RuntimeError(
            "BLOCKED: 'Times New Roman' font is not available in matplotlib. "
            "Silent font substitution is strictly prohibited."
        )
    return hits


def apply_supp_style():
    verify_times_new_roman()
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "legend.title_fontsize": 8.2,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "axes.grid": True,
        "grid.color": "#E5E9F0",
        "grid.linewidth": 0.5,
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
    })


# ---------------------------------------------------------------------------
# Canonical Display Names (strictly aligned with author's latest Main Manuscript)
# ---------------------------------------------------------------------------
METHOD_MAP = {
    "A": "EAKD-RCF",
    "Final-A": "EAKD-RCF",
    "FinalA": "EAKD-RCF",
    "EAKD-RCF": "EAKD-RCF",
    "KD": "KD",
    "Conventional KD": "KD",
    "KD_RCF": "Conventional KD+RCF",
    "KD + RCF": "Conventional KD+RCF",
    "Conventional KD + RCF": "Conventional KD+RCF",
    "Conventional KD+RCF": "Conventional KD+RCF",
    "noKD_RCF": "Supervised MLP+RCF",
    "NoKD + RCF": "Supervised MLP+RCF",
    "Supervised MLP + RCF": "Supervised MLP+RCF",
    "Supervised MLP+RCF": "Supervised MLP+RCF",
    "supervised": "Supervised MLP",
    "Supervised MLP": "Supervised MLP",
    "student": "EAKD student",
    "EAKD student": "EAKD student",
    "fixed": "EAKD+Fixed fusion",
    "EAKD + Fixed fusion": "EAKD+Fixed fusion",
    "EAKD+Fixed fusion": "EAKD+Fixed fusion",
    "Fixed fusion": "EAKD+Fixed fusion",
    "ensemble": "Teacher Ensemble",
    "Teacher Ensemble": "Teacher Ensemble",
    "teacher_only": "Teacher-only selection",
    "Teacher-only selection": "Teacher-only selection",
    "Teacher-only sel.": "Teacher-only selection",
    "SMOTE + LR": "SMOTE+LR",
    "SMOTE+LR": "SMOTE+LR",
    "Yang-ATD-adapted": "Yang-ATD",
    "Yang-ATD": "Yang-ATD",
    "UMKD-UDD-adapted": "UMKD-UDD",
    "UMKD-UDD": "UMKD-UDD",
    "CB-DistillGrad": "CB-DistillGrad",
    "Soft Voting": "Soft Voting",
    "Stacking": "Stacking",
    "LR": "LR",
    "RF": "RF",
    "XGBoost": "XGBoost",
    "AdaBoost": "AdaBoost",
    "BalancedRF": "BalancedRF",
    "EasyEnsemble": "EasyEnsemble",
    "RUSBoost": "RUSBoost",
    "BKD": "BKD",
    "CBD": "CBD",
    "CalibKD": "CalibKD",
    "CCKD": "CCKD",
    "SRW-KD": "SRW-KD",
    "011": "w/o Dynamic Temperature",
    "101": "w/o Global Reliability",
    "110": "w/o Candidate-pool Selection",
    "noBrier": "w/o Brier Regularization",
    "REL_FIXED": "Fixed reliability (λ = 0.275)",
}

DATASET_MAP = {
    "BCWO": "BCWO",
    "Haberman": "Haberman",
    "Heart": "Heart",
    "Hepatitis": "Hepatitis",
    "Mammographic": "Mammographic",
    "Pima": "Pima",
    "Sick": "Sick",
    "WDBC": "WDBC",
    "WPBC": "WPBC",
    "Mammography_OpenML": "Mammography",
    "Mammography": "Mammography",
    "Abalone19_KEEL": "Abalone19",
    "Abalone19": "Abalone19",
}

PROTOCOL_MAP = {
    "M11-CF": "Cross-fitted validation",
    "M12-S": "Same-model validation",
    "M12-O": "Full refit with OOF calibration",
    "M12-F": "Full refit with retained calibration",
}

FACTORIAL_CELL_MAP = {
    "000": "T: Off | R: Off | C: Off",
    "001": "T: Off | R: Off | C: On",
    "010": "T: Off | R: On  | C: Off",
    "011": "T: Off | R: On  | C: On",
    "100": "T: On  | R: Off | C: Off",
    "101": "T: On  | R: Off | C: On",
    "110": "T: On  | R: On  | C: Off",
    "A":   "T: On  | R: On  | C: On (EAKD-RCF)",
    "111": "T: On  | R: On  | C: On (EAKD-RCF)",
}


def canon_method(name: str) -> str:
    s = str(name).strip()
    return METHOD_MAP.get(s, s)


def canon_dataset(name: str) -> str:
    s = str(name).strip()
    return DATASET_MAP.get(s, s)


# ---------------------------------------------------------------------------
# Author-Aligned Method Color & Marker Palette (extracted from Main Figs. 4-8)
# ---------------------------------------------------------------------------
COLOR_EAKD = "#E64B35"        # Vivid Coral-Red (author Main Figs. 4, 7, 8)
COLOR_KDRCF = "#6A4C93"       # Deep Violet-Purple (author Main Figs. 4, 7)
COLOR_STACK = "#3C5488"       # Deep Steel-Navy Blue (author Main Figs. 4, 7, 8)
COLOR_VOTE = "#4DBBD5"        # Cerulean-Cyan (author Main Figs. 4, 7)
COLOR_TEACH = "#00A087"       # Rich Teal (author Main Figs. 5a, 7)
COLOR_TONLY = "#3B9AB2"       # Ocean Teal-Blue (author Main Fig. 7)
COLOR_KD = "#4E79A7"          # Medium Steel Blue (author Main Figs. 4b, 7)
COLOR_CBD = "#E69F00"         # Golden Amber (author Main Figs. 4b, 7)
COLOR_XGB = "#6B7785"         # Slate Gray (author Main Figs. 4b, 7)
COLOR_BRF = "#7F8C9B"         # Cool Gray (author Main Fig. 7)
COLOR_LR = "#93A0AE"          # Light Slate Gray (author Main Fig. 4b)
COLOR_MLP_RCF = "#8C564B"     # Warm Umber

# Candidate 3-class colors (EXACTLY matching Main Fig. 5b/c)
CAND_FIXED = "#A6B1BD"
CAND_ADAPT = "#3C5488"
CAND_TEACH = "#8E5B9A"

# Candidate 6-class colors (harmonious with Fig. 5b/c)
CAND6_COLORS = {
    "Fixed fusion":     "#A6B1BD",
    "Adaptive fusion":  "#3C5488",
    "Teacher Ensemble": "#5A3370",
    "LR teacher":       "#7B4F96",
    "RF teacher":       "#9E73B8",
    "XGBoost teacher":  "#C3A5D8",
}

# Forest plot positive / negative colors (EXACTLY matching Main Fig. 5a)
EFF_POS = "#00A087"
EFF_NEG = "#6A4C93"

# Stable 27-method color map (consistent across ALL 19 supplementary figures)
METHOD_COLOR = {
    "EAKD-RCF": COLOR_EAKD,
    "Conventional KD+RCF": COLOR_KDRCF,
    "Stacking": COLOR_STACK,
    "Soft Voting": COLOR_VOTE,
    "Teacher Ensemble": COLOR_TEACH,
    "Teacher-only selection": COLOR_TONLY,
    "Supervised MLP+RCF": COLOR_MLP_RCF,
    "Supervised MLP": "#7A869A",
    "EAKD student": "#5B8DBE",
    "EAKD+Fixed fusion": "#99A6B5",
    "KD": COLOR_KD,
    "CBD": COLOR_CBD,
    "SRW-KD": "#2A9D8F",
    "BKD": "#5E7FA6",
    "CCKD": "#8C6BB1",
    "Yang-ATD": "#C97B63",
    "CalibKD": "#5B9BD5",
    "UMKD-UDD": "#7C6D9F",
    "CB-DistillGrad": "#B57B6E",
    "XGBoost": COLOR_XGB,
    "BalancedRF": COLOR_BRF,
    "RF": "#6E9C8E",
    "LR": COLOR_LR,
    "SMOTE+LR": "#8FA3B5",
    "EasyEnsemble": "#A58AA0",
    "AdaBoost": "#9F8777",
    "RUSBoost": "#B5A599",
    "Fixed reliability (λ = 0.275)": "#3C5488",
}

METHOD_MARKER = {
    "EAKD-RCF": "o",
    "Conventional KD+RCF": "D",
    "Teacher Ensemble": "s",
    "Teacher-only selection": "p",
    "Stacking": "s",
    "Soft Voting": "^",
    "KD": "o",
    "CBD": "v",
    "SRW-KD": "P",
    "XGBoost": "X",
    "BalancedRF": "d",
    "Fixed reliability (λ = 0.275)": "^",
}

METHOD_LINESTYLE = {
    "EAKD-RCF": "-",
    "Conventional KD+RCF": "--",
    "Teacher Ensemble": "-.",
    "KD": ":",
    "CBD": "--",
    "SRW-KD": "-.",
    "Stacking": "-",
    "Soft Voting": ":",
    "XGBoost": "-.",
    "Fixed reliability (λ = 0.275)": "-.",
}

# Locked canonical 21-method order for Figs. S15, S16, S17
# (ordered by All-Sample pooled mean |p - y| ascending from FigS15 summary CSV)
VIOLIN_21_ORDER_RAW = [
    "A", "KD_RCF", "Stacking", "XGBoost", "CBD", "Soft Voting", "SRW-KD",
    "BKD", "KD", "UMKD-UDD-adapted", "CCKD", "Yang-ATD-adapted", "CalibKD",
    "RF", "BalancedRF", "LR", "SMOTE + LR", "CB-DistillGrad", "EasyEnsemble",
    "RUSBoost", "AdaBoost",
]


def get_color(method: str) -> str:
    return METHOD_COLOR.get(canon_method(method), "#7E8C9A")


def get_marker(method: str) -> str:
    return METHOD_MARKER.get(canon_method(method), "o")


def get_linestyle(method: str) -> str:
    return METHOD_LINESTYLE.get(canon_method(method), "-")


def add_bottom_panel_title(ax, title: str, y_offset: float = -0.22, fontsize: float = 9.3):
    """Place unified '(a) Descriptive title' centered cleanly below the panel."""
    ax.text(
        0.5, y_offset, title,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=fontsize, fontweight="normal", color="#111111",
    )


def save_supp_figure(fig, stem: str, dpi: int = 600, pad_inches: float = 0.06):
    """Export PNG (600 dpi), PDF (embedded TrueType), and SVG (editable text) using identical stem."""
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for out_dir, ext in ((PNG_DIR, "png"), (PDF_DIR, "pdf"), (SVG_DIR, "svg")):
        kw = {"bbox_inches": "tight", "pad_inches": pad_inches, "facecolor": "#FFFFFF"}
        if ext == "png":
            kw["dpi"] = dpi
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths
