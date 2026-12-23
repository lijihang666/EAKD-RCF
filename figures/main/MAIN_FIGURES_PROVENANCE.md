# Main Experimental Figures Provenance (Figs. 4–8)

This directory contains the **single authoritative set** of main experimental figures aligned with the revised *Scientific Reports* submission:

- **Figs. 4, 5, 7, 8**: Author-finalized Times New Roman vector SVGs (`.svg` archived verbatim; `.pdf` and 600-DPI `.png` rendered directly from the verbatim SVGs). All underlying numerical values originate strictly from `figures/source_data/Fig04*`–`Fig08*`. Because final typography and label placement were polished manually in SVG, running `figures/scripts/generate_main_figures.py` reproduces the identical scientific data in a programmatic base layout rather than byte-identical manual SVG coordinates.
- **Fig. 6 (`Fig06_entropy_and_teacher_reliability`)**: Programmatically generated directly in Times New Roman from `Fig06a_five_entropy_bins.csv` (n = 108,130 OOF records) and `Fig06b_real_oof_scatter_subsample_seed2026.csv` (exact subsample n = 4,000: 3,637 correct predictions, 363 incorrect predictions; 139 confident errors in H in [0, 0.2)).

> **Safe Reproduction Rule**: Running `python figures/scripts/generate_main_figures.py` writes to `_repro_figures/main/` by default and will **never** overwrite the authoritative files in `figures/main/`.
