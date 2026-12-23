# -*- coding: utf-8 -*-
"""CLI entry point for regenerating all 19 verified Supplementary Figures (S1, S2a, S2b, S3-S18) into an independent output directory."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_r1563_supp_figures as G
if __name__ == "__main__":
    G.main(sys.argv[1:])
