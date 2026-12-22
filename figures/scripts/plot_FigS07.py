# -*- coding: utf-8 -*-
"""Standalone wrapper for FigS07 (R1.5.6.2)."""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(HERE / "generate_supp_figures.py"), "--only", "FigS07"] + sys.argv[1:]))
