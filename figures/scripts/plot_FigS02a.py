# -*- coding: utf-8 -*-
"""Standalone wrapper for FigS02a (R1.5.6.2)."""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(HERE / "generate_supp_figures.py"), "--only", "FigS02a"] + sys.argv[1:]))
