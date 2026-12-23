# -*- coding: utf-8 -*-
"""Audit public repository for path/privacy/credential leaks, active numerical/figure consistency, Fig. S7b non-emptiness, and SHA256 integrity."""
import re
import hashlib
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
PATTERNS = [
    ("win_drive_path", re.compile(r"[A-Za-z]:[\\/](?:Users|Anaconda|FESS|Cancer|论文)", re.I)),
    ("email_or_phone", re.compile(r"(?<![0-9a-fA-F.])1[3-9]\d{9}(?![0-9a-fA-F.])|@163\.com|@qq\.com", re.I)),
    ("secret_token", re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,}")),
    ("private_reviewer_file", re.compile(
        r"REVIEWER_66_EVIDENCE_MATRIX|REVIEWER_EVIDENCE_UPDATE_66|REVIEWER_FINAL_CLOSURE_MATRIX|"
        r"reviewer_private|Report\.pdf|Response_to_Reviewers|Original_Reviewer1|Original_Reviewer2|Review_Report", re.I)),
]
ACTIVE_CONFLICT_PATTERNS = [
    ("old_pos_7875", re.compile(r"\b7,875\b")),
    ("old_neg_25920", re.compile(r"\b25,920\b")),
    ("old_110_fixed", re.compile(r"110,\s*fixed fusion")),
    ("old_fixed_t1", re.compile(r"Fixed T\s*=\s*1\.0\s*\(011\)")),
    ("old_fixed_lam050", re.compile(r"Fixed\s*(?:λ|\\lambda)\s*=\s*0\.50\s*\(101\)")),
    ("old_fig6b_4000_each", re.compile(r"Correct \(n=4,000 sub\.\)")),
]
TEXT_EXTS = {".py", ".md", ".txt", ".json", ".csv", ".tex", ".cff", ".yml", ".yaml", ".svg"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit():
    leaks, conflicts = [], []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or p.name == "verify_public_release.py":
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("_repro_") or rel.startswith("results/_repro_check"):
            continue
        if p.suffix.lower() in TEXT_EXTS and p.stat().st_size < 15_000_000:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pname, rx in PATTERNS:
                m = rx.search(txt)
                if m:
                    leaks.append((rel, pname, m.group(0)[:45]))
            if not rel.startswith((
                "historical_audit_superseded/",
                "results/r156_verified/R1561_NUMERICAL_CORRECTION_AUDIT",
                "results/r156_verified/EXP01_CONTROLLED_IR_CONFLICT_RESOLUTION",
            )):
                for cname, rx in ACTIVE_CONFLICT_PATTERNS:
                    m = rx.search(txt)
                    if m:
                        conflicts.append((rel, cname, m.group(0)))

    # Directory hygiene & asset completeness checks
    assert not (REPO_ROOT / "figures" / "main_nature_refined").exists(), "Duplicate active main_nature_refined directory found!"
    assert not (REPO_ROOT / "figures" / "main" / "author_final_svg").exists(), "Duplicate author_final_svg folder inside figures/main/!"
    pycaches = list(REPO_ROOT.rglob("__pycache__"))
    assert len(pycaches) == 0, f"Found __pycache__ dirs: {pycaches[:5]}"

    # Verify asset counts
    assert len(list((REPO_ROOT / "figures" / "framework").glob("Fig0[1-3]_*.svg"))) == 3
    assert len(list((REPO_ROOT / "figures" / "main").glob("Fig0[4-8]_*.svg"))) == 5
    assert len(list((REPO_ROOT / "figures" / "supplementary").glob("FigS*.png"))) == 19
    assert len(list((REPO_ROOT / "tables" / "main" / "csv").glob("Table*.csv"))) == 6
    assert len(list((REPO_ROOT / "tables" / "supplementary" / "csv").glob("Table_S*.csv"))) == 37

    # Verify Fig. S7b source CSV is non-empty (13 restored records)
    s7b = pd.read_csv(REPO_ROOT / "figures" / "source_data" / "FigS07b_gradients_by_entropy_interval.csv")
    assert len(s7b) == 13, f"FigS07b source CSV must have 13 rows, got {len(s7b)}"

    print(f"Privacy/path leak scan: {len(leaks)} hits | Active numerical/figure conflict scan: {len(conflicts)} hits")
    assert len(leaks) == 0, f"Found leaks: {leaks[:10]}"
    assert len(conflicts) == 0, f"Found active conflicts: {conflicts[:10]}"

    sha_file = REPO_ROOT / "SHA256SUMS.txt"
    if sha_file.exists():
        actual_paths = {p.relative_to(REPO_ROOT).as_posix() for p in REPO_ROOT.rglob("*") if p.is_file()}
        lines = [l.strip() for l in sha_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        checked = 0
        for ln in lines:
            h_exp, rel = ln.split("  ", 1)
            assert rel != "SHA256SUMS.txt", "SHA256SUMS.txt must NOT list itself!"
            assert rel in actual_paths, f"Missing or case-mismatched file in SHA256SUMS: {rel}"
            fp = REPO_ROOT / rel
            assert sha256_file(fp) == h_exp, f"SHA256 mismatch: {rel}"
            checked += 1
        print(f"SHA256SUMS.txt verification PASSED ({checked} files, non-self-referential)")


if __name__ == "__main__":
    run_audit()
