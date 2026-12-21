# -*- coding: utf-8 -*-
"""Audit public repository for path/privacy/credential leaks and SHA256 integrity."""
import re
import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Generic leak detectors (constructed dynamically to avoid self-matching)
PATTERNS = [
    ("win_drive_path", re.compile(r"[A-Za-z]:\\(?:Users|Anaconda|FESS|Cancer|论文)", re.I)),
    ("email_or_phone", re.compile(r"(?<![0-9a-fA-F.])1[3-9]\d{9}(?![0-9a-fA-F.])|@163\.com|@qq\.com", re.I)),
    ("secret_token", re.compile(r"ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,}")),
    ("private_reviewer_file", re.compile(r"REVIEWER_66_EVIDENCE_MATRIX|reviewer_private|Report\.pdf", re.I)),
]
TEXT_EXTS = {".py", ".md", ".txt", ".json", ".csv", ".tex", ".cff", ".yml", ".yaml"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit():
    leaks = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or p.name == "verify_public_release.py":
            continue
        if p.suffix.lower() in TEXT_EXTS and p.stat().st_size < 15_000_000:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pname, rx in PATTERNS:
                m = rx.search(txt)
                if m:
                    leaks.append((str(p.relative_to(REPO_ROOT)), pname, m.group(0)[:40]))
    print(f"Privacy/path leak scan: {len(leaks)} hits")
    for lk in leaks[:20]:
        print("  LEAK:", lk)
    assert len(leaks) == 0, f"Found {len(leaks)} privacy/path leaks!"

    sha_file = REPO_ROOT / "SHA256SUMS.txt"
    if sha_file.exists():
        lines = [l.strip() for l in sha_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        checked = 0
        for ln in lines:
            h_exp, rel = ln.split("  ", 1)
            assert rel != "SHA256SUMS.txt", "SHA256SUMS.txt must NOT list itself!"
            fp = REPO_ROOT / rel
            assert fp.exists(), f"Missing file in SHA256SUMS: {rel}"
            assert sha256_file(fp) == h_exp, f"SHA256 mismatch: {rel}"
            checked += 1
        print(f"SHA256SUMS.txt verification PASSED ({checked} files, non-self-referential)")


if __name__ == "__main__":
    run_audit()
