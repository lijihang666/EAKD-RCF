# -*- coding: utf-8 -*-
"""Official dataset download, conversion (UCI -> Abalone19_KEEL), and SHA-256 verification."""
import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_core_hashes(data_dir: Path) -> dict:
    ih = pd.read_csv(REPO_ROOT / "configs" / "input_hashes.csv")
    status = {}
    for _, r in ih.iterrows():
        ds = str(r.get("dataset", r.iloc[0]))
        expected = str(r.get("sha256", r.iloc[-1]))
        fname = str(r.get("file", r.get("filename", ds + ".csv")))
        cand = data_dir / Path(fname).name
        if not cand.exists():
            matches = list(data_dir.glob(f"*{ds}*"))
            cand = matches[0] if matches else cand
        if cand.exists():
            got = sha256_file(cand)
            status[ds] = {"exists": True, "match": (got == expected), "sha256": got}
        else:
            status[ds] = {"exists": False, "match": False, "sha256": None}
    return status


def download_external(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Mammography_OpenML (OpenML d/310) via sklearn.datasets.fetch_openml
    from sklearn.datasets import fetch_openml
    ds_mam = fetch_openml(data_id=310, as_frame=True)
    df_mam = ds_mam.frame.copy()
    df_mam.to_csv(out_dir / "Mammography_OpenML.csv", index=False)
    print(f"Downloaded Mammography_OpenML: shape={df_mam.shape}")

    # 2. UCI Abalone (CC BY 4.0, DOI: 10.24432/C55C7W)
    uci_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
    uci_dst = out_dir / "abalone.data"
    urllib.request.urlretrieve(uci_url, uci_dst)
    print(f"Downloaded UCI Abalone: sha256={sha256_file(uci_dst)}")

    # Reconstruct exact KEEL Abalone19 (4,174 rows; drops 0-based UCI indices [716, 805, 4176])
    cols = ["Sex", "Length", "Diameter", "Height", "Whole_weight", "Shucked_weight", "Viscera_weight", "Shell_weight", "Rings"]
    df_uci = pd.read_csv(uci_dst, header=None, names=cols)
    df_keel = df_uci.drop(index=[716, 805, 4176]).reset_index(drop=True)
    df_keel["target"] = (df_keel["Rings"] == 19).astype(int)
    df_keel.drop(columns=["Rings"]).to_csv(out_dir / "Abalone19_KEEL_from_UCI.csv", index=False)
    print(f"Reconstructed Abalone19_KEEL from UCI CC BY 4.0: shape={df_keel.shape}, pos={int(df_keel['target'].sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--verify-core", action="store_true")
    ap.add_argument("--download-external", action="store_true")
    args = ap.parse_args()
    if args.verify_core:
        st = verify_core_hashes(args.data_dir)
        for k, v in st.items():
            print(f"  {k:15s}: exists={v['exists']}, match={v['match']}")
    if args.download_external:
        download_external(args.data_dir / "external")
