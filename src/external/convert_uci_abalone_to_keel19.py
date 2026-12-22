"""Deterministic reconstruction of KEEL Abalone19 (4174 rows) from UCI Original Abalone (4177 rows, CC BY 4.0).

Source attribution:
- Original dataset: Nash, W., Sellers, T., Talbot, S., Cawthorn, A., & Ford, W. (1994).
  Abalone [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55C7W
  License: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Binary imbalanced benchmark definition (Rings==19 vs rest, 4174 rows):
  Alcala-Fdez, J. et al. (2011). KEEL Data-Mining Software Tool: Data Set Repository,
  Integration of Algorithms and Experimental Analysis Framework. J. Mult.-Valued Logic Soft Comput.

Verification note:
UCI abalone.data (4177 rows) contains 0 exact row duplicates and 0 feature-only duplicates.
KEEL abalone19.dat (4174 rows, SHA256 6aa5b1ffd05eb4c8c74bb07e6bab248cdb4fc327f5f62bb77339097e92bc76fa)
is an exact ordered subsequence of UCI abalone.data (SHA256 de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f)
obtained by removing 3 specific non-duplicate negative rows at 0-based UCI indices [716, 805, 4176]
(Rings = 8, 7, 12; all target = 0) and encoding target = int(Rings == 19).
Generic deduplication does NOT reproduce KEEL abalone19.
"""
import argparse
import hashlib
from pathlib import Path
import pandas as pd

UCI_COLS = [
    "Sex", "Length", "Diameter", "Height",
    "Whole_weight", "Shucked_weight", "Viscera_weight", "Shell_weight", "Rings"
]
KEEL_DROPPED_UCI_0BASED_INDICES = [716, 805, 4176]
EXPECTED_UCI_SHA256 = "de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def convert(uci_data_path: Path, out_csv_path: Path) -> pd.DataFrame:
    actual_sha = sha256_file(uci_data_path)
    if actual_sha != EXPECTED_UCI_SHA256:
        raise ValueError(f"Unexpected UCI abalone.data SHA256: {actual_sha} != {EXPECTED_UCI_SHA256}")
    df = pd.read_csv(uci_data_path, header=None, names=UCI_COLS)
    assert len(df) == 4177, f"Expected 4177 UCI rows, got {len(df)}"
    # Verify exact rows being dropped are all negative (Rings != 19)
    dropped = df.iloc[KEEL_DROPPED_UCI_0BASED_INDICES]
    assert (dropped["Rings"] != 19).all()
    df_keel = df.drop(index=KEEL_DROPPED_UCI_0BASED_INDICES).reset_index(drop=True)
    df_keel["Sex"] = df_keel["Sex"].astype(str).str.strip()
    df_keel["target"] = (df_keel["Rings"] == 19).astype(int)
    df_keel = df_keel.drop(columns=["Rings"])
    assert len(df_keel) == 4174
    assert int(df_keel["target"].sum()) == 32
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_keel.to_csv(out_csv_path, index=False)
    return df_keel


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--uci", required=True, help="Path to UCI abalone.data")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--verify-keel-csv", default="", help="Optional KEEL normalized CSV to verify exact equivalence")
    args = ap.parse_args()
    df_out = convert(Path(args.uci), Path(args.out))
    if args.verify_keel_csv:
        df_ref = pd.read_csv(args.verify_keel_csv, float_precision="round_trip")
        assert list(df_out.columns) == list(df_ref.columns)
        assert len(df_out) == len(df_ref)
        assert (df_out["Sex"].to_numpy() == df_ref["Sex"].to_numpy()).all()
        assert (df_out["target"].to_numpy() == df_ref["target"].to_numpy()).all()
        import numpy as np
        assert np.allclose(
            df_out.iloc[:, 1:-1].to_numpy(dtype=float),
            df_ref.iloc[:, 1:-1].to_numpy(dtype=float),
            rtol=0, atol=0
        )
        print("EXACT_EQUIVALENCE_VERIFIED: 4174 rows, 8 features, 32 positives, 0 diff")
    else:
        print(f"Wrote {len(df_out)} rows to {args.out}")
