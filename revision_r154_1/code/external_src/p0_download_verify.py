"""P0: Authoritative download, provenance verification, and profiling for Mammography_OpenML, Abalone19_KEEL, and UCI Abalone."""
import os
import re
import sys
import json
import gzip
import time
import shutil
import hashlib
import zipfile
import platform
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

BASE_DIR = Path(r"E:\Cancer-Net-SCa-DC-AC-main\EAKD-RCF-Revised-Final")
OUT_DIR = BASE_DIR / "R154_1_External_Validation"
DL_DIR = OUT_DIR / "data_downloads"
HIST_DATA_DIR = Path(r"E:\FESS-KD\FESS-KD\data")
R145_DIR = BASE_DIR / "R145_resume_E"
R153_DIR = BASE_DIR / "R153_Independent_Audit"

for sub in [
    "src", "data_downloads", "configs", "logs", "checkpoints",
    "mammography", "abalone19", "diagnostics", "cost_audit",
    "repro_clean", "reviewer_private", "figures", "packages", "reports"
]:
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, dest: Path = None, timeout: int = 60):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "EAKD-RCF-R154.1-Verification/1.0 (scientific reproducibility audit)"}
    )
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                final_url = resp.geturl()
                status = getattr(resp, "status", 200)
                if dest is not None:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                return dict(ok=True, status=status, final_url=final_url, bytes=len(data), data=data, error="")
        except Exception as e:
            last_err = str(e)
            time.sleep(2 * (attempt + 1))
    return dict(ok=False, status=None, final_url=url, bytes=0, data=b"", error=last_err)


def parse_arff_or_keel(text: str):
    attrs = []
    rows = []
    in_data = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        low = line.lower()
        if not in_data:
            if low.startswith("@attribute"):
                parts = line.split(None, 2)
                name = parts[1].strip("'\"")
                attrs.append((name, parts[2] if len(parts) > 2 else ""))
            elif low.startswith("@data"):
                in_data = True
        else:
            vals = [v.strip().strip("'\"") for v in line.split(",")]
            rows.append(vals)
    cols = [a[0] for a in attrs]
    df = pd.DataFrame(rows, columns=cols)
    return attrs, df


def profile_dataframe(name: str, df_feat: pd.DataFrame, y: np.ndarray, extra: dict) -> dict:
    n = len(y)
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    ir = float(max(n0, n1) / min(n0, n1)) if min(n0, n1) > 0 else np.nan
    missing_cells = int(df_feat.isna().sum().sum())
    grp = df_feat.groupby(list(df_feat.columns), dropna=False, sort=True)
    gids = grp.ngroup().to_numpy()
    n_groups = int(len(np.unique(gids)))
    grp_sizes = pd.Series(gids).value_counts()
    max_grp_size = int(grp_sizes.max())
    n_dup_rows = int(n - n_groups)
    n_multi_groups = int((grp_sizes > 1).sum())
    pos_groups = 0
    neg_groups = 0
    conflict_groups = 0
    conflict_rows = 0
    max_pos_group_size = 0
    for gid, idxs in pd.Series(np.arange(n)).groupby(gids):
        ys = y[idxs.to_numpy()]
        has1 = (ys == 1).any()
        has0 = (ys == 0).any()
        if has1:
            pos_groups += 1
            if len(ys) > max_pos_group_size:
                max_pos_group_size = len(ys)
        if has0:
            neg_groups += 1
        if has0 and has1:
            conflict_groups += 1
            conflict_rows += len(ys)
    row = dict(
        dataset=name,
        n_samples=n,
        n_features=df_feat.shape[1],
        n_neg_0=n0,
        n_pos_1=n1,
        imbalance_ratio=ir,
        missing_cells=missing_cells,
        n_unique_feature_groups=n_groups,
        n_duplicate_feature_rows=n_dup_rows,
        n_non_singleton_groups=n_multi_groups,
        max_group_size=max_grp_size,
        n_groups_with_pos=pos_groups,
        n_groups_with_neg=neg_groups,
        max_pos_group_size=max_pos_group_size,
        n_conflicting_label_groups=conflict_groups,
        n_rows_in_conflicting_groups=conflict_rows,
    )
    row.update(extra)
    return row


def main():
    ts_utc = datetime.now(timezone.utc).isoformat()
    manifest_rows = []
    profile_rows = []
    prov_notes = {}

    # 1. Mammography_OpenML (OpenML ID 310)
    print("=== [P0.1] Mammography_OpenML (OpenML d/310) ===", flush=True)
    mam_dir = DL_DIR / "Mammography_OpenML310"
    mam_dir.mkdir(parents=True, exist_ok=True)
    meta_url = "https://www.openml.org/api/v1/json/data/310"
    meta_path = mam_dir / "openml_310_metadata.json"
    r_meta = http_get(meta_url, meta_path)
    mam_meta = {}
    mam_arff_url = ""
    mam_md5_expected = ""
    mam_license = ""
    mam_version = ""
    if r_meta["ok"]:
        mam_meta = json.loads(r_meta["data"].decode("utf-8", errors="replace")).get("data_set_description", {})
        mam_arff_url = mam_meta.get("url", "")
        mam_md5_expected = mam_meta.get("md5_checksum", "")
        mam_license = mam_meta.get("licence", "")
        mam_version = str(mam_meta.get("version", ""))
        manifest_rows.append(dict(
            dataset="Mammography_OpenML", artifact="openml_metadata_json",
            requested_url=meta_url, final_url=r_meta["final_url"],
            download_utc=ts_utc, status="DOWNLOADED", http_status=r_meta["status"],
            version=mam_version, license_declared=mam_license,
            local_path=str(meta_path), size_bytes=meta_path.stat().st_size,
            sha256=sha256_file(meta_path), md5=md5_file(meta_path),
            expected_md5=mam_md5_expected, notes="Official OpenML v1 JSON metadata API"
        ))
        print(f"  Metadata OK: version={mam_version}, licence={mam_license}, url={mam_arff_url}, md5={mam_md5_expected}", flush=True)
    else:
        print(f"  Metadata FAILED: {r_meta['error']}", flush=True)
        manifest_rows.append(dict(
            dataset="Mammography_OpenML", artifact="openml_metadata_json",
            requested_url=meta_url, final_url=meta_url,
            download_utc=ts_utc, status="FAILED", http_status=r_meta["status"],
            version="", license_declared="", local_path="", size_bytes=0,
            sha256="", md5="", expected_md5="", notes=r_meta["error"]
        ))

    mam_arff_path = mam_dir / "mammography_fresh.arff"
    r_arff = http_get(mam_arff_url, mam_arff_path) if mam_arff_url else dict(ok=False, status=None, final_url="", error="No URL")
    if r_arff["ok"]:
        arff_sha = sha256_file(mam_arff_path)
        arff_md5 = md5_file(mam_arff_path)
        md5_ok = (arff_md5.lower() == mam_md5_expected.lower()) if mam_md5_expected else False
        manifest_rows.append(dict(
            dataset="Mammography_OpenML", artifact="raw_arff",
            requested_url=mam_arff_url, final_url=r_arff["final_url"],
            download_utc=ts_utc, status="DOWNLOADED", http_status=r_arff["status"],
            version=mam_version, license_declared=mam_license,
            local_path=str(mam_arff_path), size_bytes=mam_arff_path.stat().st_size,
            sha256=arff_sha, md5=arff_md5, expected_md5=mam_md5_expected,
            notes=f"MD5_MATCH={md5_ok}"
        ))
        print(f"  ARFF OK: {mam_arff_path.stat().st_size} bytes, sha256={arff_sha}, md5_match={md5_ok}", flush=True)
    else:
        print(f"  ARFF FAILED: {r_arff['error']}", flush=True)
        # Fallback try sklearn fetch_openml
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=310, as_frame=True, parser="auto")
        df_sk = bunch.frame.copy()
        df_sk.to_csv(mam_dir / "mammography_sklearn_fallback.csv", index=False)
        manifest_rows.append(dict(
            dataset="Mammography_OpenML", artifact="raw_arff",
            requested_url=mam_arff_url, final_url=mam_arff_url,
            download_utc=ts_utc, status="FALLBACK_SKLEARN", http_status=None,
            version=mam_version, license_declared=mam_license,
            local_path=str(mam_dir / "mammography_sklearn_fallback.csv"),
            size_bytes=(mam_dir / "mammography_sklearn_fallback.csv").stat().st_size,
            sha256=sha256_file(mam_dir / "mammography_sklearn_fallback.csv"),
            md5=md5_file(mam_dir / "mammography_sklearn_fallback.csv"),
            expected_md5=mam_md5_expected, notes=f"Direct ARFF failed ({r_arff['error']}); fetched via sklearn"
        ))

    # Parse freshly downloaded ARFF & convert to normalized CSV
    attrs_m, df_m_raw = parse_arff_or_keel(mam_arff_path.read_text(encoding="utf-8", errors="replace"))
    feat_cols_m = [c for c in df_m_raw.columns[:-1]]
    label_col_m = df_m_raw.columns[-1]
    df_m_norm = pd.DataFrame()
    for c in feat_cols_m:
        df_m_norm[c] = pd.to_numeric(df_m_raw[c], errors="raise")
    raw_labels_m = df_m_raw[label_col_m].astype(str).str.strip()
    assert set(raw_labels_m.unique()) == {"-1", "1"}, f"Unexpected mammography labels: {raw_labels_m.unique()}"
    df_m_norm["target"] = (raw_labels_m == "1").astype(int)
    mam_norm_path = mam_dir / "mammography_openml_310_fresh.csv"
    df_m_norm.to_csv(mam_norm_path, index=False)

    # Compare with historical local cache
    hist_mam_raw = HIST_DATA_DIR / "_sources" / "Mammography_OpenML310" / "mammography.arff"
    hist_mam_csv = HIST_DATA_DIR / "mammography_openml_310.csv"
    mam_raw_same = (sha256_file(mam_arff_path) == sha256_file(hist_mam_raw)) if hist_mam_raw.exists() else False
    df_m_hist = pd.read_csv(hist_mam_csv, float_precision="round_trip")
    mam_csv_byte_same = (sha256_file(mam_norm_path) == sha256_file(hist_mam_csv))
    mam_csv_val_same = (
        list(df_m_norm.columns) == list(df_m_hist.columns)
        and len(df_m_norm) == len(df_m_hist)
        and np.array_equal(df_m_norm["target"].to_numpy(), df_m_hist["target"].to_numpy())
        and np.allclose(df_m_norm[feat_cols_m].to_numpy(), df_m_hist[feat_cols_m].to_numpy(), rtol=0, atol=0)
    )
    print(f"  Mammography comparison vs historical: raw_sha_same={mam_raw_same}, csv_val_exact_same={mam_csv_val_same}, csv_byte_same={mam_csv_byte_same}", flush=True)

    # Also cross-check via sklearn fetch_openml(data_id=310, as_frame=True)
    sk_mam_check = "not_run"
    try:
        from sklearn.datasets import fetch_openml
        sk_b = fetch_openml(data_id=310, as_frame=True, parser="auto")
        sk_df = sk_b.frame.copy()
        sk_y = (sk_df.iloc[:, -1].astype(str).str.strip() == "1").astype(int).to_numpy()
        sk_X = sk_df.iloc[:, :-1].astype(float).to_numpy()
        sk_same = (
            sk_X.shape == df_m_norm[feat_cols_m].shape
            and np.array_equal(sk_y, df_m_norm["target"].to_numpy())
            and np.allclose(sk_X, df_m_norm[feat_cols_m].to_numpy(), rtol=0, atol=0)
        )
        sk_mam_check = f"EXACT_MATCH={sk_same}"
    except Exception as e:
        sk_mam_check = f"ERROR:{e}"
    print(f"  sklearn.fetch_openml(310) cross-check: {sk_mam_check}", flush=True)

    manifest_rows.append(dict(
        dataset="Mammography_OpenML", artifact="normalized_csv",
        requested_url=mam_arff_url, final_url=r_arff.get("final_url", ""),
        download_utc=ts_utc, status="VERIFIED", http_status=200,
        version=mam_version, license_declared=mam_license,
        local_path=str(mam_norm_path), size_bytes=mam_norm_path.stat().st_size,
        sha256=sha256_file(mam_norm_path), md5=md5_file(mam_norm_path),
        expected_md5="", notes=f"hist_raw_sha_same={mam_raw_same};hist_csv_val_same={mam_csv_val_same};hist_csv_sha_same={mam_csv_byte_same};sklearn={sk_mam_check}"
    ))
    profile_rows.append(profile_dataframe(
        "Mammography_OpenML",
        df_m_norm[feat_cols_m],
        df_m_norm["target"].to_numpy(),
        dict(
            source_url="https://www.openml.org/d/310",
            label_mapping="class '1' -> 1 (calcification/positive), '-1' -> 0 (negative)",
            raw_sha256=sha256_file(mam_arff_path),
            normalized_sha256=sha256_file(mam_norm_path),
            hist_normalized_sha256=sha256_file(hist_mam_csv),
            matches_historical_values=mam_csv_val_same,
            license_declared=mam_license or "Not explicitly stated on OpenML metadata (declared='Public')",
            redistribution_status="DO_NOT_REDISTRIBUTE_RAW_WITHOUT_EXPLICIT_LICENSE; publish download script & provenance",
        )
    ))
    prov_notes["mammography"] = dict(
        meta=mam_meta, raw_sha_same=mam_raw_same, csv_val_same=mam_csv_val_same,
        csv_byte_same=mam_csv_byte_same, sk_check=sk_mam_check
    )

    # 2. Abalone19_KEEL (KEEL cod=115)
    print("\n=== [P0.2a] Abalone19_KEEL (KEEL cod=115) ===", flush=True)
    ab_dir = DL_DIR / "Abalone19_KEEL115"
    ab_dir.mkdir(parents=True, exist_ok=True)
    keel_page_url = "https://sci2s.ugr.es/keel/dataset.php?cod=115"
    keel_html_path = ab_dir / "keel_cod115.html"
    r_keel_pg = http_get(keel_page_url, keel_html_path)
    keel_links = []
    if r_keel_pg["ok"]:
        html_txt = r_keel_pg["data"].decode("utf-8", errors="replace")
        keel_links = sorted(set(re.findall(r'href=["\']([^"\']*abalone19[^"\']*\.zip)["\']', html_txt, flags=re.I)))
        print(f"  KEEL page OK ({len(html_txt)} chars), zip links found: {keel_links}", flush=True)
        manifest_rows.append(dict(
            dataset="Abalone19_KEEL", artifact="keel_dataset_page_html",
            requested_url=keel_page_url, final_url=r_keel_pg["final_url"],
            download_utc=ts_utc, status="DOWNLOADED", http_status=r_keel_pg["status"],
            version="cod=115", license_declared="KEEL research benchmark (derived from UCI Abalone CC BY 4.0)",
            local_path=str(keel_html_path), size_bytes=keel_html_path.stat().st_size,
            sha256=sha256_file(keel_html_path), md5=md5_file(keel_html_path),
            expected_md5="", notes=f"zip_links={keel_links}"
        ))
    else:
        print(f"  KEEL page FAILED: {r_keel_pg['error']}", flush=True)

    # Download full dataset zip and 5-fold zip from KEEL
    def resolve_keel_url(href):
        if href.startswith("http"):
            return href
        return "https://sci2s.ugr.es/keel/" + href.lstrip("/")

    keel_full_zip_url = ""
    keel_5f_zip_url = ""
    for lk in keel_links:
        low = lk.lower()
        if "abalone19.zip" in low and "fold" not in low:
            keel_full_zip_url = resolve_keel_url(lk)
        elif "5-fold" in low or "5fold" in low:
            keel_5f_zip_url = resolve_keel_url(lk)
    if not keel_full_zip_url:
        keel_full_zip_url = "https://sci2s.ugr.es/keel/dataset/data/imbalanced/abalone19.zip"
    if not keel_5f_zip_url:
        keel_5f_zip_url = "https://sci2s.ugr.es/keel/dataset/data/imbalanced/abalone19-5-fold.zip"

    keel_full_zip = ab_dir / "abalone19.zip"
    r_kf = http_get(keel_full_zip_url, keel_full_zip)
    keel_dat_path = ab_dir / "abalone19_fresh.dat"
    if r_kf["ok"]:
        with zipfile.ZipFile(keel_full_zip, "r") as zf:
            names_in_zip = zf.namelist()
            dat_member = [n for n in names_in_zip if n.lower().endswith(".dat")][0]
            keel_dat_path.write_bytes(zf.read(dat_member))
        manifest_rows.append(dict(
            dataset="Abalone19_KEEL", artifact="raw_zip",
            requested_url=keel_full_zip_url, final_url=r_kf["final_url"],
            download_utc=ts_utc, status="DOWNLOADED", http_status=r_kf["status"],
            version="complete", license_declared="KEEL benchmark (citation requested; UCI base CC BY 4.0)",
            local_path=str(keel_full_zip), size_bytes=keel_full_zip.stat().st_size,
            sha256=sha256_file(keel_full_zip), md5=md5_file(keel_full_zip),
            expected_md5="", notes=f"extracted={dat_member}"
        ))
        manifest_rows.append(dict(
            dataset="Abalone19_KEEL", artifact="raw_dat",
            requested_url=keel_full_zip_url, final_url=r_kf["final_url"],
            download_utc=ts_utc, status="EXTRACTED", http_status=r_kf["status"],
            version="complete", license_declared="KEEL benchmark (citation requested; UCI base CC BY 4.0)",
            local_path=str(keel_dat_path), size_bytes=keel_dat_path.stat().st_size,
            sha256=sha256_file(keel_dat_path), md5=md5_file(keel_dat_path),
            expected_md5="", notes=f"member={dat_member}"
        ))
        print(f"  KEEL full ZIP OK: dat sha256={sha256_file(keel_dat_path)}", flush=True)
    else:
        print(f"  KEEL full ZIP FAILED: {r_kf['error']}", flush=True)

    keel_5f_zip = ab_dir / "abalone19-5-fold.zip"
    r_k5 = http_get(keel_5f_zip_url, keel_5f_zip)
    keel_5f_members = []
    if r_k5["ok"]:
        with zipfile.ZipFile(keel_5f_zip, "r") as zf:
            keel_5f_members = zf.namelist()
            zf.extractall(ab_dir / "keel_5fold_ref")
        manifest_rows.append(dict(
            dataset="Abalone19_KEEL", artifact="official_5fold_reference_zip",
            requested_url=keel_5f_zip_url, final_url=r_k5["final_url"],
            download_utc=ts_utc, status="DOWNLOADED", http_status=r_k5["status"],
            version="5-fold", license_declared="KEEL benchmark (reference partition)",
            local_path=str(keel_5f_zip), size_bytes=keel_5f_zip.stat().st_size,
            sha256=sha256_file(keel_5f_zip), md5=md5_file(keel_5f_zip),
            expected_md5="", notes=f"files={len(keel_5f_members)}"
        ))
        print(f"  KEEL 5-fold ZIP OK: {len(keel_5f_members)} files", flush=True)
    else:
        print(f"  KEEL 5-fold ZIP FAILED: {r_k5['error']}", flush=True)

    # Parse KEEL .dat and compare with historical local cache
    attrs_a, df_a_raw = parse_arff_or_keel(keel_dat_path.read_text(encoding="utf-8", errors="replace"))
    feat_cols_a = list(df_a_raw.columns[:-1])
    label_col_a = df_a_raw.columns[-1]
    df_a_norm = pd.DataFrame()
    df_a_norm[feat_cols_a[0]] = df_a_raw[feat_cols_a[0]].astype(str).str.strip()
    for c in feat_cols_a[1:]:
        df_a_norm[c] = pd.to_numeric(df_a_raw[c], errors="raise")
    raw_labels_a = df_a_raw[label_col_a].astype(str).str.strip().str.lower()
    assert set(raw_labels_a.unique()) == {"negative", "positive"}, f"Unexpected KEEL labels: {raw_labels_a.unique()}"
    df_a_norm["target"] = (raw_labels_a == "positive").astype(int)
    ab_norm_path = ab_dir / "abalone19_keel_115_fresh.csv"
    df_a_norm.to_csv(ab_norm_path, index=False)

    hist_ab_dat = HIST_DATA_DIR / "_sources" / "Abalone19_KEEL115" / "abalone19.dat"
    hist_ab_csv = HIST_DATA_DIR / "abalone19_keel_115.csv"
    ab_raw_same = (sha256_file(keel_dat_path) == sha256_file(hist_ab_dat)) if hist_ab_dat.exists() else False
    df_a_hist = pd.read_csv(hist_ab_csv, float_precision="round_trip")
    ab_csv_byte_same = (sha256_file(ab_norm_path) == sha256_file(hist_ab_csv))
    ab_csv_val_same = (
        list(df_a_norm.columns) == list(df_a_hist.columns)
        and len(df_a_norm) == len(df_a_hist)
        and np.array_equal(df_a_norm[feat_cols_a[0]].to_numpy(), df_a_hist[feat_cols_a[0]].to_numpy())
        and np.array_equal(df_a_norm["target"].to_numpy(), df_a_hist["target"].to_numpy())
        and np.allclose(df_a_norm[feat_cols_a[1:]].to_numpy(), df_a_hist[feat_cols_a[1:]].to_numpy(), rtol=0, atol=0)
    )
    print(f"  Abalone19_KEEL vs historical: raw_sha_same={ab_raw_same}, csv_val_exact_same={ab_csv_val_same}, csv_byte_same={ab_csv_byte_same}", flush=True)

    manifest_rows.append(dict(
        dataset="Abalone19_KEEL", artifact="normalized_csv",
        requested_url=keel_full_zip_url, final_url=r_kf.get("final_url", ""),
        download_utc=ts_utc, status="VERIFIED", http_status=200,
        version="complete", license_declared="KEEL research benchmark; UCI underlying CC BY 4.0",
        local_path=str(ab_norm_path), size_bytes=ab_norm_path.stat().st_size,
        sha256=sha256_file(ab_norm_path), md5=md5_file(ab_norm_path),
        expected_md5="", notes=f"hist_raw_sha_same={ab_raw_same};hist_csv_val_same={ab_csv_val_same};hist_csv_sha_same={ab_csv_byte_same}"
    ))
    profile_rows.append(profile_dataframe(
        "Abalone19_KEEL",
        df_a_norm[feat_cols_a],
        df_a_norm["target"].to_numpy(),
        dict(
            source_url=keel_page_url,
            label_mapping="KEEL 'positive' (Rings==19) -> 1, 'negative' (Rings!=19) -> 0",
            raw_sha256=sha256_file(keel_dat_path),
            normalized_sha256=sha256_file(ab_norm_path),
            hist_normalized_sha256=sha256_file(hist_ab_csv),
            matches_historical_values=ab_csv_val_same,
            license_declared="KEEL research benchmark (Alcala-Fdez et al. 2011); derived from UCI Abalone (CC BY 4.0)",
            redistribution_status="Publish UCI CC BY 4.0 conversion script + attribution; do not upload KEEL raw file directly",
        )
    ))

    # 3. UCI Original Abalone (ID 1, DOI 10.24432/C55C7W, CC BY 4.0)
    print("\n=== [P0.2b] UCI Original Abalone (ID 1, CC BY 4.0) ===", flush=True)
    uci_dir = DL_DIR / "UCI_Abalone_1"
    uci_dir.mkdir(parents=True, exist_ok=True)
    uci_page_url = "https://archive.ics.uci.edu/dataset/1/abalone"
    uci_api_url = "https://archive.ics.uci.edu/api/dataset?id=1"
    uci_zip_url = "https://archive.ics.uci.edu/static/public/1/abalone.zip"
    r_uci_api = http_get(uci_api_url, uci_dir / "uci_abalone_api.json")
    uci_license_str = ""
    uci_doi = ""
    if r_uci_api["ok"]:
        api_obj = json.loads(r_uci_api["data"].decode("utf-8", errors="replace"))
        dobj = api_obj.get("data", api_obj)
        uci_license_str = str(dobj.get("license", dobj.get("licence", "")))
        uci_doi = str(dobj.get("doi", ""))
        print(f"  UCI API OK: doi={uci_doi}, license={uci_license_str}", flush=True)
        manifest_rows.append(dict(
            dataset="UCI_Abalone", artifact="uci_metadata_json",
            requested_url=uci_api_url, final_url=r_uci_api["final_url"],
            download_utc=ts_utc, status="DOWNLOADED", http_status=r_uci_api["status"],
            version="UCI id=1", license_declared=uci_license_str,
            local_path=str(uci_dir / "uci_abalone_api.json"),
            size_bytes=(uci_dir / "uci_abalone_api.json").stat().st_size,
            sha256=sha256_file(uci_dir / "uci_abalone_api.json"),
            md5=md5_file(uci_dir / "uci_abalone_api.json"),
            expected_md5="", notes=f"doi={uci_doi}"
        ))
    else:
        print(f"  UCI API failed ({r_uci_api['error']}), checking web page", flush=True)

    r_uci_pg = http_get(uci_page_url, uci_dir / "uci_abalone_page.html")
    if r_uci_pg["ok"]:
        pg_txt = r_uci_pg["data"].decode("utf-8", errors="replace")
        has_ccby4 = ("CC BY 4.0" in pg_txt) or ("creativecommons.org/licenses/by/4.0" in pg_txt.lower())
        has_doi = "10.24432/C55C7W" in pg_txt
        if not uci_license_str and has_ccby4:
            uci_license_str = "CC BY 4.0"
        if not uci_doi and has_doi:
            uci_doi = "10.24432/C55C7W"
        print(f"  UCI HTML OK: has_ccby4={has_ccby4}, has_doi={has_doi}", flush=True)
        manifest_rows.append(dict(
            dataset="UCI_Abalone", artifact="uci_page_html",
            requested_url=uci_page_url, final_url=r_uci_pg["final_url"],
            download_utc=ts_utc, status="DOWNLOADED", http_status=r_uci_pg["status"],
            version="UCI id=1", license_declared=uci_license_str,
            local_path=str(uci_dir / "uci_abalone_page.html"),
            size_bytes=(uci_dir / "uci_abalone_page.html").stat().st_size,
            sha256=sha256_file(uci_dir / "uci_abalone_page.html"),
            md5=md5_file(uci_dir / "uci_abalone_page.html"),
            expected_md5="", notes=f"has_ccby4={has_ccby4};has_doi={has_doi}"
        ))

    uci_zip_path = uci_dir / "abalone.zip"
    r_uci_zip = http_get(uci_zip_url, uci_zip_path)
    uci_data_path = uci_dir / "abalone.data"
    uci_names_path = uci_dir / "abalone.names"
    if r_uci_zip["ok"]:
        with zipfile.ZipFile(uci_zip_path, "r") as zf:
            zf.extractall(uci_dir)
            zmembers = zf.namelist()
        manifest_rows.append(dict(
            dataset="UCI_Abalone", artifact="raw_zip",
            requested_url=uci_zip_url, final_url=r_uci_zip["final_url"],
            download_utc=ts_utc, status="DOWNLOADED", http_status=r_uci_zip["status"],
            version="UCI id=1", license_declared=uci_license_str,
            local_path=str(uci_zip_path), size_bytes=uci_zip_path.stat().st_size,
            sha256=sha256_file(uci_zip_path), md5=md5_file(uci_zip_path),
            expected_md5="", notes=f"members={zmembers}"
        ))
        manifest_rows.append(dict(
            dataset="UCI_Abalone", artifact="raw_data",
            requested_url=uci_zip_url, final_url=r_uci_zip["final_url"],
            download_utc=ts_utc, status="EXTRACTED", http_status=r_uci_zip["status"],
            version="UCI id=1", license_declared=uci_license_str,
            local_path=str(uci_data_path), size_bytes=uci_data_path.stat().st_size,
            sha256=sha256_file(uci_data_path), md5=md5_file(uci_data_path),
            expected_md5="", notes="Original 4177-row UCI abalone.data"
        ))
        print(f"  UCI ZIP OK: members={zmembers}, data sha256={sha256_file(uci_data_path)}", flush=True)
    else:
        print(f"  UCI ZIP FAILED: {r_uci_zip['error']}", flush=True)

    # Exact multiset & row-by-row comparison between UCI 4177 and KEEL 4174
    uci_cols = ["Sex", "Length", "Diameter", "Height", "Whole_weight", "Shucked_weight", "Viscera_weight", "Shell_weight", "Rings"]
    df_uci = pd.read_csv(uci_data_path, header=None, names=uci_cols)
    df_uci["Sex"] = df_uci["Sex"].astype(str).str.strip()
    df_uci["target"] = (df_uci["Rings"] == 19).astype(int)
    print(f"  UCI rows={len(df_uci)}, Rings==19 count={df_uci['target'].sum()}", flush=True)

    # Check exact tuple multiset using canonical rounded numeric strings matching KEEL precision
    def row_key(df_in, cols):
        keys = []
        for row in df_in[cols].itertuples(index=False, name=None):
            k = (str(row[0]).strip(),) + tuple(round(float(x), 6) for x in row[1:-1]) + (int(row[-1]),)
            keys.append(k)
        return keys

    # Align column names between KEEL and UCI
    print(f"  KEEL columns: {list(df_a_norm.columns)}", flush=True)
    keel_keys = row_key(df_a_norm, list(df_a_norm.columns))
    uci_keys = row_key(df_uci, uci_cols[:-1] + ["target"])
    c_keel = Counter(keel_keys)
    c_uci = Counter(uci_keys)
    diff_uci_minus_keel = c_uci - c_keel
    diff_keel_minus_uci = c_keel - c_uci
    print(f"  UCI - KEEL multiset diff count: {sum(diff_uci_minus_keel.values())}", flush=True)
    print(f"  KEEL - UCI multiset diff count: {sum(diff_keel_minus_uci.values())}", flush=True)

    # Inspect the exact 3 rows removed from UCI to form KEEL!
    removed_details = []
    uci_index_map = {}
    for idx, k in enumerate(uci_keys):
        uci_index_map.setdefault(k, []).append(idx)
    for k, cnt in diff_uci_minus_keel.items():
        idxs = uci_index_map[k]
        rings_vals = [int(df_uci.loc[i, "Rings"]) for i in idxs]
        removed_details.append(dict(key=k, count_removed=cnt, uci_row_indices=idxs, rings_in_uci=rings_vals, uci_count=c_uci[k], keel_count=c_keel[k]))
        print(f"    Removed from UCI: count={cnt}, uci_indices={idxs}, rings={rings_vals}, sex={k[0]}, features={k[1:-1]}, target={k[-1]}", flush=True)

    # Also check feature-only duplicates in UCI and KEEL!
    uci_feat_keys = [k[:-1] for k in uci_keys]
    keel_feat_keys = [k[:-1] for k in keel_keys]
    uci_feat_dup_groups = {k: v for k, v in Counter(uci_feat_keys).items() if v > 1}
    keel_feat_dup_groups = {k: v for k, v in Counter(keel_feat_keys).items() if v > 1}
    print(f"  UCI exact (features+target) duplicates: {len(uci_keys) - len(set(uci_keys))}", flush=True)
    print(f"  UCI exact (features+Rings) duplicates: {len(df_uci) - len(df_uci.drop_duplicates())}", flush=True)
    print(f"  UCI feature-only duplicate groups: {len(uci_feat_dup_groups)}", flush=True)
    print(f"  KEEL feature-only duplicate groups: {len(keel_feat_dup_groups)}", flush=True)

    # Check if KEEL order matches UCI order after dropping those 3 specific rows!
    # Find subsequence alignment
    uci_sub_indices = []
    p_u = 0
    matched_in_order = True
    for k_row in keel_keys:
        while p_u < len(uci_keys) and uci_keys[p_u] != k_row:
            p_u += 1
        if p_u >= len(uci_keys):
            matched_in_order = False
            break
        uci_sub_indices.append(p_u)
        p_u += 1
    dropped_in_order_indices = sorted(set(range(len(uci_keys))) - set(uci_sub_indices)) if matched_in_order else []
    print(f"  KEEL is exact ordered subsequence of UCI: {matched_in_order}, dropped UCI 0-based indices={dropped_in_order_indices}", flush=True)
    if matched_in_order:
        for di in dropped_in_order_indices:
            print(f"    Dropped UCI row {di}: {df_uci.iloc[di].to_dict()}", flush=True)

    # Check whether dropping specific Rings or exact duplicates produces KEEL
    # Check Rings distribution of dropped rows!
    dropped_rings = [int(df_uci.loc[di, "Rings"]) for di in dropped_in_order_indices]
    rings_counts = df_uci["Rings"].value_counts().sort_index().to_dict()
    print(f"  Dropped rows' Rings values: {dropped_rings}", flush=True)
    print(f"  UCI Rings value counts for singleton/rare rings: { {k:v for k,v in rings_counts.items() if v <= 5} }", flush=True)

    profile_rows.append(profile_dataframe(
        "UCI_Abalone_Original_4177",
        df_uci[uci_cols[:-1]],
        df_uci["target"].to_numpy(),
        dict(
            source_url=uci_page_url,
            label_mapping="Rings==19 -> 1 (positive), Rings!=19 -> 0 (negative)",
            raw_sha256=sha256_file(uci_data_path),
            normalized_sha256="",
            hist_normalized_sha256="",
            matches_historical_values=False,
            license_declared=f"{uci_license_str} (DOI: {uci_doi})",
            redistribution_status="CC BY 4.0 permits sharing & adaptation with attribution (Nash et al. 1994, DOI 10.24432/C55C7W)",
        )
    ))

    # 4. Also check historical R145 Abalone19 checkpoints vs fresh KEEL data
    print("\n=== [P0.3] Historical R145 Abalone19 Checkpoints & Environment Check ===", flush=True)
    r145_ab_dir = R145_DIR / "external" / "Abalone19_KEEL"
    ab_folds_found = sorted([p.name for p in r145_ab_dir.iterdir() if p.is_dir()]) if r145_ab_dir.exists() else []
    ab_done_count = sum(len(list((r145_ab_dir / f).glob("*.done"))) for f in ab_folds_found)
    ab_err_count = sum(len(list((r145_ab_dir / f).glob("*.error"))) for f in ab_folds_found)
    print(f"  R145 Abalone19_KEEL: {len(ab_folds_found)} fold dirs, {ab_done_count} .done files, {ab_err_count} .error files", flush=True)

    # Check frozen core input hashes
    core_hashes_csv = R145_DIR / "configs" / "input_hashes.csv"
    core_hash_ok = 0
    core_hash_total = 0
    if core_hashes_csv.exists():
        cdf = pd.read_csv(core_hashes_csv)
        core_hash_total = len(cdf)
        for r in cdf.itertuples():
            actual = sha256_file(HIST_DATA_DIR / r.file).upper()
            if actual == str(r.sha).upper():
                core_hash_ok += 1
    print(f"  Core 9-dataset frozen hashes verified: {core_hash_ok}/{core_hash_total}", flush=True)

    # Write 01_DATA_DOWNLOAD_MANIFEST.csv and 03_DATA_IDENTITY_AND_PROFILE.csv
    pd.DataFrame(manifest_rows).to_csv(OUT_DIR / "01_DATA_DOWNLOAD_MANIFEST.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(profile_rows).to_csv(OUT_DIR / "03_DATA_IDENTITY_AND_PROFILE.csv", index=False, encoding="utf-8-sig")

    # Save detailed P0 json summary for downstream scripts
    p0_summary = dict(
        timestamp_utc=ts_utc,
        python_version=sys.version,
        platform=platform.platform(),
        core_hash_ok=core_hash_ok,
        core_hash_total=core_hash_total,
        mammography=dict(
            raw_sha256=sha256_file(mam_arff_path),
            fresh_csv_sha256=sha256_file(mam_norm_path),
            hist_csv_sha256=sha256_file(hist_mam_csv),
            raw_sha_same=mam_raw_same,
            csv_val_same=mam_csv_val_same,
            csv_byte_same=mam_csv_byte_same,
            sklearn_check=sk_mam_check,
            license=mam_license,
            version=mam_version,
            arff_url=mam_arff_url,
            md5_expected=mam_md5_expected,
            md5_actual=md5_file(mam_arff_path),
        ),
        abalone19_keel=dict(
            raw_sha256=sha256_file(keel_dat_path),
            fresh_csv_sha256=sha256_file(ab_norm_path),
            hist_csv_sha256=sha256_file(hist_ab_csv),
            raw_sha_same=ab_raw_same,
            csv_val_same=ab_csv_val_same,
            csv_byte_same=ab_csv_byte_same,
            keel_5fold_files=len(keel_5f_members),
            r145_fold_dirs=len(ab_folds_found),
            r145_done_files=ab_done_count,
            r145_error_files=ab_err_count,
        ),
        uci_abalone=dict(
            doi=uci_doi,
            license=uci_license_str,
            raw_sha256=sha256_file(uci_data_path),
            n_rows=len(df_uci),
            n_rings19=int(df_uci["target"].sum()),
            uci_minus_keel_count=int(sum(diff_uci_minus_keel.values())),
            keel_minus_uci_count=int(sum(diff_keel_minus_uci.values())),
            keel_is_ordered_subsequence_of_uci=matched_in_order,
            dropped_uci_0based_indices=dropped_in_order_indices,
            dropped_uci_rings=dropped_rings,
            dropped_uci_rows=[df_uci.iloc[di].to_dict() for di in dropped_in_order_indices],
            removed_multiset_details=[
                dict(
                    count_removed=d["count_removed"],
                    uci_row_indices=d["uci_row_indices"],
                    rings_in_uci=d["rings_in_uci"],
                    uci_count=d["uci_count"],
                    keel_count=d["keel_count"],
                )
                for d in removed_details
            ],
            uci_exact_row_duplicates=int(len(df_uci) - len(df_uci.drop_duplicates())),
            uci_feature_dup_groups=len(uci_feat_dup_groups),
            keel_feature_dup_groups=len(keel_feat_dup_groups),
        )
    )
    (OUT_DIR / "configs" / "p0_verification_summary.json").write_text(
        json.dumps(p0_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== P0 DOWNLOAD & VERIFICATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
