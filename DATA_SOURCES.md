# Data Sources, Provenance, and Licensing

Raw third-party datasets without explicit redistribution permission are **not** bundled in this repository. All datasets are publicly accessible from their official repositories and verified via SHA-256 hashes.

## 1. Nine Core Benchmarks (`configs/input_hashes.csv`)
- **BCWO**, **WDBC**, **WPBC**, **Haberman**, **Heart**, **Hepatitis**, **Mammographic Masses**, **Pima**, **Sick**: Standard UCI/OpenML medical tabular benchmarks verified against `configs/input_hashes.csv`.
- Note: Core `Mammographic` (Mammographic Masses, n=961) is strictly distinct from external `Mammography_OpenML` (OpenML d/310, n=11,183).

## 2. Two Independent External Benchmarks
1. **Mammography_OpenML**: Official OpenML data ID `310` (`https://www.openml.org/d/310`), 11,183 samples, 6 features, 260 positives (IR = 42.01). Download directly via `python src/download_datasets.py --download-external` (uses `sklearn.datasets.fetch_openml(data_id=310, as_frame=True)`). Raw ARFF SHA-256: `495e3e9689e740a0de044feb2ebd3ecd2d30c13d725e3d820ea2afd7454c3f3b`.
2. **Abalone19_KEEL**: Official KEEL `cod=115` (`https://sci2s.ugr.es/keel/dataset.php?cod=115`, 4,174 samples, 8 features, 32 positives, IR = 129.44, raw DAT SHA-256 `6aa5b1ffd05eb4c8c74bb07e6bab248cdb4fc327f5f62bb77339097e92bc76fa`), derived from **UCI Abalone** (`https://archive.ics.uci.edu/dataset/1/abalone`, DOI `10.24432/C55C7W`, **CC BY 4.0**, Nash et al., 1994, 4,177 rows, SHA-256 `de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f`). Exact equivalence is proved and reproduced by `src/external/convert_uci_abalone_to_keel19.py` (dropping 0-based UCI indices `[716, 805, 4176]`, `Rings == 19 -> 1`, zero diff).
