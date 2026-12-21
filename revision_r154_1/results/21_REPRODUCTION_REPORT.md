# 21_REPRODUCTION_REPORT — Clean-Directory Real Training Reproduction & Boundary Audit

- **Execution Date**: 2026-12-21
- **Portable Archive**: `packages/R154_1_CODE_RELEASE.zip` (SHA256: `112a132d47ecd573135840c1e907530fae979ef2ccbfa8bbc00167190593f4d4`)
- **Clean Extract Path**: isolated directory with zero parent `PYTHONPATH`
- **Dry-Run Output**: `DRY_RUN_OK: core_formal=9225, core_teachers=225, external_methods=1350, external_teachers=50`
- **Total From-Scratch Training Wall-Clock (4 datasets × normal + perturbed)**: `570.0s`

## 1. Distinction Between Three Reproduction Levels
1. **Historical Prediction Replay (0.0 diff)**: Re-evaluating stored stage probabilities, thresholds, and labels from `R145_resume_E` checkpoints reproduces all 9,225 core and 675 Abalone19 fold metrics with `0` label mismatches.
2. **Clean-Directory Deterministic From-Scratch Training (VERIFIED BELOW)**: Extracting `R154_1_CODE_RELEASE.zip` into an empty directory and training M13 teachers, PyTorch MLP students, RCF heads, Platt calibrators, and thresholds from scratch on `WDBC`, `Hepatitis`, `Abalone19_KEEL`, and `Mammography_OpenML` (M-A) yields **bit-identical (`0.0` max prob diff)** results across repeated runs and under full outer-test label perturbation (`y_test -> 1 - y_test`).
3. **Historical Bit-Exact End-to-End Replay Boundary (`REPRO_LIMITED_EVIDENCE` for R145 PyTorch students)**: As previously audited in R148.1/R153, historical `R145_resume_E` checkpoints did not store initial PyTorch student weight tensors or full worker RNG telemetry. Consequently, while M13 teachers match historical `R145_resume_E` teacher weights to `0.00e+00` (`WDBC`, `Hepatitis`, `Abalone19_KEEL`), freshly retrained PyTorch students can differ from historical R145 student probabilities (e.g., max prob diff up to ~`0.18` on `WDBC` with `0` label changes) while matching newly trained R154.1 checkpoints (`Mammography_OpenML` M-A) to `0.00e+00`.

## 2. Clean-Directory From-Scratch Results (repeat=0, fold=0)

| Dataset | Method | Clean MCC | Clean AP | Clean Brier | Winner | Normal vs Perturbed Max Prob Diff | Clean vs Stored Checkpoint Max Prob Diff |
|---|---|---:|---:|---:|---|---:|---:|
| WDBC | A | 0.9444 | 0.9990 | 0.0121 | fixed | 0.00e+00 | 0.000000 |
| WDBC | KD_RCF | 0.9816 | 0.9995 | 0.0101 | fixed | 0.00e+00 | 0.000000 |
| WDBC | noKD_RCF | 0.9627 | 0.9985 | 0.0103 | rcf | 0.00e+00 | 0.000000 |
| WDBC | teacher_only | 0.9462 | 0.9990 | 0.0112 | teacher | 0.00e+00 | 0.000000 |
| Hepatitis | A | 0.5867 | 0.7876 | 0.0861 | fixed | 0.00e+00 | 0.000000 |
| Hepatitis | KD_RCF | 0.6731 | 0.8423 | 0.0810 | fixed | 0.00e+00 | 0.000000 |
| Hepatitis | noKD_RCF | 0.6731 | 0.8617 | 0.0893 | fixed | 0.00e+00 | 0.000000 |
| Hepatitis | teacher_only | 0.6731 | 0.7867 | 0.0852 | teacher | 0.00e+00 | 0.000000 |
| Abalone19_KEEL | A | 0.0752 | 0.0735 | 0.0072 | rcf | 0.00e+00 | 0.000000 |
| Abalone19_KEEL | KD_RCF | 0.0952 | 0.0685 | 0.0070 | fixed | 0.00e+00 | 0.000000 |
| Abalone19_KEEL | noKD_RCF | 0.0282 | 0.0211 | 0.0097 | rcf | 0.00e+00 | 0.000000 |
| Abalone19_KEEL | teacher_only | 0.2020 | 0.2215 | 0.0069 | teacher | 0.00e+00 | 0.000000 |
| Mammography_OpenML | A | 0.7821 | 0.8675 | 0.0058 | rcf | 0.00e+00 | 0.000000 |
| Mammography_OpenML | KD_RCF | 0.7697 | 0.8675 | 0.0058 | rcf | 0.00e+00 | 0.000000 |
| Mammography_OpenML | noKD_RCF | 0.7944 | 0.8675 | 0.0061 | teacher_pool:RF | 0.00e+00 | 0.000000 |
| Mammography_OpenML | teacher_only | 0.7944 | 0.8675 | 0.0061 | teacher_pool:RF | 0.00e+00 | 0.000000 |
