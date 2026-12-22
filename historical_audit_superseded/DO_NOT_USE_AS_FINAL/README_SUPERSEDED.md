# Historical Audit Artifacts — DO NOT USE AS FINAL RESULTS

Files in this folder are archived strictly as forensic evidence documenting historical discrepancies resolved in R1.5.6 / R1.5.6.1:
- `SUPERSEDED_R155_T15_controlled_ir_experiments.csv`: Computed an unweighted average over unequal-size actual-IR subgroups (8 folds + 2 folds on Sick), yielding biased Sick 100:1 MCC = 0.7356 / 0.7934.
- `SUPERSEDED_R153_Fig08_IR_subgroup_rows.csv`: Split every feasible controlled-IR condition into two actual-IR subgroup rows.

**Authoritative active results** live exclusively in `results/r156_verified/EXP01_CONTROLLED_IR_AGGREGATE.csv` and `tables/supplementary/csv/Table_S6_controlled_ir_resolved.csv`:
- Sick 100:1 authoritative 10-fold equal-weight mean: Final-A = `0.717287` (0.7173) vs. Teacher Ensemble = `0.791605` (0.7916).
- Sick 50:1 authoritative 10-fold equal-weight mean: Final-A = `0.787334` (0.7873) vs. Teacher Ensemble = `0.815164` (0.8152).
