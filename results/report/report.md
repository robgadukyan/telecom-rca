# Telecom RCA experiment summary

Generated from saved fold predictions. Scores summarize the runs present in the input directory; the report does not imply that missing folds have been completed.

## CV protocol

Completed folds: cv0, cv1, cv2, cv3, cv4.

| Method | Macro-F1 (mean ± fold SD) | Accuracy | Episode-bootstrap 95% CI |
|---|---:|---:|---:|
| RandForest (features) | 0.570 ± 0.096 | 0.664 | [0.560, 0.754] |
| HistGB (features) | 0.566 ± 0.104 | 0.657 | [0.552, 0.748] |
| LogReg (features) | 0.564 ± 0.104 | 0.636 | [0.541, 0.721] |
| RG-RCA (full) | 0.546 ± 0.102 | 0.629 | [0.525, 0.720] |
| RG-RCA: no hard negatives | 0.544 ± 0.086 | 0.626 | [0.526, 0.715] |
| RG-RCA: vote only (no reader) | 0.541 ± 0.111 | 0.618 | [0.519, 0.707] |
| RG-RCA: no contradiction evidence | 0.539 ± 0.113 | 0.619 | [0.519, 0.707] |
| RG-RCA: no text alignment | 0.528 ± 0.059 | 0.623 | [0.519, 0.714] |
| kNN features | 0.467 ± 0.118 | 0.574 | [0.474, 0.666] |
| RG-RCA: no channel interaction | 0.460 ± 0.096 | 0.559 | [0.454, 0.653] |
| RG-RCA: shape-only (no scale-awareness) | 0.458 ± 0.086 | 0.562 | [0.462, 0.652] |
| Direct classifier (same encoder) | 0.425 ± 0.073 | 0.526 | [0.418, 0.630] |
| kNN raw scale | 0.330 ± 0.048 | 0.497 | [0.381, 0.608] |
| kNN raw shape (z-norm) | 0.275 ± 0.041 | 0.396 | [0.307, 0.490] |
| Context only | 0.200 ± 0.058 | 0.381 | [0.236, 0.512] |
| Majority class | 0.033 ± 0.004 | 0.225 | [0.069, 0.372] |

On these folds, RG-RCA (full) macro-F1 is 0.546; the strongest non-RG-RCA baseline is RandForest (features) at 0.570. These results do not establish a classification advantage for the proposed method.

## LOZO protocol

Completed folds: lozo_A, lozo_B, lozo_C.

| Method | Macro-F1 (mean ± fold SD) | Accuracy | Episode-bootstrap 95% CI |
|---|---:|---:|---:|
| RandForest (features) | 0.385 ± 0.210 | 0.516 | [0.401, 0.625] |
| HistGB (features) | 0.378 ± 0.268 | 0.533 | [0.410, 0.639] |
| LogReg (features) | 0.370 ± 0.185 | 0.461 | [0.349, 0.563] |
| kNN features | 0.320 ± 0.158 | 0.354 | [0.256, 0.465] |
| RG-RCA: no hard negatives | 0.308 ± 0.141 | 0.424 | [0.306, 0.534] |
| RG-RCA: shape-only (no scale-awareness) | 0.280 ± 0.021 | 0.410 | [0.296, 0.516] |
| RG-RCA: no text alignment | 0.280 ± 0.103 | 0.394 | [0.278, 0.507] |
| RG-RCA (full) | 0.279 ± 0.124 | 0.398 | [0.277, 0.510] |
| RG-RCA: vote only (no reader) | 0.258 ± 0.121 | 0.367 | [0.243, 0.478] |
| RG-RCA: no channel interaction | 0.251 ± 0.115 | 0.381 | [0.261, 0.497] |
| kNN raw scale | 0.240 ± 0.104 | 0.394 | [0.279, 0.504] |
| RG-RCA: no contradiction evidence | 0.235 ± 0.076 | 0.357 | [0.235, 0.471] |
| Direct classifier (same encoder) | 0.211 ± 0.167 | 0.277 | [0.170, 0.384] |
| kNN raw shape (z-norm) | 0.201 ± 0.012 | 0.326 | [0.230, 0.411] |
| Context only | 0.099 ± 0.063 | 0.279 | [0.129, 0.419] |
| Majority class | 0.034 ± 0.001 | 0.226 | [0.071, 0.366] |

On these folds, RG-RCA (full) macro-F1 is 0.279; the strongest non-RG-RCA baseline is RandForest (features) at 0.385. These results do not establish a classification advantage for the proposed method.

## Interpretation notes

- Fold standard deviation is descriptive; confidence intervals resample complete incident episodes.
- The CV and leave-one-zone-out protocols answer different generalization questions and should not be pooled.
- The held-out interactive demo is illustrative; use the complete grouped-fold results for research claims.
- Retrieval and calibration metrics are in `summary.csv` and `fold_metrics.csv`; explanation faithfulness measurements are stored with each fold result.
