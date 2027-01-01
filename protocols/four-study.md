# Four-study diagnostic design and control amendment

This is an English summary of the original four-study design dated 26 December 2026 (source SHA-256 `0eb38daa9a62e61efa1d1a1983d8f2b04351c38663b05650196ec0f042942625`). The [separate nine-study registration](../preregistration/README.md) defines the subsequent confirmatory comparison. Its tests must not be substituted for the diagnostic rules.

## Diagnostic experiment

Use the four historical studies, predicting columella, lateral root cap, cortex, endodermis, epidermis and stele. Hold out a complete study as the query and remove a tissue from every training study. Refit variable-gene selection, scaling, representations, classifiers and distance statistics in each split. In each outer training set, leave out each remaining study in turn for calibration. Give the studies equal mass. Use no outer-study cells to set temperatures or thresholds.

The primary classifier is the residual network. Compare two fixed distance and probability budgets against a calibrated maximum softmax probability cutoff at 90% known-cell acceptance. For the distance filter, use the 50th-nearest training neighbor on unit-length neural embeddings. The 5+5 and 8+2 budgets use distance percentiles 95 and 92. After the distance gate, fix the probability cutoff bringing acceptance closest to 90% of the original mass. Count full ties at deployment. Rank dual-rule cells by the larger of the normalized excess distance and the normalized probability shortfall. Read the matched 90% point by proportional interpolation across the boundary tie. Use this interpolation only for evaluation.

Each budget must satisfy all four tests on its own.

1. Increase unknown rejection by at least 10 percentage points at matched acceptance and show a strictly positive mean change in at least three studies.
2. Increase the accepted known-cell disagreement rate by at most one percentage point at matched acceptance.
3. Increase the absolute endodermal gap by at most two percentage points. Take the absolute difference from overall acceptance within each rotation before averaging over studies, then over the five omitted tissues for which endodermis is known.
4. With locked cutoffs, average at most five percentage points of absolute deviation from 90% known-cell acceptance.

For tests 1, 2 and 4, average over the six rotations within each study, then over studies. Keep both root cap classes in the primary average. Logistic regression, boosted trees and subgroup results are descriptive. See the [criterion table](../results/v2/ood_criteria.csv).

## Control amendment A1

The 27 December 2026 amendment (source SHA-256 `664ede9d8247605a79a799523a0b2af0be1cd24636a491b6baaa3673742017dd`) followed inspection of the original controls and preceded the extra fits. The original expression-matched random sets removed fewer directly selected genes than the protoplasting panel. Retain those controls and add an analysis matching direct hits on the original variable genes. This amendment is post hoc relative to the original experiment.

In each training fold exclude the union of the three panels. Within the original variable and nonvariable strata, match the target by training-mean bin, merging deficient neighboring intervals according to [the sampling implementation](../scripts/diagnostics/hvg_matching.py). Sample 3,533 distinct genes per draw, 10 draws per fold, with PCG64 seeded by [20261227, 3533, fold, draw]. Use the same draw across models. Reselect features while preserving the full AGI denominator. Compare study-equal six-class macro F1 to the corresponding full and random-deletion results. Interpret replacement counts and changes in agreement descriptively. These controls leave the original decision unchanged.
