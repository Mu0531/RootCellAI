# Reading the benchmark results

[Report](report/RootCellAI_Report.md) · [Table index](tables/README.md) · [Run the checks](ANALYSIS.md)

## Nine studies

The nine studies contributed 261,139 cells from 40 libraries. The studies shared 30,766 expressed loci on a common axis of 32,241 gene identifiers. The primary comparison used only the 208,755 cells in the five additional studies as test cells. A rotation pairs a test study with one tissue deliberately excluded from training. There were 28 eligible rotations. Endodermis remained in the reference in 23 of them.

### Prespecified comparison

The reference was a residual network scored by its maximum softmax probability (MSP) after calibration on held-out studies. The candidate used LightGBM and the negative of the largest raw class score. For the first three criteria, the analysis matched acceptance of known tissues at 90%. For the last criterion, it transferred the threshold from eight inner folds without adjusting it on the test study.

| Measure in percentage points | Estimate | Limit | Result |
| --- | ---: | ---: | --- |
| Gain in rejection of missing tissues | +16.392 | ≥ +10.0 and positive in at least four studies | Pass (5 positive) |
| Change in error among accepted cells | −0.240 | ≤ +1.0 | Pass |
| Increase in absolute endodermal coverage gap | +2.017 | ≤ +2.0 | Fail |
| Mean absolute deviation of known-tissue coverage from 90% | 4.640 | ≤ 5.0 | Pass |

The primary hypothesis was **unconfirmed**. The rejection gain ranged from +8.6 to +23.1 points across studies. The third criterion measures the change in the absolute difference between endodermal and overall known-tissue acceptance. It gives equal weight to the omitted tissues. Giving equal weight to studies instead yields +2.062 points. The interval in [Table 1](tables/Table_1.csv) for this measure uses the study-level estimates. See [the exact inputs](results/k9/primary_exact.csv), [decision](results/k9/decision.json) and [study contrasts](results/k9/study_contrasts_pp.csv).

[Amendment 1](preregistration/amendment1/README.md) compared the two scores within LightGBM. Max-logit improved rejection by +4.875 points over MSP. The margin of +3.0 points was chosen with knowledge of the four-study difference. Meeting this additional criterion did not change the primary conclusion.

### Sensitivity and exploratory comparisons

Counting Shahan and Nolan as a single laboratory gave a rejection gain of +15.470 points, a risk change of −0.242 points, an endodermal gap change of +1.702 points and a mean absolute coverage deviation of 4.490 points. [Sensitivity estimates](results/k9/sensitivities.json) show how the grouping affects the comparison.

A post hoc screen of [21 scores](tables/Table_S7.csv) found four that met all four numerical limits. They were LightGBM MSP, LightGBM entropy, residual network 8+2 and residual network Mahalanobis distance. LightGBM MSP was a prespecified secondary comparator. Applying all four criteria to it was exploratory.

[Table 2](tables/Table_2.csv) compares methods at matched acceptance using query labels. [Table 3](tables/Table_3.csv) describes different threshold rules and cannot be used to rank methods. [Table 4](tables/Table_4.csv) reports uncertainty from resampling query cells. [Tables S17–S19](tables/README.md) give the closed-set results, study estimates and the effect of omitting individual studies. The [root cap tabulation](tables/Table_S20.csv) is a post hoc count of cells with at least one detected molecule at each of five loci.

## Four diagnostic studies

The six-tissue cohort contained 52,384 cells, including 4,879 endodermal cells. A further 7,940 cells fell outside the six classes. A random split can place cells from one study in both training and test sets. Leaving out an entire study estimates transfer to that study.

| Classifier | Random macro F1 | Held-out study macro F1 | Difference |
| --- | ---: | ---: | ---: |
| Centroid | 0.833 | 0.728 | 0.105 |
| Logistic regression | 0.920 | 0.753 | 0.167 |
| LightGBM | 0.955 | 0.764 | 0.191 |
| Residual network, seed 20261222 | 0.940 | 0.755 | 0.185 |
| Ensemble of three networks | 0.944 | 0.760 | 0.184 |

Averaging the four studies equally, the centroid classifier achieved an endodermal F1 of 0.90. Merging columella and lateral root cap increased the LightGBM held-out macro F1 to 0.887. See [Table S2](tables/Table_S2.csv) and the [confusion matrices](results/neural_models/classification/confusion.csv).

### Calibration and missing tissues

The following values are mean absolute deviations from 90% acceptance, in percentage points. For the single network, negative log likelihood fell from 1.66 without scaling to 0.79 with in-domain scaling and 0.63 with held-out-study scaling. [Table S4](tables/Table_S4.csv) gives the calibration metrics.

| Classifier | In-domain calibration | Held-out study calibration | Held-out study cutoff without scaling |
| --- | ---: | ---: | ---: |
| Logistic regression | 4.6 | 3.1 | 1.9 |
| LightGBM | 15.6 | 3.4 | 3.5 |
| Single network | 7.7 | 2.4 | 2.2 |
| Ensemble | 9.4 | 2.8 | 2.4 |

Across 24 missing-tissue rotations, the single network with MSP rejected 30.7% of unknown cells at matched acceptance. A fixed threshold rejected 26.1% while accepting 91.5% of known cells. Allocating 5 or 8 percentage points of the rejection budget to distance and the rest to MSP improved matched rejection by +1.1 and +2.8 points, respectively. Both gains fell below the required 10 points.

| Score | Missing-tissue rejection at matched acceptance | Missing-tissue rejection with fixed thresholds |
| --- | ---: | ---: |
| Residual network, Mahalanobis distance | 45.4% | 34.6% |
| LightGBM, MSP | 47.5% | 51.0% |
| LightGBM, max-logit | 54.2% | 55.2% |

See [Table S6](tables/Table_S6.csv) for the other scores, coverage and risks.

### Controls

- **Sequencing depth.** The number of genes detected alone rejected 58.3% of leaf guard cells. After thinning root counts to 10%, the fixed LightGBM max-logit rule increased false rejection by +20.9 points overall and +7.2 points among cells that still passed quality control. At depths of 450 and 442 molecules, rejection was 19.5% and 19.6% in thinned roots, compared with 92.3% in the corresponding leaf mesophyll samples. See [Tables S10–S12](tables/README.md).
- **Reference labels.** On their respective overlaps, agreement with scPlantDB was 100.0% for CellBlaster, 87.7% for the Shahan labels and 60.4% for sorted references. After retraining with sorted labels, the LightGBM max-logit gain was +13.6 points and the mean absolute deviation from target coverage was 7.9 points. See [Table S13](tables/Table_S13.csv).
- **Feature removal and attribution.** Removing protoplasting-induced loci changed the mean macro F1 across studies and three network seeds by −0.26 points. The numerical checks covered 487,900 real-reference paths across two architectures. The revised integral gave marker enrichment in 7/12 comparisons. See [Tables S14–S16](tables/README.md).

## Protocol records

The original nine-study protocol was fixed locally by SHA-256. It had no independent timestamp. A DigiCert RFC 3161 timestamp covers the amendment bundle issued before unblinding, at fit 113 of 277. The amendment manifest records the original protocol digest.

| File | SHA-256 |
| --- | --- |
| [Protocol](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) | `089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1` |
| [Protocol archive](preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) | `9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db` |
| [Amendment archive](preregistration/amendment1/amendment1_bundle.zip) | `0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0` |
