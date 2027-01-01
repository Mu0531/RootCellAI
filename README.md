# RootCellAI

How reliably can a classifier identify root tissues in a new *Arabidopsis thaliana* study? RootCellAI tests both assignment to known tissues and rejection of cells from a tissue absent from training.

[Analysis report](report/RootCellAI_Report.pdf) · [Tables in CSV](tables/README.md) · [Results](RESULTS.md) · [Data sources](DATA.md) · [Methods and commands](ANALYSIS.md) · [Cited version](https://github.com/Mu0531/RootCellAI/tree/v2.2.0)

## Verify the results

Use **Python 3.12**. The check runs offline with the standard library. It needs no packages, study downloads, model weights or GPU.

```sh
git clone https://github.com/Mu0531/RootCellAI.git
cd RootCellAI
python -B scripts/check_release.py
```

A successful run prints `PASS` and exits with status 0. It verifies the protocol archives and the primary decision, rebuilds the report text and 24 tables from aggregate results, and checks all 42 figure files against their recorded hashes. On Windows, `py -3.12 -B scripts/check_release.py` selects Python 3.12 explicitly.

The paper cites [v2.2.0](https://github.com/Mu0531/RootCellAI/tree/v2.2.0) (`a8dd08a`). To check that exact snapshot, add `--branch v2.2.0 --single-branch` after `git clone`. Both versions use the same verification command. The [analysis guide](ANALYSIS.md) describes the directory changes on `main` and how to reproduce individual results.

## What the comparison showed

Four studies supplied the diagnostic analyses. Five additional studies contributed 208,755 cells to the prespecified test. In each comparison, a study was held out and one tissue was removed from the reference. At 90% acceptance of known tissues, LightGBM max-logit rejected 76.2% of cells from missing tissues. The calibrated residual network rejected 59.8%.

**The primary hypothesis was unconfirmed.** All four criteria had to pass. The increase in the absolute endodermal coverage gap was **2.017 percentage points**, just above the limit of **2.0**.

| Prespecified measure | Observed | Requirement | Result |
| --- | ---: | ---: | --- |
| Gain in missing-tissue rejection | +16.392 pp, 5 of 5 studies positive | ≥ +10 pp, at least 4 positive | Pass |
| Change in error among accepted cells | −0.240 pp | ≤ +1 pp | Pass |
| Change in absolute endodermal coverage gap | +2.017 pp | ≤ +2 pp | Fail |
| Mean absolute deviation from 90% with fixed thresholds | 4.640 pp | ≤ 5 pp | Pass |

Values are in percentage points (pp). See [Table 1](tables/Table_1.csv), the [unrounded decision](results/k9/decision.json) and the [protocol and amendment](preregistration/README.md). The [additional comparisons](results/exploratory_v1/open_rotations.csv) are exploratory.

## Choose an analysis

| Goal | Start here |
| --- | --- |
| Trace a result to its source table or script | [Analysis guide](ANALYSIS.md) |
| Compare the two root cap labels or inspect endodermal retention | [Figures 1–4](report/RootCellAI_Report.md#figures) and [study estimates](tables/Table_S18.csv) |
| Check study eligibility and accession numbers | [Data guide](DATA.md) and [library manifest](preregistration/samples_prereg_k9.csv) |
| Apply the six-tissue classifier to a count matrix | [Install and run rootcell-annotate](rootcell-annotate/README.md) |

The annotation utility fits a separate model using all nine studies. It has no independent validation. A cell from a missing tissue can receive a confident label. Use independent evidence to check root cap assignments. Count matrices, cell-level results and trained weights stay with the data user.

## Citation and license

Liang M. 2027. [RootCellAI, version 2.2.0](https://github.com/Mu0531/RootCellAI/tree/v2.2.0). See [CITATION.cff](CITATION.cff) for citation metadata.

The [earlier preprint](https://doi.org/10.21203/rs.3.rs-12240588/v1) and [archived software](https://doi.org/10.5281/zenodo.25632035) describe the four-study work. The [MIT License](LICENSE) covers this code and documentation. [Source data terms](DATA.md) apply separately.
