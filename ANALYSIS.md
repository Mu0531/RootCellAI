# Reproducing the analyses

Run the commands from the repository root with Python 3.12. Start in an unmodified checkout. The [cited version](https://github.com/Mu0531/RootCellAI/tree/v2.2.0) contains the original file layout. The commands below use `main` unless stated otherwise.

## Verify the published record

```sh
python -B scripts/check_release.py
```

This is the complete offline check for the published summaries. It reads the protocol and amendment archives, recomputes the decision, verifies the exploratory estimates and checks the report, figures, tables and local documentation links. It compiles the Python sources without running training. Success prints `PASS` and returns exit code 0. The expected scientific decision is **unconfirmed**.

Three smaller checks use the same standard library. They also work in v2.2.0.

| Command | What to look for |
| --- | --- |
| `python -B scripts/score_audit.py` | 21 scores. The primary LightGBM max-logit row passes criteria 1, 2 and 4. |
| `python -B scripts/verify_exploratory.py` | 532 missing-tissue rows, 63 closed-set rows and eight paired effects across 11 analyses |
| `python -B scripts/export_tables.py --check` | Four main and twenty supplemental tables agree with the report inputs. |

## Trace a number

For the endodermal criterion, open the [rotation records](results/k9/primary_exact.csv). Within each rotation in which endodermis was present, take the absolute difference between endodermal and overall acceptance of known tissues. Subtract the reference gap from the candidate gap. Average first across studies for each missing tissue, then across tissues. Multiply by 100 to express the change in percentage points. The result is 2.0169536, above the prespecified limit of 2.0. The [decision function](preregistration/decision.py) uses the unrounded values.

| Question | Inputs and code | Output |
| --- | --- | --- |
| Did the prespecified comparison pass? | [Protocol and amendment](preregistration/README.md), [exact rotation estimates](results/k9/primary_exact.csv), [decision](results/k9/decision.json) | [Table 1](tables/Table_1.csv) |
| How do threshold rules affect acceptance? | [Method comparisons](results/exploratory_v1/open_rotations.csv), [aggregate verification](scripts/verify_exploratory.py) | [Table 2](tables/Table_2.csv), [Table 3](tables/Table_3.csv), [Table 4](tables/Table_4.csv) |
| How much do estimates vary by study? | [Study contrasts](results/k9/study_contrasts_pp.csv), [sensitivity estimates](results/k9/sensitivities.json) | [Table S8](tables/Table_S8.csv), [Table S18](tables/Table_S18.csv), [Table S19](tables/Table_S19.csv) |
| How did the four-study classifiers perform? | [Cohort](results/cohort_audit/v12/flow.csv), [classification](results/neural_models/classification/study.csv), [calibration](results/calibration/summary.csv) | [Table S2](tables/Table_S2.csv), [Table S4](tables/Table_S4.csv) |
| What changes when a tissue is missing? | [Four studies](results/v2/ood_dual_matrix.csv), [nine studies](results/k9/rotations.csv), [score calculations](scripts/score_audit.py) | [Table S6](tables/Table_S6.csv), [Table S7](tables/Table_S7.csv) |
| Which root cap loci were detected? | [Detection counts](results/rootcap_v22/marker_detection.csv), [counting code](scripts/rootcap_detection.py) | [Table S20](tables/Table_S20.csv) |

The matched comparison uses query labels to set an operating point at 90% acceptance. A fixed threshold comes from the inner studies only. The 5+5 and 8+2 rules allocate 5% or 8% to distance filtering and the remainder of a 10% rejection budget to confidence. In the archived tables, `mlp11` denotes the residual network, `mlp16` its two-layer variant, `msp_b` the calibrated maximum softmax probability, and `max_logit` a score based on the largest raw class output. The two root cap classes are columella and lateral root cap (LRC).

## Verify the timestamp independently

The offline release check verifies the amendment archive against its recorded SHA-256 digest and executes the decision rule. OpenSSL can additionally authenticate the timestamp response against both the original request and the exact ZIP bytes. From the repository root, replace `TRUSTED_CA_BUNDLE.pem` with the path to a trusted CA bundle that includes the DigiCert root.

~~~sh
openssl ts -verify -in preregistration/amendment1/amendment1_bundle.tsr -queryfile preregistration/amendment1/amendment1_bundle.tsq -CAfile TRUSTED_CA_BUNDLE.pem
openssl ts -verify -in preregistration/amendment1/amendment1_bundle.tsr -data preregistration/amendment1/amendment1_bundle.zip -CAfile TRUSTED_CA_BUNDLE.pem
~~~

Both commands should report `Verification: OK`. The timestamp applies to the original archive, including its record of input paths and digests. Those paths identify the files used at the time. The digest list alone cannot reconstruct the underlying data.

## Run the split checks and tests

Use a separate virtual environment. On Windows, activate it with `.venv\Scripts\Activate.ps1` in PowerShell. On Linux or macOS, use `source .venv/bin/activate`. The following packages support the split checks, figure generation and CPU tests. The original Windows GPU environment is recorded separately in [uv.lock](uv.lock).

```sh
python -m venv .venv
```

Activate the environment, then run the split checks and test suite.

```sh
python -m pip install -r requirements-verification.txt
python -B scripts/verify_benchmark.py
python -B -m pytest tests -q -ra -p no:cacheprovider
```

Expect 277 training splits, 28 primary rotations, 23 rotations with endodermis and 21 scores. The split checker also tests how ties at a cutoff are handled. CPU tests use synthetic data. Tests requiring CUDA may be skipped.

The [Makefile](Makefile) provides shortcuts for the same commands. With Docker running, you can also build a verification image from a clean checkout. The image downloads a Python base during the build. The check itself runs with networking disabled.

~~~sh
docker build -t rootcellai-verify .
docker run --rm --network none rootcellai-verify
~~~

## Regenerate the figures and report

Use a separate checkout for regeneration because these commands replace the rendered files. Install [Tectonic](https://tectonic-typesetting.github.io/) for the PDF step and put it on `PATH` or set `TECTONIC` to the executable. The first compilation may download TeX packages. Set `TECTONIC_CACHE_DIR` only for an already populated offline cache.

```sh
python -B scripts/make_figures.py
python -B scripts/build_report.py
python -B scripts/export_tables.py
python -B scripts/check_release.py
git status --short
```

The report build writes [SHA256SUMS](report/SHA256SUMS) for its three files and 42 figure files. Compare changes with `git diff --stat`. Font, rendering library or TeX differences can change binary output. Re-run `scripts/export_tables.py --check` to test the table values without changing them.

## Source code and limits of reproduction

**Four studies.** The [design](protocols/four-study.md) describes the diagnostic comparisons. Start with [source preparation](scripts/fetch_counts.py), [cohort selection](scripts/prepare_cohort.py), [estimators](src/rootcellai/models.py), [scores](src/rootcellai/uncertainty/selection.py), [fold fitting](scripts/run_ood.py) and [evaluation](scripts/evaluate_ood.py). The [controls](scripts/run_controls.py) and [matched gene deletions](scripts/diagnostics/hvg_matching.py) test feature dependence. See also [permutations and attribution](scripts/diagnostics), [depth](scripts/sensitivity/depth.py), [label agreement](scripts/sensitivity/agreement_metrics.py) and [reference sensitivity](scripts/sensitivity/run_sensitivity.py).

**Nine studies.** Follow [splits](scripts/expansion_v1_formal/splits.py), [training](scripts/expansion_v1_formal/fit.py), [thresholds](scripts/expansion_v1_formal/policies.py) and [evaluation](scripts/expansion_v1_formal/evaluate.py). The [exploratory comparisons](scripts/exploratory_v1/README.md) include [Seurat and SingleR](scripts/exploratory_v1/run_R.R), [CellTypist](scripts/exploratory_v1/run_ct.py) and [reference sampling](scripts/exploratory_v1/inputs.py).

**What needs additional inputs.** The historical training scripts depend on cohort manifests, counts, masks, fold predictions and execution records. The original diagnostic report templates and workstation checks are outside this distribution. Use the report commands above to regenerate the published analysis. The nine-study run also used a compiled [row reader](scripts/expansion_v1_formal/csr_rows.cpp), CUDA kernels and a specific LightGBM build. The exploratory analyses used separate R and CellTypist environments. The repository includes aggregate estimates and bootstrap intervals. It does not distribute individual cells, bootstrap draws, fitted weights or the full historical execution environment. The [annotation guide](rootcell-annotate/README.md) provides a separate, runnable CPU workflow that fits a model from public archives.

With the original ordered cohort and held-out predictions available locally, `python -B scripts/verify_benchmark.py --roster PATH_TO_CSV --folds PATH_TO_FOLDS` additionally checks 27 closed-set fits. To recount root cap detection from the original processed counts and two held-out predictions, use `python -B scripts/rootcap_detection.py --work WORK --out OUTPUT`.

## Version scope and troubleshooting

The [v2.2.0 snapshot](https://github.com/Mu0531/RootCellAI/tree/v2.2.0) is the citation target. On `main` the four-study files are grouped by [cohort](results/cohort_audit), [baseline classifiers](results/baselines), [neural networks](results/neural_models), [calibration](results/calibration) and [attribution](results/attribution). Descriptive labels replace the earlier workflow identifiers. The four-study input inventory reflects these paths and the line endings of the distributed files. Use the tagged checkout for historical path and digest comparisons. The protocol archives, nine-study results, report, figures and exported tables are identical to the tagged files.

- For a missing Python module, check `python --version` and `python -m pip --version`. The offline release check only needs Python 3.12.
- For a digest mismatch, check `git status --short` first. A spreadsheet application or automatic line-ending conversion can change CSV bytes. Compare with a fresh clone before rebuilding.
- Report reproducibility problems through [GitHub Issues](https://github.com/Mu0531/RootCellAI/issues) with the commit from `git rev-parse HEAD`, operating system, Python version, command and error. Omit personal paths, credentials and cell-level material.
