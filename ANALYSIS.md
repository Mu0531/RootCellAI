# Reproducing the analyses

## What runs from this checkout

Use Python 3.12. The annotation tool has a separate CPU installation documented in the [main guide](README.md). The original project lock covers the Windows research environment. For aggregate verification install NumPy, SciPy, h5py, scikit-learn, scikit-misc and psutil. Figure generation also uses Matplotlib and Pillow. PDF compilation requires Tectonic with the relevant TeX packages available.

~~~sh
python -B scripts/verify_benchmark.py
python -B scripts/score_audit.py
python -B scripts/verify_exploratory.py
python -B scripts/make_figures.py
python -B scripts/build_report.py
python -B scripts/export_tables.py --check
python -B scripts/check_release.py
~~~

The first command checks all directed split relationships, threshold conventions on synthetic inputs and the 21 combinations in the published results. The optional pair of arguments `--roster` and `--folds` enables an independent recomputation of closed-set metrics from local held-out predictions. The next two commands reproduce the screening and exploratory estimates from aggregates. Build figures before the report so its checksum manifest includes exactly the rendered files. To export the 24 editable tables after a local rebuild, use the table script without `--check`. The [table index](tables/README.md) gives the titles in citation order. The report is an analysis record for this code release. Submission correspondence and editorial files are kept separately.

## Four-study analyses

The original closed-set, threshold and attribution code is in the top-level programs and [src](src). The four-study missing-tissue extension uses [source preparation](scripts/fetch_counts.py), [cohort construction](scripts/prepare_cohort.py), [estimators](src/rootcellai/models.py), [scores and selection](src/rootcellai/uncertainty/selection.py), [fold fitting](scripts/run_ood.py) and [evaluation](scripts/evaluate_ood.py). [Controls](scripts/run_controls.py) and [matched deletions](scripts/diagnostics/hvg_matching.py) cover feature perturbations. The [diagnostic source](scripts/diagnostics) includes permutations, leaf checks and model representations. [Thinning](scripts/phase1b/depth.py), [alternative labels](scripts/phase1b/labels.py), [agreement](scripts/phase1b/agreement_metrics.py) and [sensitivity analysis](scripts/phase1b/run_sensitivity.py) use study and library keys. The [four-study design](protocols/four-study.md) gives the frozen tests and subsequent control amendment in English.

To regenerate Supplemental Table S20 from a local analysis directory, use `python scripts/rootcap_detection.py --work WORK --out OUTPUT`. The program reads processed raw-count pairs, the ordered closed cohort and the two held-out LightGBM predictions. It verifies both confusion matrices against the public data before counting locus detection. Compare the export to [marker_detection.csv](results/rootcap_v22/marker_detection.csv).

## Nine-study analyses

The [frozen protocol and amendment](preregistration/README.md) preserve their original archive digests. The [formal source](scripts/expansion_v1_formal) includes split enumeration, training-only feature selection, scaling, the three estimators, native kernels, distances, inner calibration, locked and matched evaluations, tie handling and verification. Read [splits.py](scripts/expansion_v1_formal/splits.py), [fit.py](scripts/expansion_v1_formal/fit.py), [policies.py](scripts/expansion_v1_formal/policies.py) and [evaluate.py](scripts/expansion_v1_formal/evaluate.py) in that order. The CPU routines use the released [model definition](scripts/v121_baseline/original_cpu.py). The original training host used a separate GPU implementation. The native row reader is loaded only for raw transformations. Function definitions, fixed hyperparameters and split rules are retained. Distribution edits relocate the protocol, omit workstation administration and remove private report generation.

The [exploratory source](scripts/exploratory_v1/README.md) includes the Seurat and SingleR comparisons in [run_R.R](scripts/exploratory_v1/run_R.R), the [CellTypist adapter](scripts/exploratory_v1/run_ct.py) and [matched reference sampling](scripts/exploratory_v1/inputs.py). Only the original prespecified comparison determines confirmation. The aggregate numerical screen of 21 scores was descriptive.

## Replay boundaries

The complete training workflows are research source. They retain checks for the original local enrollment manifests, reference data, intermediate arrays, calibration views, runtime receipts and fold digests. These records include cell-level material and are excluded. The nine-study host additionally requires the native row library compiled from [csr_rows.cpp](scripts/expansion_v1_formal/csr_rows.cpp), the CUDA source and compatible target GPU, an audited LightGBM build and separate R and CellTypist environments for the exploratory work. A fresh checkout can rebuild the local annotation utility from public archives and reproduce the aggregate report. It cannot restart a historical training queue or regenerate cell-level bootstraps solely from summary tables. Fixed seeds do not guarantee identical floating-point output across platforms.
