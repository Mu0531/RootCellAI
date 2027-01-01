# rootcell-annotate 2.2.0

Assign one of six tissue labels or `unassigned` to cells from droplet-based *Arabidopsis thaliana* root single-cell RNA sequencing. The labels are columella, cortex, endodermis, epidermis, lateral root cap (LRC) and stele.

**This utility has no independent validation.** Cells from missing tissues are often accepted. A label cannot establish that the tissue is represented. Low counts or ambiguous expression may leave cells from represented tissues unassigned. Check both root cap labels with independent evidence and report tissue-specific retention where possible. Treat other organs and single-nucleus data as outside the tested scope.

## Install, download and fit

Run from the **repository root** in a clean Python 3.12 environment. For the offline benchmark checks, see the [main guide](../README.md). The pinned environment reproduces the Windows CPU build. Allow about 8.1 GB for downloads and 7 GiB of temporary disk space. Use a writable working directory outside the checkout for all inputs and products.

```sh
python -m pip install -c rootcell-annotate/constraints.txt ./rootcell-annotate
python -m rootcell_annotate.fetch --data ../scplantdb
python -m rootcell_annotate.fetch --data ../scplantdb --verify-only
rootcell-build --data ../scplantdb --model ../rootcell-model
python -m rootcell_annotate.selftest --model ../rootcell-model
```

The synthetic check covers 12 cells. The reference build accepts four, rejects six for low confidence, one for too few detected genes and one for zero mapped counts. This checks software behavior only.

## Annotate a new sample

Replace `filtered_feature_bc_matrix` with the path to your 10x directory or H5AD file. Choose an empty output directory.

~~~sh
rootcell-annotate filtered_feature_bc_matrix --model ../rootcell-model --out ../calls
~~~

Read `../calls/annotations.tsv` for individual decisions and `../calls/qc.json` for totals. The `reason` field distinguishes `accepted`, `below_threshold`, `low_detected_genes` and `no_mapped_umi`. A cell without mapped counts has no probability score.

Use `--scratch DIR` on the build command to select the volume for temporary streams. Existing model directories are never overwritten. Set `ROOTCELL_MODEL` or pass `--model` on each annotation call. In an empty working directory the default model path is `rootcell-model`. Run the extended tests with `python -m unittest discover -s rootcell-annotate/tests` after setting `ROOTCELL_MODEL` to the rebuilt model directory.

The [source manifest](src/rootcell_annotate/settings/studies.json) lists each direct scPlantDB URL, both archive and decompressed SHA-256 digests, and included library accessions with expected totals. If downloading manually, keep the nine original `.h5ad.gz` files together under their original names. Use `python -m rootcell_annotate.fetch --data ../scplantdb --verify-only` to check them offline. The builder reads the archives directly and checks the extracted byte streams as well. Follow the data provider's terms. No training weights, cell-level reference files or query data are distributed.

## Input and output

Supply unnormalized, nonnegative integer UMI counts with the full gene axis. For a 10x directory use features by cells in matrix.mtx, features.tsv (or genes.tsv) and barcodes.tsv, optionally gzipped. The first feature column must contain AGI identifiers. Only Gene Expression features are used. For H5AD use cells by genes in layers/counts or X. Select another layer with `--layer`, including `--layer raw` for raw.X, and use `--gene-column` if var_names do not contain AGI IDs. Confirm count provenance first. Integer-valued transformed data can evade numerical checks.

After removing numeric version suffixes, mapped loci must be unique. At least 70% of the input names, 70% of the 32,241-locus catalog and 80% of the 2,000 selected loci must match. These overlap checks are technical safeguards. The tab-separated output gives the tissue, confidence, mapped UMI count, detected loci and decision reason in original cell order. The JSON summary gives QC totals and model digests. Predicted class frequencies cannot measure true tissue-specific acceptance without independent labels.

## Fixed rule

The builder reconstructs eligible rows from raw/X, obs/Celltype and sample identifiers in the nine files. For repeated barcodes within a physical SRP235541 library it removes conflicting source labels and keeps the larger raw count total, breaking ties by source identifier. It keeps cells with at least 200 detected AGI loci, orders them by study, library and barcode, and scales by 10,000 divided by the total count across mapped loci. It takes log1p, centers and scales the fixed features with training statistics and clips to [−10, 10].

One six-class LightGBM 4.7.0 fit uses all 261,139 cells, eight CPU threads, seed 20261222 and 200 boosting rounds (1,200 trees). [The fixed rule](src/rootcell_annotate/settings/rule.json) records the temperature 1.464548329032707 and inclusive cutoff 0.7071936500283538 on the maximum softmax probability. Temperature minimized the study-equal negative log likelihood on the nine held-out studies. The cutoff includes all ties at the first score reaching 90% study-equal acceptance in those predictions. Query cells must also have at least 200 detected loci. The all-study fit contributed no benchmark result.

To reproduce the reference model on the same platform, compare its native SHA-256 with `7fa3f6aece86781956965d08e7ecb4d63c9c9050fefe3e41d713f0f4ca7c5f7c`. Other platforms or numerical libraries may give different floating-point results.
