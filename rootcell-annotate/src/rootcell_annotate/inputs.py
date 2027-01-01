"""Input adapters and fail-closed checks for raw, nonnegative integer UMI counts."""
from pathlib import Path
import csv
import gzip
import inspect
import re
import numpy as np
from scipy import sparse
from scipy.io import mmread


def table(directory, *names):
    for name in names:
        for suffix in (".gz", ""):
            path = directory / (name + suffix)
            if path.is_file():
                return path
    raise ValueError(f"Missing {names[0]} or compressed equivalent in {directory}")


def fields(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.reader(f, delimiter="\t") if r]


def validate_values(values):
    if values.dtype.kind not in "iuf":
        raise ValueError("Expected numeric raw integer UMI counts.")
    for start in range(0, values.size, 1_000_000):
        block = values[start:start+1_000_000]
        if (not np.isfinite(block).all() or np.any(block < 0) or np.any(block >= 2**31)
                or (block.dtype.kind == "f" and not np.equal(block, np.floor(block)).all())):
            raise ValueError("Use raw nonnegative integer UMI counts. Fractional, scaled, negative or nonfinite values are invalid.")


def counts(x):
    if not sparse.issparse(x):
        x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError("Expected a two-dimensional count matrix.")
        validate_values(x.ravel())
        x = sparse.csr_matrix(x)
    else:
        validate_values(x.data)
    x = sparse.csr_matrix(x.astype(np.int64, copy=False))
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    validate_values(x.data)
    if not x.nnz:
        raise ValueError("All count entries are zero.")
    totals = np.asarray(x.sum(axis=1)).ravel()
    positive = totals[totals > 0]
    if len(positive) >= 3 and positive[0] in {1000, 10000, 100000, 1000000} and np.all(positive == positive[0]):
        raise ValueError("All cell totals are identical at a normalization target. Supply raw UMI counts.")
    return x


def read_input(path: Path, layer=None, gene_column=None):
    if path.is_dir():
        if layer or gene_column:
            raise ValueError("--layer and --gene-column apply to h5ad only.")
        features = fields(table(path, "features.tsv", "genes.tsv"))
        barcodes = [r[0] for r in fields(table(path, "barcodes.tsv"))]
        options = {"spmatrix": True} if "spmatrix" in inspect.signature(mmread).parameters else {}
        matrix = mmread(table(path, "matrix.mtx"), **options)
        if matrix.shape != (len(features), len(barcodes)):
            raise ValueError("10x matrices must have features in rows and barcodes in columns.")
        # Check entries before conversion to CSR, including duplicate coordinates.
        matrix = counts(matrix.T)
        keep = [j for j, row in enumerate(features) if len(row) < 3 or row[2] == "Gene Expression"]
        matrix = matrix[:, keep]
        genes = [features[j][0] for j in keep]
        source = "10x"
    elif path.is_file() and path.suffix.lower() == ".h5ad":
        import anndata as ad
        data = ad.read_h5ad(path)
        choice = layer or ("counts" if "counts" in data.layers else "X")
        var = data.var
        if choice == "raw":
            if data.raw is None:
                raise ValueError("No raw.X in this h5ad.")
            x, var = data.raw.X, data.raw.var
            source = "raw.X"
        elif choice == "X":
            x = data.X
            source = "X"
        elif choice in data.layers:
            x = data.layers[choice]
            source = "layers/" + choice
        else:
            raise ValueError(f"Missing count layer {choice!r}.")
        if gene_column and gene_column not in var:
            raise ValueError(f"Unknown gene column {gene_column!r}.")
        genes = list(var[gene_column] if gene_column else var.index)
        barcodes = list(data.obs_names)
        matrix = counts(x)
    else:
        raise ValueError("Expected a 10x Matrix Market directory or an h5ad file.")
    if not len(genes) or not len(barcodes) or matrix.shape != (len(barcodes), len(genes)):
        raise ValueError("No usable cells or gene expression features.")
    if len(set(barcodes)) != len(barcodes) or any(not str(b).strip() or re.search(r"[\r\n\t]", str(b)) for b in barcodes):
        raise ValueError("Cell identifiers must be nonempty and unique, without tabs or newlines.")
    return matrix, barcodes, genes, source


def align(matrix, genes, lock):
    catalog = lock["catalog"]
    index = {g: j for j, g in enumerate(catalog)}
    names = [re.sub(r"\.\d+$", "", str(g).strip().upper()) for g in genes]
    matched = [i for i, g in enumerate(names) if g in index]
    dest = [index[names[i]] for i in matched]
    if len(set(dest)) != len(dest):
        raise ValueError("Duplicate AGI loci after stripping version suffixes. Sum raw counts by locus before annotation.")
    features = np.asarray([index[g] for g in lock["features"]], dtype=np.int32)
    feature_n = len(set(features).intersection(dest))
    coverage = dict(input_genes=len(genes), matched_agi=len(matched), matched_fraction=len(matched)/len(genes),
                    catalog_fraction=len(matched)/len(catalog), matched_model_genes=feature_n,
                    model_gene_fraction=feature_n/len(features))
    if (min(coverage["matched_fraction"], coverage["catalog_fraction"]) < lock["min_catalog_fraction"]
            or coverage["model_gene_fraction"] < lock["min_feature_fraction"]):
        raise ValueError(f"Insufficient AGI overlap ({len(matched)}/{len(genes)} input loci, "
                         f"{feature_n}/{len(features)} model loci). Use unfiltered Arabidopsis gene IDs and raw UMI counts.")
    projection = sparse.csr_matrix((np.ones(len(dest), np.int64), (matched, dest)),
                                   shape=(len(genes), len(catalog)))
    x = matrix @ projection
    x.sort_indices()
    if not x.nnz:
        raise ValueError("No UMIs mapped to the AGI catalog.")
    return x, features, coverage
