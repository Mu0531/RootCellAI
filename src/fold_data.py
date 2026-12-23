"""Load ID-keyed CSR rows and fit training-only Seurat v3 and standardization."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .runtime import require

N_FEATURES = 32241
N_HVG = 2000
FIELDS = {"ids", "studies", "starts", "lengths", "totals"}


def read_packet(path, *, train):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == (FIELDS | {"y"} if train else FIELDS), "Packet field mismatch")
        p = {k: z[k] for k in z.files}
    n = len(p["ids"])
    require(n > 0 and all(v.shape == (n,) for v in p.values()), "Packet size")
    require(len(np.unique(p["ids"])) == n, "Duplicate IDs")
    require((p["starts"] >= 0).all() and (p["lengths"] > 0).all() and
            (p["totals"] > 0).all(), "Invalid row pointers or UMI")
    if train:
        require(p["y"].dtype == np.int64 and np.bincount(p["y"], minlength=6).min() >= 10,
                "Training support")
    return p


def check_scope(allowed, excluded, **stages):
    require(len(set(allowed)) == len(allowed) and len(set(excluded)) == len(excluded)
            and not set(allowed).intersection(excluded), "Cross-fold or duplicate IDs")
    for stage, observed in stages.items():
        require(np.array_equal(observed, allowed), f"{stage} fit scope or order mismatch")


@dataclass
class Counts:
    ids: np.ndarray
    studies: np.ndarray
    totals: np.ndarray
    matrix: csr_matrix


def read_counts(packet, source, width=N_FEATURES):
    ends = np.cumsum(packet["lengths"], dtype=np.int64)
    require(ends[-1] < 2**31, "CSR capacity")
    indptr = np.r_[0, ends].astype(np.int32)
    indices = np.empty(ends[-1], dtype=np.int32)
    values = np.empty(ends[-1], dtype=np.int32)
    # The frozen export interleaves zero-based column numbers with raw AGI counts.
    for study in np.unique(packet["studies"]):
        require(str(study).isalnum(), "Invalid study")
        rows = np.flatnonzero(packet["studies"] == study)
        with (source / f"{study}.bin").open("rb") as stream:
            for i in rows[np.argsort(packet["starts"][rows], kind="stable")]:
                lo, hi = indptr[i:i + 2]
                size = int(hi - lo) * 8
                stream.seek(int(packet["starts"][i]) * 8)
                pairs = np.frombuffer(stream.read(size), dtype="<i4").reshape(-1, 2)
                require(len(pairs) == hi - lo, "Truncated sparse row")
                indices[lo:hi], values[lo:hi] = pairs.T
    require(0 <= indices.min() and indices.max() < width and values.min() > 0, "Invalid counts")
    require(np.array_equal(np.add.reduceat(values, indptr[:-1], dtype=np.int64), packet["totals"]),
            "AGI UMI mismatch")
    x = csr_matrix((values, indices, indptr), shape=(len(ends), width), copy=False)
    x.sort_indices()
    require(x.has_canonical_format, "Noncanonical sparse row")
    return Counts(packet["ids"], packet["studies"], packet["totals"], x)


def select_features(counts, train_ids, exclude=()):
    check_scope(train_ids, [], hvg=counts.ids)
    import anndata as ad
    import scanpy as sc
    columns = np.arange(counts.matrix.shape[1])
    if len(exclude):
        columns = np.setdiff1d(columns, exclude)
        require(len(columns) >= N_HVG and len(columns) + len(exclude) == counts.matrix.shape[1],
                "Invalid deletion set")
    data = ad.AnnData(counts.matrix[:, columns] if len(exclude) else counts.matrix)
    data.obs["study"] = counts.studies
    batch = "study" if len(np.unique(counts.studies)) > 1 else None
    sc.pp.highly_variable_genes(data, n_top_genes=N_HVG, flavor="seurat_v3",
                               batch_key=batch, check_values=True)
    selected = np.flatnonzero(data.var["highly_variable"].to_numpy())
    require(len(selected) == N_HVG, "Unexpected HVG count")
    selected = columns[selected]
    require(not np.intersect1d(selected, exclude).size, "Excluded input")
    return selected


def normalized(counts, selected):
    out = np.empty((len(counts.ids), len(selected)), dtype=np.float32)
    for start in range(0, len(out), 512):
        sl = slice(start, start + 512)
        # Normalization denominators always cover the full AGI space.
        block = counts.matrix[sl][:, selected].astype(np.float32).toarray()
        block *= np.float32(10000) / counts.totals[sl, None].astype(np.float32)
        np.log1p(block, out=out[sl])
    return out


def apply_scaler(x, mean, scale):
    x -= mean
    x /= scale
    np.clip(x, -10, 10, out=x)
    require(np.isfinite(x).all(), "Non-finite transform")
    return x


def preprocess(counts, train_ids, exclude=()):
    from sklearn.preprocessing import StandardScaler
    selected = select_features(counts, train_ids, exclude)
    check_scope(train_ids, [], scaler=counts.ids)
    x = normalized(counts, selected)
    # Population SD. StandardScaler uses a unit divisor for constant columns.
    scaler = StandardScaler()
    for start in range(0, len(x), 512):
        scaler.partial_fit(x[start:start + 512])
    state = dict(hvg=selected, mean=scaler.mean_, scale=scaler.scale_,
                 hvg_ids=counts.ids.copy(), scaler_ids=counts.ids.copy())
    return apply_scaler(x, state["mean"], state["scale"]), state


def transform(counts, state):
    check_scope(state["hvg_ids"], counts.ids, scaler=state["scaler_ids"])
    return apply_scaler(normalized(counts, state["hvg"]), state["mean"], state["scale"])
