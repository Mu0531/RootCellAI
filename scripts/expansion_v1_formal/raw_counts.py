"""Ordered, label-isolated access to raw H5AD integer counts, without a feature cache."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gzip
import hashlib

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from skmisc.loess import loess
from sklearn.preprocessing import StandardScaler

from common import (A, B, ORDER, TISSUES, DIRECTIONS, ROOT, PRE, ADM, MAN_SHA, MIB, guard, load,
                    now, rel, require, sha, table, validate_anchor, writable)

WIDTH = 32241
BATCH = 512
READ_ROWS = 192
HEADER = (b"ordinal,study_order,study,SRX,barcode,GSM,cell_key,source_row,selection_row,tissue,"
          b"agi_n,agi_umi,profile_sha256,condition_mask,copilot_retained")


def project(line, pos, excluded):
    """Only the training branch decodes the tissue field. No obs table is read from H5AD."""
    require(b'"' not in line and line.count(b",") == 14, "Unexpected CSV quoting")
    front = line.split(b",", 9)[:9]
    index = int(front[1])
    require(int(front[0]) == pos and 0 <= index < 9 and front[2] == ORDER[index].encode(), "Ordinal")
    tissue = -1
    if ORDER[index] not in excluded:
        tissue = TISSUES.index(line.split(b",", 10)[9].decode("ascii"))
    n, total, sig = line.rsplit(b",", 5)[1:4]
    require(int(n) >= 200 and int(total) > 0 and len(sig) == 64, "Invalid cell metadata")
    return (index, front[3], front[4]), int(front[7]), tissue, int(n), int(total), sig


def canonical(values, indices, ptr, keep, agi):
    require(np.all(values > 0) and np.all(values < 2**31) and np.all(indices >= 0)
            and np.all(indices < len(agi)), "Raw range")
    v = values.astype(np.int32)
    require(np.array_equal(v, values), "Noninteger UMI")
    cols = agi[indices]
    drop = cols < 0
    cols[drop] = 0
    v[drop] = 0
    x = csr_matrix((v, cols, ptr), shape=(len(ptr)-1, WIDTH))
    x = x[keep]
    x.eliminate_zeros()
    x.sum_duplicates()
    x.sort_indices()
    require(x.has_canonical_format and np.all(x.data > 0), "Canonical integer sparse matrix")
    return x


def check_rows(x, data, ids):
    counts = np.diff(x.indptr)
    sums = np.add.reduceat(x.data, x.indptr[:-1], dtype=np.int64)
    require(np.array_equal(counts, data.n[ids]) and np.array_equal(sums, data.total[ids]), "All-AGI sums")
    pairs = np.empty((x.nnz, 2), dtype="<i4")
    pairs[:, 0], pairs[:, 1] = x.indices, x.data
    raw = memoryview(pairs).cast("B")
    for idx, a, b in zip(ids, x.indptr, x.indptr[1:]):
        require(hashlib.sha256(raw[8*int(a):8*int(b)]).hexdigest().encode() == data.profiles[idx],
                "Raw profile drift")
    return sums


def caps(total, sq, n):
    mu = total / n
    var = (sq / n - mu**2) * (n / (n-1))
    use = var > 0
    reg = loess(np.log10(mu[use]), np.log10(var[use]), span=.3, degree=2)
    reg.fit()
    sd = np.ones(WIDTH)
    sd[use] = np.sqrt(10 ** reg.outputs.fitted_values)
    return mu, sd, mu + sd * np.sqrt(n)


def selected(values):
    ranks = np.argsort(np.argsort(-values, axis=1), axis=1)
    hits = (ranks < 2000).sum(axis=0)
    medians = np.ma.median(np.ma.masked_greater_equal(ranks, 2000), axis=0).filled(np.inf)
    return np.sort(np.lexsort((-hits, medians))[:2000]).astype(np.int32)


def logged(x, genes, totals):
    block = x[:, genes].toarray(order="C").astype(np.float32)
    block *= np.float32(10000) / totals[:, None].astype(np.float32)
    np.log1p(block, out=block)
    return block


def fit_scale(x,n):
    """Disjoint feature panels retain the original 512-row incremental order."""
    def panel(sl):
        scaler = StandardScaler()
        for j in range(0, len(x), BATCH):
            scaler.partial_fit(np.ascontiguousarray(x[j:j+BATCH, sl]))
        return scaler.mean_, scaler.scale_

    with ThreadPoolExecutor(max_workers=n) as pool:
        panels = list(pool.map(panel, (slice(i*2000//n,(i+1)*2000//n) for i in range(n))))
    return {name: np.concatenate(arrays) for name, arrays in zip(("mean", "scale"), zip(*panels))}


def standardize(x, state,n):
    def apply(i):
        a = x[i:i+BATCH]
        a -= state["mean"]
        a /= state["scale"]
        np.clip(a, -10, 10, out=a)
        require(np.isfinite(a).all(), "Nonfinite inputs")

    with ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(apply, range(0, len(x), BATCH)))
    return x
