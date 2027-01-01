"""Reconstruct the six-tissue cohort from the nine public scPlantDB releases."""
import gzip
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from .preprocess import require

SETTINGS = Path(__file__).with_name("settings")
STUDIES = json.loads((SETTINGS / "studies.json").read_bytes())
TISSUE = json.loads((SETTINGS / "labels.json").read_bytes())
RULE = json.loads((SETTINGS / "rule.json").read_bytes())
CATALOG = (SETTINGS / "catalog.txt").read_text("ascii").splitlines()
FEATURES = (SETTINGS / "features.txt").read_text("ascii").splitlines()
AGI = {name: i for i, name in enumerate(CATALOG)}
PANEL = np.array([AGI[g] for g in FEATURES], dtype=np.int32)
require(len(AGI) == len(CATALOG) == 32241 and len(PANEL) == 2000 and
        np.all(np.diff(PANEL) > 0), "Inconsistent gene lists")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive_path(folder, spec):
    return Path(folder) / (spec["study"] + ".h5ad.gz")


@contextmanager
def source(folder, spec, scratch=None):
    """Keep a single decompressed study open and verify both digests."""
    path = archive_path(folder, spec)
    require(path.stat().st_size == spec["bytes"] and sha(path) == spec["sha256"],
            f"Source mismatch for {path.name}")
    free = shutil.disk_usage(scratch or tempfile.gettempdir()).free
    require(free > spec["unpacked"] + 2 * 2**30, "Insufficient scratch space")
    with tempfile.TemporaryFile(dir=scratch) as tmp:
        h = hashlib.sha256()
        with gzip.open(path, "rb") as stream:
            while block := stream.read(4 * 2**20):
                tmp.write(block)
                h.update(block)
        require(tmp.tell() == spec["unpacked"] and h.hexdigest() == spec["h5ad_sha256"],
                f"Decompression mismatch for {path.name}")
        tmp.seek(0)
        with h5py.File(tmp, "r", rdcc_nbytes=4 * 2**20) as data:
            yield data


def column(obs, name):
    a = obs[name]
    if isinstance(a, h5py.Group):
        code = a["codes"][:]
        require(code.min() >= 0, f"Missing {name}")
        return a["categories"].asstr()[:][code]
    return a.asstr()[:] if a.dtype.kind in "OSU" else a[:]


def candidates(obs, spec):
    """Order by accession and complete barcode, collapsing duplicate library entries."""
    names = column(obs, "_index")
    labels = column(obs, "Celltype")
    depth = column(obs, "nCount_RNA")
    chosen, conflicts = {}, set()
    for i, name in enumerate(names):
        ident, barcode = name.split("@@_", 1)
        library = ident.split("-", 1)[0]
        if library not in spec["libraries"]:
            continue
        key = library, barcode
        row = (-int(depth[i]), ident, i)
        if key in chosen:
            require(spec["study"] == "SRP235541", "Repeated barcode within library")
            if labels[chosen[key][2]] != labels[i]:
                conflicts.add(key)
            row = min(chosen[key], row)
        chosen[key] = row
    return {row[2]: (key, RULE["classes"].index(TISSUE[labels[row[2]]]))
            for key, row in chosen.items()
            if key not in conflicts and labels[row[2]] in TISSUE}


def batches(data, spec):
    """Read raw counts in source order. Retain the full AGI denominator."""
    eligible = candidates(data["obs"], spec)
    x = data["raw/X"]
    ptr = x["indptr"][:].astype(np.int64)
    names = data["raw/var/_index"].asstr()[:]
    mapping = np.array([AGI.get(g, -1) for g in names], np.int32)
    require(x.attrs["encoding-type"] == "csr_matrix" and
            ptr[-1] == len(x["data"]) == len(x["indices"]), "Expected CSR counts")
    ids = np.array(sorted(eligible), dtype=np.int32)
    a = 0
    values, indices = x["data"], x["indices"]
    while a < len(ids):
        start = int(ids[a])
        b = int(np.searchsorted(ids, start + 192))
        end = int(ids[b-1]) + 1
        sl = slice(ptr[start], ptr[end])
        v = values[sl]
        ix = mapping[indices[sl]]
        counts = v.astype(np.int32)
        require(np.array_equal(counts, v) and counts.min() > 0, "Invalid raw counts")
        counts[ix < 0] = 0
        ix[ix < 0] = 0
        offsets = (ptr[start:end+1] - ptr[start]).astype(np.int32)
        mat = csr_matrix((counts, ix, offsets), shape=(end-start, len(AGI)))[ids[a:b]-start]
        mat.eliminate_zeros()
        mat.sum_duplicates()
        mat.sort_indices()
        ok = np.diff(mat.indptr) >= 200
        selected = ids[a:b][ok]
        if len(selected):
            block = mat[ok]
            totals = block.sum(axis=1, dtype=np.int64).A1
            yield selected, [eligible[i] for i in selected], block, totals
        a = b


def validate_counts(keys, spec):
    require(Counter(key[0] for key in keys) == spec["libraries"] and len(set(keys)) == len(keys),
            "Library counts or barcode uniqueness failed for " + spec["study"])
