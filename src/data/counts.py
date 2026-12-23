"""Stream and check the three nominated GEO count releases, one library at a time."""
from __future__ import annotations

import csv
import gzip
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

import numpy as np
import pandas as pd

from src.data.inspect_inputs import require

TAIR = re.compile(r"^AT[1-5MC]G[0-9]{5}$")
BARCODE = re.compile(r"^[ACGT]{16}-[1-9]\d*$")


def ordered_csc(i, j, values, genes, cells):
    """Validate coordinates and convert to gene-by-cell CSC."""
    require(len(i) == len(j) == len(values) > 0, "empty sparse array")
    require(0 <= i.min() and i.max() < genes and 0 <= j.min() and j.max() < cells, "coordinate out of range")
    if (np.diff(j) < 0).any() or ((np.diff(j) == 0) & (np.diff(i) < 0)).any():
        order = np.lexsort((i, j))
        i, j, values = i[order], j[order], values[order]
    pointers = np.r_[0, np.bincount(j, minlength=cells).cumsum()]
    return pointers, i, values


def check_matrix(genes, cells, ptr, idx, data):
    require(len(genes) == len(set(genes)) and all(genes), "ambiguous gene IDs")
    require(len(cells) == len(set(cells)) and all(map(BARCODE.fullmatch, cells)), "ambiguous barcode")
    require(len(ptr) == len(cells)+1 and ptr[0] == 0 and ptr[-1] == len(idx) == len(data) > 0,
            "matrix size mismatch")
    require(all(np.issubdtype(a.dtype, np.integer) for a in (ptr, idx, data)), "non-integer matrix")
    require(np.all(np.diff(ptr) >= 0), "decreasing offsets")
    require(idx.min() >= 0 and idx.max() < len(genes), "bad gene coordinate")
    require(data.min() > 0 and data.max() <= 2**31-1, "stored entries must be positive int32 counts")
    delta = np.diff(idx)
    delta[np.unique(ptr[1:-1][(ptr[1:-1]>0) & (ptr[1:-1]<len(idx))])-1] = 1
    require((delta > 0).all(), "duplicate or unordered gene index within a cell")
    return dict(genes=len(genes), cells=len(cells), nnz=len(data),
                zeros_fraction=round(1 - len(data)/(len(genes)*len(cells)), 8),
                empty_genes=int((np.bincount(idx, minlength=len(genes)) == 0).sum()),
                empty_cells=int((np.diff(ptr) == 0).sum()), total_umi=int(data.sum(dtype=np.int64)),
                max_entry=int(data.max()), exact_tair=sum(bool(TAIR.fullmatch(g)) for g in genes))


def mtx_libraries(path):
    rows = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if len(parts) != 4 or parts[1:3] != ["filtered_gene_bc_matrices", "TAIR10"]:
                continue
            library, name = parts[0], parts[-1]
            sub = rows.setdefault(library, {})
            with archive.extractfile(member) as stream:
                if name in {"genes.tsv", "barcodes.tsv"}:
                    sub[name] = [line.split("\t")[0] for line in stream.read().decode().splitlines()]
                elif name == "matrix.mtx":
                    require(stream.readline().split() ==
                            b"%%MatrixMarket matrix coordinate integer general".split(), "unexpected MTX type")
                    line = stream.readline()
                    while line.startswith(b"%"):
                        line = stream.readline()
                    ng, nc, nz = map(int, line.split())
                    genes, cells = sub["genes.tsv"], sub["barcodes.tsv"]
                    require((ng,nc) == (len(genes), len(cells)), "MTX / TSV disagreement")
                    frame = pd.read_csv(stream, sep=r"\s+", header=None, dtype=np.int64,
                                        na_filter=False, compression=None)
                    require(frame.shape == (nz,3), "MTX row or column count")
                    i, j, values = frame.to_numpy().T
                    ptr, idx, data = ordered_csc(i-1,j-1,values,ng,nc)
                    yield library, genes, cells, ptr, idx, data, {"genome":"TAIR10"}
                    del frame, i, j, values, ptr, idx, data


def csv_libraries(path):
    # The first field is a row name. Keep the original two GEM suffixes.
    with gzip.open(path,"rt",encoding="utf-8-sig") as src:
        header = next(csv.reader(src))
    require(header[0]=="" and len(set(header))==len(header), "ambiguous WT header")
    cells, genes = header[1:], []
    ii, jj, vv = [], [], []
    for chunk in pd.read_csv(path, header=None, skiprows=1, index_col=0, chunksize=512,
                             dtype={i:np.int32 for i in range(1,len(header))}, na_filter=False):
        a = chunk.to_numpy()
        require(a.shape[1]==len(cells) and np.issubdtype(a.dtype,np.integer) and a.min()>=0,
                "non-integer count")
        i,j = np.nonzero(a)
        ii.append((i + len(genes)).astype(np.int32))
        jj.append(j.astype(np.int32))
        vv.append(a[i,j])
        genes.extend(chunk.index.tolist())
    i, j, vals = map(np.concatenate, (ii,jj,vv))
    del ii, jj, vv
    suffixes = np.array([bc.split("-")[-1] for bc in cells])
    require(set(suffixes)=={"1","2"}, "unexpected GEM group in WT table")
    for suffix in ("1","2"):
        col = np.flatnonzero(suffixes==suffix)
        mask = suffixes[j] == suffix
        ptr, idx, data = ordered_csc(i[mask],np.searchsorted(col,j[mask]),vals[mask],len(genes),len(col))
        yield "WT_GEM_"+suffix, genes, [cells[c] for c in col], ptr, idx, data, {"genome":"TAIR10"}


def h5_libraries(path, work):
    rscript = os.environ.get("ROOTCELL_RSCRIPT") or shutil.which("Rscript")
    require(rscript, "Set ROOTCELL_RSCRIPT to a local Rscript with rhdf5")
    with tarfile.open(path, "r|") as archive:
        for member in archive:
            if not member.isfile():
                continue
            m = re.fullmatch(r"(GSM\d+)_(BDR\d+)_filtered_gene_bc_matrices\.h5", member.name)
            require(m, "unknown H5 file")
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                d = Path(tmp)
                with archive.extractfile(member) as src, (d/"matrix.h5").open("xb") as dst:
                    shutil.copyfileobj(src,dst)
                subprocess.run([rscript, "--vanilla", str(Path(__file__).with_name("read_10x.R")),
                                str(d/"matrix.h5"), str(d), m[2]], check=True)
                genes,cells,info = [(d/key).read_text(encoding="utf-8").splitlines()
                                    for key in ("genes","barcodes","info")]
                shape,ptr,idx,data = [np.fromfile(d/k, dtype="<i4") for k in ("shape","indptr","indices","data")]
                require(tuple(shape)==(len(genes),len(cells)), "invalid H5 dimensions")
                require(len(ptr)==len(cells)+1 and ptr[0]==0 and ptr[-1]==len(data)==len(idx)
                        and (np.diff(ptr)>=0).all(), "invalid H5 pointers")
                reordered = 0
                for start, end in zip(ptr[:-1],ptr[1:]):
                    row = idx[start:end]
                    if np.any(np.diff(row)<0):
                        order = np.argsort(row)
                        idx[start:end] = row[order]
                        data[start:end] = data[start:end][order]
                        reordered += 1
                yield m[2], genes, cells, ptr, idx, data, dict(geo_sample=m[1], genome=info[0],
                    cells_with_reordered_indices=reordered,
                    chemistry=info[1], R=info[2], rhdf5=info[3])
