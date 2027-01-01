"""Bounded-memory access to the authenticated AGI counts."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler
from skmisc.loess import loess

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
GENES = 32241
SEED = 20261222
STUDIES = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
LABELS = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele")
ROW_HASH = "8f39090de6ba07e09db8f9769a4ce678e6f476e9f4e39ce08cb3bec349881d92"


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verify():
    record = json.loads((DATA / "verified.json").read_text())
    if record["rows"] != ROW_HASH or sha(DATA / "closed.csv") != ROW_HASH:
        raise ValueError("Cohort identity")
    if tuple(record["studies"]) != STUDIES or tuple(record["classes"]) != LABELS:
        raise ValueError("Study or label order")
    with (ROOT / "configs/agi_exports.csv").open() as f:
        expected = {r["file"]:r["sha256"] for r in csv.DictReader(f)}
    for study in STUDIES:
        name = study + ".bin"
        if sha(DATA / name) != expected[name]:
            raise ValueError("Counts changed: " + study)


def split(study, label, outer, tissue, inner):
    if outer not in range(4) or tissue not in range(6) or inner not in range(-1,4) or inner == outer:
        raise ValueError("Invalid fold")
    train = (study != outer) & (study != inner) & (label != tissue)
    query = (study == outer) if inner == -1 else ((study == inner) & (label != tissue))
    if np.any(train & query) or not query.any() or set(label[train]) != set(range(6)) - {tissue}:
        raise ValueError("Invalid split or missing class")
    return np.flatnonzero(train), np.flatnonzero(query)


class Cohort:
    def __init__(self):
        if sha(DATA / "closed.csv") != ROW_HASH:
            raise ValueError("Cohort changed")
        with (DATA / "closed.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        self.study = np.array([STUDIES.index(r["study"]) for r in rows])
        self.label = np.array([LABELS.index(r["canonical_label"]) for r in rows])
        self.start, self.size, self.total = [
            np.array([int(r[col]) for r in rows]) for col in ("start","agi_n","agi_umi")]

    def blocks(self, rows):
        if not len(rows) or len(np.unique(self.study[rows])) != 1:
            raise ValueError("Expected a nonempty single-study subset")
        path = DATA / (STUDIES[self.study[rows[0]]] + ".bin")
        source = np.memmap(path, dtype="<i4", mode="r").reshape(-1, 2)
        for i in range(0, len(rows), 512):
            indices = rows[i:i + 512]
            offsets = np.r_[0, np.cumsum(self.size[indices])].astype(np.int32)
            pairs = np.empty((int(offsets[-1]), 2), dtype=np.int32)
            for k, r in enumerate(indices):
                pairs[offsets[k]:offsets[k+1]] = source[self.start[r]:self.start[r]+self.size[r]]
            x = csr_matrix((pairs[:,1].astype(np.float32), pairs[:,0].copy(), offsets),
                           shape=(len(indices), GENES))
            if not np.array_equal(np.add.reduceat(x.data, offsets[:-1], dtype=np.float64), self.total[indices]):
                raise ValueError("AGI total mismatch")
            yield indices, x

    def variance(self, rows):
        """Seurat v3 normalized variance for one training study, in sparse blocks."""
        n = len(rows)
        total, sq = np.zeros((2, GENES))
        for _, x in self.blocks(rows):
            a = x.data.astype(np.float64)
            total += np.bincount(x.indices, a, minlength=GENES)
            sq += np.bincount(x.indices, a*a, minlength=GENES)
        mu = total / n
        v = (sq / n - mu**2) * (n / (n - 1))
        use = v > 0
        fit = loess(np.log10(mu[use]), np.log10(v[use]), span=.3, degree=2)
        fit.fit()
        sd = np.ones(GENES)
        sd[use] = np.sqrt(10 ** fit.outputs.fitted_values)
        cap = mu + sd * np.sqrt(n)
        for _, x in self.blocks(rows):
            high = x.data > cap[x.indices]
            j = x.indices[high]
            a = x.data[high].astype(np.float64)
            total += np.bincount(j, cap[j]-a, minlength=GENES)
            sq += np.bincount(j, cap[j]**2-a**2, minlength=GENES)
        return (n*mu**2 + sq - 2*total*mu) / ((n-1)*sd**2)

    def features(self, train):
        batches = [train[self.study[train] == s] for s in np.unique(self.study[train])]
        values = np.stack([self.variance(b) for b in batches])
        ranks = np.argsort(np.argsort(-values, axis=1), axis=1)
        hits = (ranks < 2000).sum(axis=0)
        medians = np.ma.median(np.ma.masked_greater_equal(ranks, 2000), axis=0).filled(np.inf)
        return np.sort(np.lexsort((-hits, medians))[:2000])

    def transform(self, rows, genes):
        out = np.empty((len(rows), len(genes)), dtype=np.float32)
        for study in np.unique(self.study[rows]):
            sub = rows[self.study[rows] == study]
            for idx, counts in self.blocks(sub):
                block = counts[:, genes].toarray()
                block *= np.float32(10000) / self.total[idx, None].astype(np.float32)
                out[np.searchsorted(rows, idx)] = np.log1p(block)
        return out

    def prepare(self, train, query):
        if np.intersect1d(self.study[train], self.study[query]).size:
            raise ValueError("Overlapping studies")
        genes = self.features(train)
        x = self.transform(train, genes)
        scaler = StandardScaler()
        for i in range(0, len(x), 512):
            scaler.partial_fit(x[i:i + 512])
        q = self.transform(query, genes)
        for a in (x, q):
            a -= scaler.mean_
            a /= scaler.scale_
            np.clip(a, -10, 10, out=a)
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite features")
        return x, q, dict(genes=genes, mean=scaler.mean_, scale=scaler.scale_)
