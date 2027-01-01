"""Training-only expression strata and exact original-HVG matching for gene controls."""
from dataclasses import dataclass
from pathlib import Path
import hashlib

from guard import OLD, require, sha, read
from rootcellai import controls as cc
import numpy as np

TARGET = (554, 496, 490, 540)
SEED = 20261227
NBINS = 21


@dataclass(frozen=True)
class Pool:
    first: int
    last: int
    need: int
    avail: int

    @property
    def spare(self):
        return self.avail - self.need

    @property
    def key(self):
        return str(self.first) if self.first == self.last else f"{self.first}-{self.last}"


def coarsen(need, avail):
    """Process the lowest deficient interval first. Keep all merged intervals contiguous."""
    require(len(need) == len(avail) and min(*need, *avail) >= 0, "Invalid histograms")
    require(sum(need) <= sum(avail), "Not enough genes in this HVG layer")
    pools = [Pool(i, i, int(n), int(a)) for i, (n, a) in enumerate(zip(need, avail))]
    events = []
    while True:
        i = next((i for i, p in enumerate(pools) if p.spare < 0), None)
        if i is None:
            return pools, events
        adjacent = []
        for step in (-1, 1):
            for j in range(i+step, len(pools) if step == 1 else -1, step):
                if pools[j].avail:
                    adjacent.append(j)
                    break
        require(adjacent, "No eligible adjacent interval")
        j = max(adjacent, key=lambda x: (pools[x].spare, -pools[x].first))
        low, high = sorted((i, j))
        section = pools[low:high+1]
        joined = Pool(section[0].first, section[-1].last, sum(p.need for p in section),
                      sum(p.avail for p in section))
        a, b = pools[i], pools[j]
        events.append(dict(step=len(events)+1, deficit_bin=a.key, deficit_need=a.need,
                           deficit_avail=a.avail, neighbor=b.key, neighbor_need=b.need,
                           neighbor_avail=b.avail, merged=joined.key, need=joined.need,
                           avail=joined.avail, spare=joined.spare))
        pools[low:high+1] = [joined]


def digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


class TrainingStrata:
    def __init__(self, fold):
        self.fold = fold
        self.split = cc.OUTER[fold]
        path = OLD / f"{self.split}-full-mlp.npz"
        require(sha(path) == read(path.with_suffix(".json"))["sha256"], "Reference checksum")
        with np.load(path, allow_pickle=False) as z:
            ref = z["genes"]
            require(not z["excluded"].size, "Nonempty reference exclusion")
            with np.load(cc.PLAN/"splits.npz", allow_pickle=False) as split:
                require(np.array_equal(z["train"], np.flatnonzero(split[self.split] == 0)),
                        "Reference training rows")
        require(len(ref) == len(np.unique(ref)) == 2000 and ref.min() >= 0 and ref.max() < cc.GENES,
                "Invalid HVG membership")
        self.hvg = np.zeros(cc.GENES, dtype=bool)
        self.hvg[ref] = True
        with np.load(cc.PLAN/"training_means.npz", allow_pickle=False) as z:
            self.mean, self.bins = z[f"mean{fold}"], z[f"bin{fold}"]
        require(self.mean.shape == (cc.GENES,) and np.isfinite(self.mean).all() and
                self.mean.min() >= 0, "Mean expression")
        limits = np.unique(np.quantile(self.mean[self.mean>0], np.arange(1,20)/20))
        check = np.where(self.mean == 0, 0, 1+np.searchsorted(limits, self.mean, side="right"))
        require(check.max() == 20 and np.array_equal(self.bins, check), "Expression bins changed")
        with np.load(cc.PLAN/"deletions.npz", allow_pickle=False) as z:
            masks = [z[k] for k in "BCD"]
        union = np.unique(np.concatenate(masks))
        require(len(union) == 3873 and [len(np.unique(v)) for v in masks] == [120, 246, 3533],
                "Unexpected exclusion sets")
        self.allowed = np.ones(cc.GENES, dtype=bool)
        self.allowed[union] = False
        self.d = masks[-1]
        require(self.hvg[self.d].sum() == TARGET[fold], "Direct D hits")
        self.counts, self.merges, self.strata = [], [], []
        self.group = np.full(cc.GENES, -1, dtype=int)
        for layer in (0, 1):
            target = self.d[self.hvg[self.d] == layer]
            available = self.allowed & (self.hvg == layer)
            need = np.bincount(self.bins[target], minlength=NBINS)
            avail = np.bincount(self.bins[available], minlength=NBINS)
            pools, events = coarsen(need, avail)
            self.merges.extend(dict(fold=self.split, hvg=layer, **e) for e in events)
            for pool in pools:
                mask = (self.hvg == layer) & (self.bins >= pool.first) & (self.bins <= pool.last)
                self.group[mask] = len(self.strata)
                indices = np.flatnonzero(self.allowed & mask)
                require(len(indices) == pool.avail and pool.spare >= 0, "Insufficient candidates")
                self.strata.append((pool.need, indices))
                for b in range(pool.first, pool.last+1):
                    self.counts.append(dict(fold=self.split, hvg=layer, bin=b, need=int(need[b]),
                          avail=int(avail[b]), spare=int(avail[b]-need[b]), final_bin=pool.key,
                          final_need=pool.need, final_avail=pool.avail, final_spare=pool.spare))
        require(len(self.counts) == 42 and self.group.min() >= 0 and
                sum(len(x) for _, x in self.strata) == cc.GENES-3873, "Stratum coverage")
        self.hist = np.bincount(self.group[self.d], minlength=len(self.strata))

    def validate(self, genes):
        require(len(genes) == len(np.unique(genes)) == 3533 and genes.min() >= 0
                and genes.max() < cc.GENES and self.allowed[genes].all(), "Gene list")
        require(self.hvg[genes].sum() == TARGET[self.fold], "Original HVG count")
        require(np.array_equal(np.bincount(self.group[genes], minlength=len(self.strata)), self.hist),
                "Unmatched joint histogram")

    def seed(self, rep):
        require(rep in range(10), "Replicate index")
        return [SEED, 3533, self.fold, rep]

    def draw(self, rep):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(self.seed(rep))))
        genes = np.sort(np.concatenate([rng.choice(pool, n, replace=False)
                                        for n, pool in self.strata if n])).astype("<i8")
        self.validate(genes)
        return genes
