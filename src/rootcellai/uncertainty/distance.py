"""Exact, bounded-memory Euclidean distance to the kth training neighbor."""
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances


def kth_distance(ref, query, k=50, block=256):
    if ref.ndim != 2 or query.ndim != 2 or ref.shape[1] != query.shape[1] or not 0 < k <= len(ref):
        raise ValueError("Invalid neighborhood or feature dimensions")
    if not np.isfinite(ref).all() or not np.isfinite(query).all():
        raise ValueError("Nonfinite representations")
    out = np.empty(len(query), dtype=np.float64)
    ref = ref.astype(np.float64, copy=False)
    for i in range(0, len(query), block):
        part = query[i:i+block].astype(np.float64, copy=False)
        d = euclidean_distances(part, ref, squared=True)
        d.partition(k-1, axis=1)
        out[i:i+len(part)] = np.sqrt(d[:, k-1])
        del d
    return out
