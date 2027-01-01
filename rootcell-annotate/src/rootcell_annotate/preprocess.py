"""Verbatim inference transforms from the study raw_counts module."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BATCH = 512
FANOUT = 1


def require(test, msg):
    if not test:
        raise ValueError(msg)


def logged(x, genes, totals):
    block = x[:, genes].toarray(order="C").astype(np.float32)
    block *= np.float32(10000) / totals[:, None].astype(np.float32)
    np.log1p(block, out=block)
    return block


def standardize(x, state):
    def apply(i):
        a = x[i:i+BATCH]
        a -= state["mean"]
        a /= state["scale"]
        np.clip(a, -10, 10, out=a)
        require(np.isfinite(a).all(), "Nonfinite inputs")

    with ThreadPoolExecutor(max_workers=FANOUT) as pool:
        list(pool.map(apply, range(0, len(x), BATCH)))
    return x
