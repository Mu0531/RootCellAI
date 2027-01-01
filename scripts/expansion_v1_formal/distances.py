"""Deterministic projections and exact streaming kth-neighbour distances."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.utils.extmath import randomized_svd, svd_flip
from sklearn.preprocessing import normalize

from common import SEED, MIB, guard, require

K = 50
QUERY_BLOCK = 1024
PROJECTION_BLOCK = 2048


def fit_pca_inplace(x):
    """Project before the final in-place variance calculation destroys centred values."""
    require(x.dtype == np.float32 and x.flags.c_contiguous, "PCA input")
    mean = x.mean(axis=0)
    x -= mean
    u, singular, vt = randomized_svd(x, n_components=50, n_oversamples=10, n_iter=7,
                                    power_iteration_normalizer="LU", flip_sign=False, random_state=SEED)
    u, vt = svd_flip(u, vt, u_based_decision=False)
    del u
    params = dict(pca_mean=mean, pca_components=vt.copy(order="C"), pca_singular=singular.copy())
    scores = project_pca(x, params, centered=True)
    var = singular**2 / (len(x)-1)
    x **= 2
    total = np.sum(x) / (len(x)-1)
    noise = (total - np.sum(var)) / (min(x.shape)-50)
    params.update(pca_variance=var, pca_variance_ratio=var/total,
                  pca_noise=np.asarray([noise], dtype=np.float64))
    return params, scores


def project_pca(x, params, *, centered=False):
    out = np.empty((len(x), 50), dtype=np.float32)
    axes = params["pca_components"]
    for j in range(0, len(x), PROJECTION_BLOCK):
        sl = slice(j, j+PROJECTION_BLOCK)
        part = x[sl]
        if not centered:
            part = part - params["pca_mean"]
        out[sl] = part @ axes.T
    return out


def mahal_fit(ref, y):
    z = ref.astype(np.float64)
    require(np.array_equal(np.unique(y), np.arange(5)), "Training classes")
    centers = np.array([z[y == c].mean(axis=0) for c in range(5)])
    for j in range(0, len(z), 2048):
        z[j:j+2048] -= centers[y[j:j+2048]]
    cov = (z.T @ z)/(len(z)-len(centers))
    prec = np.linalg.pinv(cov, rcond=1e-12, hermitian=True)
    return dict(mahal_center=centers, mahal_precision=np.ascontiguousarray(prec))


def mahal_query(params, q):
    out = np.full(len(q), np.inf)
    for center in params["mahal_center"]:
        x = q-center
        d = np.einsum("ij,ij->i", x @ params["mahal_precision"], x)
        np.minimum(out, d, out=out)
    require(np.isfinite(out).all() and out.min() > -1e-7, "Mahalanobis computation")
    return np.sqrt(np.maximum(out, 0))


def partition_rows(args):
    block, qnorm, norm, dest = args
    block *= -2
    block += qnorm
    block += norm
    np.maximum(block,0,out=block)
    block.partition(K-1,axis=1)
    dest[:] = np.sqrt(block[:,K-1])


def kth(ref, q, n, *, unit=False):
    """One locked DGEMM, then disjoint partitions per query tile."""
    require(ref.ndim == q.ndim == 2 and ref.shape[1] == q.shape[1] and len(ref) >= K and len(q) > 0,
            "Missing neighbour support")
    guard(QUERY_BLOCK*len(ref)*8+len(ref)*ref.shape[1]*12+96*MIB)
    if unit:
        ref, q = normalize(ref), normalize(q)
    a = np.ascontiguousarray(ref, dtype=np.float64)
    norm = np.einsum("ij,ij->i", a, a)[None, :]
    out = np.empty(len(q), np.float64)
    sq_buf=np.empty((QUERY_BLOCK,len(a)),np.float64)
    b_buf=np.empty((QUERY_BLOCK,a.shape[1]),np.float64)
    norms_buf=np.empty(QUERY_BLOCK,np.float64)
    # BLAS is finished before any Python partition worker runs.
    with ThreadPoolExecutor(max_workers=n) as pool:
        for i in range(0, len(q), QUERY_BLOCK):
            m=min(QUERY_BLOCK,len(q)-i)
            b=b_buf[:m]
            np.copyto(b,q[i:i+m])
            sq=sq_buf[:m]
            np.matmul(b,a.T,out=sq)
            np.einsum("ij,ij->i",b,b,out=norms_buf[:m])
            norms=norms_buf[:m,None]
            stride = (len(b)+n-1)//n
            list(pool.map(partition_rows, ((sq[j:j+stride],norms[j:j+stride],norm,out[i+j:i+min(len(b),j+stride)])
                                           for j in range(0,len(b),stride))))
            del sq
    require(np.isfinite(out).all(), "Nonfinite distances")
    return out
