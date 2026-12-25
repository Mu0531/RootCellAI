"""Synthetic confounder-ablation regression and negative controls."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.ablation import UNION, frozen_columns, movements
from src.fold_data import Counts, normalized, preprocess, transform
from src.gate1_models import fit, raw_scores
from src.runtime import ROOT, SEED, cuda_available, digest


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(SEED)
    n = 120
    raw = rng.poisson(rng.uniform(.03, 1.2, 32241), size=(n, 32241)).astype(np.int32)
    counts = Counts(np.arange(n), np.repeat("Sim", n), raw.sum(1), csr_matrix(raw))
    mask = frozen_columns(UNION, digest(ROOT / "configs/agi_features.csv"))
    return counts, mask


def test_empty_exclusion(synthetic):
    c, _ = synthetic
    a, first = preprocess(c, c.ids)
    b, second = preprocess(c, c.ids, [])
    np.testing.assert_array_equal(a, b)
    for k in first:
        np.testing.assert_array_equal(first[k], second[k])


def test_full_denominator_and_hvg(synthetic):
    c, mask = synthetic
    totals = c.matrix.sum(1).A1.astype(np.int64)
    _, old = preprocess(c, c.ids)
    x, state = preprocess(c, c.ids, mask)
    new = state["hvg"]
    assert c.matrix.shape[1] == 32241 and len(set(new)) == 2000 and not set(new) & set(mask)
    assert np.all(np.diff(new) > 0) and np.all(c.matrix[:, mask].sum(1).A1 > 0)
    np.testing.assert_array_equal(c.totals, totals)
    expected = c.matrix[:, new].toarray().astype(np.float32)
    expected *= np.float32(10000) / totals[:, None].astype(np.float32)
    np.testing.assert_array_equal(normalized(c, new), np.log1p(expected))
    q = Counts(c.ids + 1000, c.studies, totals, c.matrix)
    np.testing.assert_array_equal(x, transform(q, state))
    m = movements(old["hvg"], new, mask)
    assert m["entered"] == m["removed"] + m["dropped_non_list"] and m["removed"] > 0


def test_movement_negative_controls():
    assert movements(range(2000), range(3, 2003), [0, 1]) == dict(
        entered=3, removed=2, dropped_non_list=1)
    for bad in (range(1999), range(2000), [1] * 2000):
        with pytest.raises(ValueError):
            movements(range(2000), bad, [0])


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU not available")
def test_ablation_cuda_repeat(synthetic):
    c, mask = synthetic
    x, _ = preprocess(c, c.ids, mask)
    def train():
        net, weights, _ = fit("mlp", x, c.ids.astype(np.int64) % 6, SEED)
        return dict(weights, scores=raw_scores("mlp", net, x))
    a, b = train(), train()
    delta = max(float(np.max(np.abs(a[k] - b[k]))) for k in a)
    print("Ablation CUDA training max absolute change", delta)
    assert delta == 0.0
