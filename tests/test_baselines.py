"""Test the baseline classifiers with synthetic counts."""
from importlib.metadata import version
import os
import platform

import numpy as np
import pytest

from src import tasks
from src.evaluate import check_probabilities, classify, probabilities
from src.fold_data import check_scope, preprocess, read_counts, read_packet
from src.baselines_inputs import save_packet
from src.records import CLASSES, key, read_json, save
from src.runtime import ROOT, THREAD_ENV, cuda_available, digest
from src.tasks import dispatch
from src.verify_results import verify_classification

WIDTH = 2140
SIZE = 96


@pytest.fixture
def synthetic_environment(tmp_path, monkeypatch):
    """Keep synthetic run records separate from data analysis and test the real lock check."""
    path = tmp_path / "environment.json"
    record = {
        "scope": "synthetic tests",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "scikit-misc", "lightgbm")},
        "threads": {key: os.getenv(key) for key in THREAD_ENV},
        "lock_sha256": digest(ROOT / "uv.lock"),
    }
    save(path, record)
    monkeypatch.setattr(tasks, "ENVIRONMENT_PATH", path)
    monkeypatch.setattr(tasks, "WORKER_LOGS", tmp_path / "logs")
    monkeypatch.setattr(tasks, "DISPATCH_LOCK", tmp_path / "dispatch.lock")
    return record


def make_fixture(root, perturb="original"):
    source = root / "bins"
    source.mkdir(parents=True)
    rng = np.random.default_rng(20261222)
    ids, studies, lengths, starts, totals, labels = [], [], [], [], [], []
    for i in range(4):
        name = f"Sim{i}"
        y = np.tile(np.arange(6), SIZE // 6)
        rates = rng.uniform(.1, 4., WIDTH)
        x = rng.poisson(rates, (SIZE, WIDTH))
        x[np.arange(SIZE), y] += 10
        if i == 3 and perturb == "expression":
            x = x[:, ::-1].copy()
        if i == 3 and perturb == "labels":
            y = np.roll(y, 1)
        rows, cols = np.nonzero(x)
        np.stack([cols, x[rows, cols]], axis=1).astype("<i4").tofile(source / f"{name}.bin")
        sizes = np.bincount(rows)
        ids.extend(f"{name}|{j}" for j in range(SIZE))
        studies.extend([name] * SIZE)
        starts.extend(np.r_[0, np.cumsum(sizes)[:-1]])
        lengths.extend(sizes)
        totals.extend(x.sum(axis=1))
        labels.extend(y)
    return source, dict(ids=np.array(ids), studies=np.array(studies),
                        starts=np.array(starts), lengths=np.array(lengths),
                        totals=np.array(totals), y=np.array(labels, dtype=np.int64))


def prepare(root, source, data, model, inner=None):
    outer = data["studies"] == "Sim3"
    q = outer if inner is None else data["studies"] == inner
    tr = ~(outer | q)
    tag = inner or "outer"
    train, query = root / tag / "train.npz", root / tag / "query.npz"
    train_sha = save_packet(train, {k: v[tr] for k, v in data.items()})
    query_sha = save_packet(query, {k: v[q] for k, v in data.items() if k != "y"})
    inputs = dict(data_version=key({p.name: digest(p) for p in sorted(source.glob("*.bin"))}),
                  splits=key([data["ids"][m].tolist() for m in (tr, q)]),
                  packet=train_sha, query=query_sha)
    return dict(directory=root / "jobs", model=model, source=source, train=train, query=query,
                inputs=inputs, width=WIDTH, design="synthetic-inner" if inner else "synthetic-lodo",
                outer="Sim3", fold=tag), q


def load_fit(folder):
    with np.load(folder / "fit.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def compare_fits(a, b, include_scores):
    for k in a:
        if k == "scores" and not include_scores:
            continue
        if np.issubdtype(a[k].dtype, np.floating):
            np.testing.assert_allclose(a[k], b[k], atol=1e-6, rtol=1e-5)
        else:
            np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize("stage", ["hvg", "scaler", "model", "inner_oof"])
def test_injected_feature_or_fit_leak(stage):
    with pytest.raises(ValueError, match="fit scope"):
        check_scope(["a", "b"], ["c"], **{stage: ["a", "c"]})


def test_cross_fold_leak_and_query_labels(tmp_path):
    with pytest.raises(ValueError, match="Cross-fold"):
        check_scope(["a", "b"], ["a"])
    with pytest.raises(ValueError, match="duplicate"):
        check_scope(["a", "a"], ["b"])
    path = tmp_path / "query.npz"
    save_packet(path, {"y": np.array([0])})
    with pytest.raises(ValueError, match="field"):
        read_packet(path, train=False)


def test_preprocessor_rejects_joint_selection(tmp_path):
    source, data = make_fixture(tmp_path)
    contaminated = read_counts(data, source, WIDTH)
    training = data["ids"][:-SIZE]
    with pytest.raises(ValueError, match="hvg fit scope"):
        preprocess(contaminated, training)


def test_metrics_edge_cases():
    ids = np.array(["a", "b", "c"])
    y = np.array([0, 1, 1])
    raw = np.zeros((3, 6))
    report = classify(ids, raw, ids, y, "logreg")
    verify_classification(report, ids, y, ids, raw, CLASSES, "logreg")
    assert report["f1"][1] == 0 and report["f1"][2] is None
    assert report["endodermis_ap"] is None and report["mcc"] is None
    assert report["normalized"][2] == [None] * 6
    for bad in (np.full((3, 6), np.nan), np.ones((3, 6)), np.full((3, 6), -1.)):
        with pytest.raises(ValueError):
            check_probabilities(bad)
    with pytest.raises(ValueError):
        probabilities(np.full((3, 6), np.inf))
    with pytest.raises(ValueError):
        verify_classification(report, ids[::-1], y, ids, raw, CLASSES, "logreg")
    with pytest.raises(ValueError):
        verify_classification(report, ids, y, ids, raw, CLASSES[::-1], "logreg")
    with pytest.raises(ValueError):
        verify_classification(dict(report, macro_f1=5), ids, y, ids, raw, CLASSES, "logreg")


def test_rejects_changed_environment_lock(tmp_path, synthetic_environment):
    source, data = make_fixture(tmp_path)
    kwargs, _ = prepare(tmp_path, source, data, "centroid")
    save(tasks.ENVIRONMENT_PATH, dict(synthetic_environment, lock_sha256="0" * 64))
    with pytest.raises(ValueError, match="Environment lock changed"):
        dispatch(**kwargs)
    assert not kwargs["directory"].exists()


@pytest.mark.parametrize("model", ["centroid", "logreg", "lgbm", "mlp"])
def test_pipeline_and_restart(tmp_path, model, synthetic_environment):
    if model == "mlp" and not cuda_available():
        pytest.skip("CUDA GPU not available")
    source, data = make_fixture(tmp_path)
    kwargs, q = prepare(tmp_path, source, data, model)
    folder, action = dispatch(**kwargs)
    assert action == "ran"
    assert read_json(folder / "metadata.json")["environment"] == synthetic_environment
    fitted = load_fit(folder)
    report = classify(fitted["ids"], fitted["scores"], data["ids"][q], data["y"][q], model)
    verify_classification(report, fitted["ids"], data["y"][q], data["ids"][q],
                          fitted["scores"], fitted["classes"], model)
    assert (report["endodermis_ap"] is None) == (model == "centroid")
    assert dispatch(**kwargs) == (folder, "reused")
    if model == "centroid":
        (folder / "fit.npz").write_bytes(b"interrupted")
        assert dispatch(**kwargs) == (folder, "ran")
        assert (folder / "rejected-2.json").exists()
        compare_fits(fitted, load_fit(folder), True)
    if model == "mlp":
        # A second independent process with the same inputs, never a resume.
        again, action = dispatch(**dict(kwargs, directory=tmp_path / "replicate"))
        assert action == "ran"
        other = load_fit(again)
        compare_fits(fitted, other, True)
        meta = read_json(again / "metadata.json")
        assert len(meta["model_size"]["train_loss"]) == 30 and meta["peak_vram_allocated"] > 0
        print("CUDA repeated MLP max absolute change", max(float(np.abs(fitted[k]-other[k]).max())
              for k in fitted if k.startswith("model_") or k == "scores"))


def test_blind_holdout_perturbation_and_inner_oof(tmp_path, synthetic_environment):
    runs = []
    for variant in ("original", "labels", "expression"):
        root = tmp_path / str(variant)
        source, data = make_fixture(root, perturb=variant)
        fits, oof, validation_ids = [], [], []
        for inner in (None, "Sim0", "Sim1", "Sim2"):
            kwargs, mask = prepare(root, source, data, "logreg", inner)
            folder, status = dispatch(**kwargs)
            assert status == "ran"
            result = load_fit(folder)
            fits.append(result)
            if inner:
                check_scope(result["fit_ids"], result["ids"])
                oof.append(result["scores"])
                validation_ids.extend(result["ids"])
                assert not any(k.startswith("Sim3|") for k in result["fit_ids"])
        # Calibration may only consume each outer-training ID once.
        pool = data["ids"][data["studies"] != "Sim3"]
        check_scope(pool, data["ids"][-SIZE:], inner_oof=validation_ids)
        runs.append((fits, np.vstack(oof), data["y"][-SIZE:]))
    a, oa, ya = runs[0]
    for name, (b, ob, yb) in zip(("labels", "expression"), runs[1:], strict=True):
        assert np.array_equal(ya, yb) == (name == "expression")
        assert np.allclose(a[0]["scores"], b[0]["scores"]) == (name == "labels")
        for i in range(4):
            compare_fits(a[i], b[i], i > 0 or name == "labels")
        np.testing.assert_allclose(oa, ob, atol=1e-6, rtol=1e-5)
        print("Changed held-out", name, "Max inner OOF change", np.max(np.abs(oa - ob)))
