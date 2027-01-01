"""Synthetic fixtures only. No project score, label or model files."""
import copy
import sys

import numpy as np
import pytest
from scipy.special import softmax
from scipy.sparse import csr_matrix

import run_calibration
from src.calibrate import (check_pool, inner, lock_model, logits, temperature, threshold)
from src.fold_data import Counts, transform
from src.calibration_common import (CLASSES, ENS, MODELS, STUDIES, STATES, validate_scores)
from src.outside import check_route, forward
from src.runtime import configure_cuda, cuda_available
from src.selective import outside_scores, reliability, scaled, score_model, selective
from src.verify_results import verify_locks, verify_outside, verify_selective

H = STUDIES[0]


def fixture(model):
    rng = np.random.default_rng(73)
    s = np.repeat(STUDIES[1:], [72, 60, 48])
    ids = np.array([f"s{i:03}" for i in range(len(s))])
    y = np.arange(len(s)) % 6
    folds = dict(stable_id=ids, A=rng.permutation(s), B=s)
    z = {d: rng.normal(size=(len(s), 6))*3+np.eye(6)[y]*2 for d in "AB"}
    for v in z.values():
        v[:60, 0] += 25
    if model == ENS:
        z = {k: softmax(v, axis=1) for k, v in z.items()}
    return dict(ids=ids, studies=s, y=y), folds, z


def fitted(model):
    packet, folds, z = fixture(model)
    lock = lock_model(H, model, packet, folds, lambda h, m, d, i, f: z[d])
    verify_locks(lock, z, packet["y"], packet["studies"], model == ENS)
    return packet, z, lock


@pytest.mark.parametrize("leak", ["held", "id", "label", "prediction", "duplicate"])
def test_injected_leakage(leak):
    packet, folds, _ = fixture("logreg")
    if leak == "held":
        packet["studies"][0] = H
    elif leak == "id":
        packet["ids"] = packet["ids"].copy()
        packet["ids"][0] = "test"
    elif leak == "duplicate":
        packet["ids"][1] = packet["ids"][0]
    else:
        packet[leak] = np.ones(180)
    with pytest.raises(ValueError):
        check_pool(H, packet, folds)
    with pytest.raises(ValueError):
        inner(H, "logreg", "LODO", None, None)


def test_file_guard(monkeypatch, tmp_path):
    hooks = []
    monkeypatch.setattr(run_calibration, "ROOT", tmp_path)
    monkeypatch.setattr(run_calibration, "RUN", tmp_path/"artifacts/calibration")
    monkeypatch.setattr(run_calibration, "CPU", tmp_path/"artifacts/cpu")
    monkeypatch.setattr(run_calibration, "GPU", tmp_path/"artifacts/gpu")
    monkeypatch.setattr(run_calibration, "lodo_task", lambda *args: (tmp_path, {}))
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    run_calibration.guard_fit(H)
    hooks[0]("open", (tmp_path/f"artifacts/gpu/assembled/mlp_ens-A-{H}.npz",))
    for p in ("artifacts/cpu/assembled/truth.npz", "artifacts/gpu/assembled/mlp_ens-LODO-all.npz",
              "artifacts/splits/outside.csv", "data/x.bin", "results/labels.csv",
              "artifacts/cpu/assembled/logreg-A-SRP235541.npz"):
        for value in (tmp_path/p, str(tmp_path/p)):
            with pytest.raises(PermissionError):
                hooks[0]("open", (value,))


@pytest.mark.parametrize("model", MODELS)
def test_outer_and_outside_perturbation(model):
    packet, folds, z = fixture(model)
    sandbox = dict(z, truth=np.arange(55)%6, LODO=np.zeros((55, 6)), outside=np.ones((21, 6)))
    reads = []

    def source(h, m, d, ids, slots):
        reads.append(d)
        return sandbox[d]

    def run():
        return lock_model(H, model, packet, folds, source)

    baseline = run()
    for field in ("truth", "LODO", "outside"):
        original = sandbox[field].copy()
        sandbox[field] += 1 if field == "truth" else 12345
        value = run()
        assert max(abs(value[s][k]-baseline[s][k]) for s in STATES for k in ("T", "tau")) == 0.
        assert value == baseline
        sandbox[field] = original
    assert reads == ["A", "B"]*4


@pytest.mark.parametrize("model", MODELS)
def test_independent_replay(model):
    packet, z, lock = fitted(model)
    assert any(c["fallback"] for c in lock["B"]["classes"])
    assert not lock["B"]["classes"][0]["fallback"]
    raw = z["A"].copy()
    raw[::4] = raw[0]
    ids, y = packet["ids"], packet["y"]
    result, trace = score_model(model, lock, ids, y, raw)
    args = lock, ids, y, raw, model == ENS
    verify_selective(result, trace, *args)
    report = outside_scores(model, lock, raw)
    verify_outside(report, raw, model == ENS, lock)
    for path in ("tau", "T"):
        bad = copy.deepcopy(lock)
        bad["B"][path] += .1
        with pytest.raises(ValueError):
            verify_locks(bad, z, y, packet["studies"], model == ENS)
    for field in ("nll", "brier", "ece", "aurc"):
        bad = copy.deepcopy(result)
        bad["calibration"]["U"][field] += .01
        with pytest.raises(ValueError):
            verify_selective(bad, trace, *args)
    bad = copy.deepcopy(result)
    bad["policies"]["locked"]["A"]["classes"][2]["accepted"] += 1
    with pytest.raises(ValueError):
        verify_selective(bad, trace, *args)
    trace["U_budget90"][0] ^= True
    with pytest.raises(ValueError):
        verify_selective(result, trace, *args)


def test_ties_exact_weighting_and_empty_denominators():
    s = np.r_[np.repeat(.9, 7), [.8]*3, [.95]*150]
    g = np.repeat([1, 2, 3], [10, 50, 100])
    assert threshold(s, g) == .9
    assert threshold(np.ones(160), g) == 1
    y = np.array([2]*3+[1]*4)
    a = selective(y, y, np.zeros(7, bool))
    assert a["risk"] is None and a["C_endo"] == a["R_endo"] == 0
    assert a["classes"][2]["risk"] is None and a["classes"][0]["coverage"] is None
    assert selective(y, y, np.ones(7, bool))["relative_rejection"] is None


def test_t1_boundaries_and_clipped_ensemble():
    q = np.array([[1., 0, 0, 0, 0, 0], [.3, .2, .2, .1, .1, .1]])
    expected = np.maximum(q, 1e-12)
    assert np.allclose(scaled(q, ENS, 1), expected/expected.sum(1)[:, None], atol=1e-16)
    assert np.array_equal(logits(q, True), np.log(expected))
    assert np.isfinite(scaled(q, ENS, .05)).all()
    assert np.allclose(scaled(q, "lgbm", 1), softmax(q, axis=1))
    assert temperature(np.zeros((9, 6)), np.arange(9)%6, np.arange(9)%3) == 1
    assert temperature(np.eye(6), np.arange(6), np.arange(6)%3) == .05
    assert temperature(-np.eye(6), np.arange(6), np.arange(6)%3) == 20


def test_all_equal_ranking_and_curves():
    import hashlib
    p = np.array([[.6, .4, 0, 0, 0, 0], [1., 0, 0, 0, 0, 0]])
    metrics, _ = reliability(np.array([0, 1]), p)
    assert [i for i, b in enumerate(metrics["bins"]) if b["n"]] == [9, 14]
    packet, _, lock = fitted(ENS)
    q = np.full((180, 6), 1/6)
    ids = packet["ids"]
    a, t = score_model(ENS, lock, ids, packet["y"], q)
    order = sorted(range(180), key=lambda i: hashlib.sha256(f"20261222|{ids[i]}".encode()).digest())
    assert np.array_equal(np.flatnonzero(t["A_budget90"]), sorted(order[:162]))
    assert len(t["A_curve"]) == 1 and a["switches"]["budget80"]["incoming"]["n"] == 0
    verify_selective(a, t, lock, ids, packet["y"], q, True)


def test_invalid_probabilities_and_folds():
    p = dict(ids=np.arange(2), classes=np.array(CLASSES), probability=np.full((2, 6), 1/6),
             fold=np.array(["A", "B"]))
    with pytest.raises(ValueError):
        validate_scores(p, p["ids"], p["fold"][::-1], True)
    p["probability"][0, 1] = np.nan
    with pytest.raises(ValueError):
        validate_scores(p, p["ids"], p["fold"], True)


def test_outside_routing_and_frozen_transform():
    ids = np.array(["q1", "q2"])
    train = np.array(["t1", "t2"])
    x = Counts(ids, np.repeat(H, 2), np.array([5, 5]), csr_matrix([[2, 3], [4, 1]]))
    state = dict(hvg_ids=train, scaler_ids=train, fit_ids=train, classes=np.array(CLASSES),
                 hvg=np.array([1]), mean=np.array([2.]), scale=np.array([3.]))
    check_route(H, x, ids, train, state)
    v = transform(x, state)
    assert np.allclose(v[:, 0], (np.log1p([6000, 2000])-2)/3)
    w = dict(coef=np.ones((6, 1)), intercept=np.arange(6))
    assert np.array_equal(forward("logreg", v, w), forward("logreg", transform(x, state), w))
    for bad in [dict(state, fit_ids=ids), dict(state, hvg_ids=ids), dict(state, scaler_ids=ids)]:
        with pytest.raises(ValueError):
            check_route(H, x, ids, train, bad)
    with pytest.raises(ValueError):
        check_route(STUDIES[1], x, ids, train, state)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU not available")
def test_gpu_outside_determinism():
    torch = configure_cuda(20261222)
    nn = torch.nn
    modules = nn.ModuleDict(dict(
        stem=nn.Sequential(nn.Linear(10, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(.2)),
        main=nn.Linear(256, 128), skip=nn.Linear(256, 128, bias=False),
        head=nn.Sequential(nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.2), nn.Linear(128, 6))))
    modules.cuda().eval()
    w = {k: v.cpu().numpy() for k, v in modules.state_dict().items()}
    x = np.random.default_rng(333).normal(size=(514, 10)).astype("f4")
    with torch.inference_mode():
        parts = []
        for chunk in torch.from_numpy(x).split(512):
            h = modules.stem(chunk.cuda())
            parts.append(modules.head(modules.main(h)+modules.skip(h)))
        ref = torch.cat(parts).cpu().numpy()
    assert np.array_equal(forward("mlp", x, w, torch), ref)
    assert np.array_equal(forward("mlp", x, w, torch), ref)


def test_report_roundtrip(monkeypatch, tmp_path):
    from collections import defaultdict
    from scripts import report_calibration as r
    monkeypatch.setattr(r, "REPORT", tmp_path)
    data, cards, results, outside, traces = defaultdict(list), [], {}, {}, {}
    for model in MODELS:
        packet, z, lock = fitted(model)
        report, trace = score_model(model, lock, packet["ids"], packet["y"], z["A"])
        results[model] = report
        outside[model] = outside_scores(model, lock, z["B"])
        traces.update({model+"_"+k: v for k, v in trace.items()})
    flow = dict(source_unique_keys=300, closed=180, wt_background_keys=250, conflict_keys=0,
                matched_retained=250, qc_failed=3, qc_pass=247, outside_closed=67)
    for h in STUDIES:
        for name, rows in r.study_tables(h, results, outside, flow).items():
            data[name].extend(rows)
        cards.extend(r.card(h, m, results[m], traces) for m in MODELS)
    for name in ("calibration", "selective", "classes", "outside"):
        data[name+"_changes"] = r.contrasts(data[name])
    assert len(data["selective"]) == 208 and len(data["classes"]) == 1248
    assert len(data["calibration"]) == 48 and len(data["bins"]) == 720
    assert len(data["calibration_changes"]) == 28
    stats = r.summaries(data)
    r.audit_summary(data, stats)
    assert r.html_page(cards).count("<svg ") == 32
    assert "Primary paired results" in r.markdown(data, stats)
    for name, rows in data.items():
        r.emit_csv(name, rows)
    r.emit_csv("summary", stats)
    stats[0]["mean"] += 1
    with pytest.raises(ValueError):
        r.audit_summary(data, stats)


def test_threshold_fallback_and_zero_support_studies():
    packet, folds, z = fixture("logreg")
    for a in z.values():
        a[:] = 0.
        a[:50, 0] = 2
        a[50:99, 1] = 4
        a[99:, 2] = 3
    lock = lock_model(H, "logreg", packet, folds, lambda h, m, d, i, f: z[d])
    verify_locks(lock, z, packet["y"], packet["studies"], False)
    cls = lock["B"]["classes"]
    assert cls[0]["n"] == 50 and not cls[0]["fallback"]
    assert cls[1]["n"] == 49 and cls[1]["fallback"] and cls[1]["tau"] == lock["B"]["tau"]
    assert cls[3]["n"] == 0 and cls[3]["fallback"]


def test_refuse_missing_lock_before_outside():
    from src.outside import run_outside
    with pytest.raises(ValueError, match="Incomplete locks"):
        run_outside(H, {})


def test_lock_stage_disallows_missing_state(tmp_path, monkeypatch):
    import run_calibration as driver
    from src.records import save, key
    monkeypatch.setattr(driver, "RUN", tmp_path)
    folder = driver.location("lock", H)
    bad = {m: {"A": {}} for m in MODELS}
    hashes = {"result.json": save(folder/"result.json", bad)}
    save(folder/"complete.json", dict(status="complete", id=key({}), task={}, outputs=hashes))
    with pytest.raises(ValueError, match="States"):
        driver.inspection("lock", H)
