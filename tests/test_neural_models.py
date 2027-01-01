"""Synthetic matched ensembles, including misalignment and probability failures."""
import copy

import numpy as np
import pytest

from scripts.evaluate_neural_models import MODELS, SEEDS, STUDIES, score
from scripts.verify_neural_models import verify_outer
from src.evaluate import ensemble, probabilities
from src.records import CLASSES
from src.verify_results import verify_ensemble


def fixture():
    rng = np.random.default_rng(33)
    ids = np.array([f"fixture-{i:03}" for i in range(144)])
    members = {}
    for seed in SEEDS:
        raw = rng.normal(0, 3, size=(len(ids), 6)).astype(np.float32)
        raw[::5] = raw[0].copy()
        members[seed] = dict(ids=ids.copy(), classes=np.array(CLASSES), raw=raw,
                             fold=np.arange(len(ids)) % 5, probability=probabilities(raw))
    return ids, members


def test_matched_ensemble_replay():
    ids, members = fixture()
    truth = dict(ids=ids, studies=np.repeat(STUDIES, 36), labels=np.arange(len(ids)) % 6)
    ref = dict(zip(ids, zip(truth["studies"], truth["labels"])))
    result = ensemble(members)
    p = verify_ensemble(members, result, ids, members[SEEDS[0]]["fold"])
    assert "raw" not in result
    np.testing.assert_allclose(result["probability"], p)
    assert not np.allclose(p, probabilities(np.mean([m["raw"] for m in members.values()], axis=0)))
    for design in ("random", "LODO"):
        for name, data in zip(MODELS, [*members.values(), result], strict=True):
            curves = {}
            reports = {name: {design: score(data, name, design, truth, curves)}}
            values = data.get("raw", p)
            verify_outer(data, values, name, design, ref, reports, curves)
            assert not curves
            reports[name][design][STUDIES[0]]["endodermis_ap"] = -1
            with pytest.raises(ValueError, match="endodermis_ap"):
                verify_outer(data, values, name, design, ref, reports, curves)


@pytest.mark.parametrize("field", ["ids", "classes", "fold", "probability", "raw", "seed"])
def test_bad_member(field):
    ids, members = fixture()
    result = ensemble(members)
    if field == "seed":
        members.pop(SEEDS[-1])
    else:
        arr = members[SEEDS[-1]][field]
        arr[0] = np.nan if field == "raw" else arr[1]
    with pytest.raises(ValueError):
        ensemble(members)
    with pytest.raises(ValueError):
        verify_ensemble(members, result, ids, result["fold"])


def test_reject_wrong_aggregation():
    ids, members = fixture()
    result = ensemble(members)
    for wrong in (probabilities(np.mean([x["raw"] for x in members.values()], axis=0)),
                  probabilities(result["probability"]), result["probability"] * 0.5):
        bad = copy.copy(result)
        bad["probability"] = wrong
        with pytest.raises(ValueError):
            verify_ensemble(members, bad, ids, result["fold"])
