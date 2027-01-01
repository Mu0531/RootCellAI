"""Synthetic report checks. Run separately from the serial CPU fits."""
import copy

import numpy as np
import pytest
from sklearn.metrics import precision_recall_curve

from scripts import evaluate_baselines as publisher
from scripts import report_baselines as display
from scripts import verify_baselines_classification as audit
from src.evaluate import classify, probabilities
from src.records import CLASSES
from src.verify_results import verify_classification


def test_paired_exports_precision_ties_and_normalization(tmp_path, monkeypatch):
    monkeypatch.setattr(publisher, "REPORT", tmp_path)
    monkeypatch.setattr(audit, "OUT", tmp_path)
    rng = np.random.default_rng(773)
    curves, stats, total = {}, {}, 4 * 36
    ids = np.array([f"fixture-{i}" for i in range(total)])
    y = np.tile(np.arange(6), total // 6)
    for model in publisher.MODELS:
        stats[model] = {}
        for design in ("random", "LODO"):
            stats[model][design] = {}
            raw = rng.normal(size=(total, 6))
            raw[::4] = raw[0].copy()
            for i, study in enumerate((*publisher.STUDIES, "pooled")):
                sl = slice(36 * i, 36 * (i + 1)) if study != "pooled" else slice(None)
                rep = classify(ids[sl], raw[sl], ids[sl], y[sl], model)
                verify_classification(rep, ids[sl], y[sl], ids[sl], raw[sl], CLASSES, model)
                stats[model][design][study] = rep
                np.testing.assert_allclose(np.array(rep["normalized"]).sum(1), 1)
                if model != "centroid" and study != "pooled":
                    p = probabilities(raw[sl])[:, 2]
                    precision, recall, _ = precision_recall_curve(y[sl] == 2, p)
                    arr = np.stack([recall, precision])
                    audit.check_curves(arr, y[sl], p)
                    curves[f"{study}_{model}_{design}"] = arr
    outputs = publisher.summarize(stats)
    for file, data in outputs.items():
        publisher.save_csv(file, data)
    audit.verify_exports(stats)
    assert len(outputs["class.csv"]) == 180
    assert len(outputs["confusion.csv"]) == 180
    assert len(outputs["paired.csv"]) == 15
    bad = copy.deepcopy(outputs["confusion.csv"])
    bad[0]["fraction_Cortex"] = 1.2
    publisher.save_csv("confusion.csv", bad)
    with pytest.raises(ValueError, match="Normalized confusion"):
        audit.verify_exports(stats)
    for study in (*publisher.STUDIES, "pooled"):
        page = display.section(stats, study, curves)
        assert page.count('<table class="matrix">') == 6
        assert page.count("<polyline ") == (0 if study == "pooled" else 4)
        assert "fixture-" not in page
    preview = display.overview(outputs["summary.csv"], outputs["ranking.csv"])
    assert all(m in preview for m in display.MODELS.values())
