"""Trusted input preparation. Only this step and the evaluator may open reference tables."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from .runtime import ROOT, digest, require

DATA = ROOT / "data/interim/v12"
SPLITS = ROOT / "artifacts/splits"
AUDIT = ROOT / "results/cohort_audit/v12"
OUT = ROOT / "artifacts/baselines"
CLASSES = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele")
SIZES = {"outer.csv": 3715686, "inner.csv": 12404171, "outside.csv": 466005}


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def verify_inputs():
    manifest = AUDIT / "preflight.json"
    require(digest(manifest) == "3cc0f062dfee31887e294c6056ce09e341090f3cb635a0be3772bc6917088bd3",
            "Changed v1.2 preflight manifest")
    evidence = json.loads(manifest.read_text(encoding="utf8"))
    require(tuple(evidence["class_order"]) == CLASSES, "Class order")
    for path, sha in evidence["sha256"].items():
        require(digest(ROOT / path) == sha, f"Changed input: {path}")
    for item in rows(AUDIT / "inputs.csv"):
        path = ROOT / item["path"]
        require(path.stat().st_size == int(item["bytes"]) and digest(path) == item["sha256"],
                f"Data mismatch: {path}")
    checks = {}
    for line in (AUDIT / "split_SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        path = SPLITS / name
        require(path.stat().st_size == SIZES[name] and digest(path) == sha, f"Split: {name}")
        checks[name] = sha
    require(checks.keys() == SIZES.keys(), "Incomplete splits")
    return dict(data_version=digest(AUDIT / "inputs.csv"), splits=checks,
                preflight=digest(manifest), agi=digest(ROOT / "configs/agi_features.csv"),
                dispositions=digest(DATA / "dispositions.csv"))


def frozen_ids(design, outer, fold):
    """Read the committed assignments. Preserve stable ID order in every partition."""
    table = list(rows(SPLITS / "outer.csv"))
    if design in ("A", "B"):
        slots = {r["stable_id"]: r[design] for r in rows(SPLITS / "inner.csv")
                 if r["outer"] == outer}
        require(set(slots) == {r["stable_id"] for r in table if r["study"] != outer},
                "Inner membership")
    else:
        require(design in ("random", "LODO"), "Unknown design")
        key = "random_fold" if design == "random" else "lodo_holdout"
        slots = {r["stable_id"]: r[key] for r in table}
    train = sorted(k for k, v in slots.items() if v != fold)
    query = sorted(k for k, v in slots.items() if v == fold)
    ref, = (r for r in rows(AUDIT / "folds.csv")
            if (r["design"], r["outer"], r["fold"]) == (design, outer, fold))
    require(len(train) == int(ref["train_n"]) and len(query) == int(ref["validation_n"]),
            "Training or validation count")
    return train, query


def make_packet(ids, labeled):
    """Use (study, Cell) to join the deduplicated representative to its CSR offsets."""
    wanted = set(ids)
    selected = {}
    for row in rows(DATA / "dispositions.csv"):
        key = row["stable_id"]
        if key in wanted and row["population"] == "closed":
            require(key not in selected, "Multiple representatives")
            selected[key] = (row["study"], row["Cell"])
    require(len(selected) == len(ids), "Missing or repeated ID")
    by_cell = {v: k for k, v in selected.items()}
    require(len(by_cell) == len(ids), "Non-unique expression key")
    offsets = {}
    for s in sorted({s for s, _ in by_cell}):
        pos = 0
        for r in rows(DATA / (s + ".csv")):
            n = int(r["agi_n"])
            key = by_cell.get((s, r["Cell"]))
            if key is not None:
                require(key not in offsets, "Duplicate count row")
                offsets[key] = (pos, n, int(r["agi_umi"]))
            pos += n
        require(pos * 8 == (DATA / (s + ".bin")).stat().st_size, "Count file length")
    starts, lengths, totals = zip(*(offsets[k] for k in ids))
    packet = dict(ids=np.array(ids), studies=np.array([selected[k][0] for k in ids]),
                  starts=np.array(starts), lengths=np.array(lengths), totals=np.array(totals))
    if labeled:
        labels = {r["stable_id"]: CLASSES.index(r["canonical_label"])
                  for r in rows(DATA / "dispositions.csv")
                  if r["stable_id"] in wanted and r["population"] == "closed"}
        packet["y"] = np.array([labels[k] for k in ids], dtype=np.int64)
    return packet


def save_packet(path, packet):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.part")
    with tmp.open("wb") as fp:
        np.savez(fp, **packet)
    with np.load(tmp, allow_pickle=False) as loaded:
        require(set(loaded.files) == packet.keys() and
                all(np.array_equal(loaded[k], v) for k, v in packet.items()), "Packet mismatch")
    os.replace(tmp, path)
    return digest(path)


def benchmark_input():
    provenance = verify_inputs()
    largest = max((r for r in rows(AUDIT / "folds.csv") if r["design"] == "LODO"),
                  key=lambda r: int(r["train_n"]))
    held = largest["outer"]
    train, omitted = frozen_ids("LODO", held, held)
    packet = make_packet(train, labeled=True)
    require(held not in packet["studies"] and not set(train).intersection(omitted), "Holdout leak")
    path = OUT / "inputs" / "benchmark" / "train.npz"
    provenance["packet"] = save_packet(path, packet)
    return path, provenance, held, len(omitted)
