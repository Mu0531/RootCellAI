"""Frozen exclusion scope and fold-level accounting."""
import csv
import hashlib

from .runtime import ROOT, digest, require

UNION = "851f5ef9a332aeebebe1cd860a3793283a9415603e9cf75591322d701dbba0a4"


def _lf_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frozen_columns(expected, catalog):
    axis = ROOT / "configs/agi_features.csv"
    path = ROOT / "configs/attribution/union.csv"
    union_ok = expected == UNION and UNION in (digest(path), _lf_digest(path))
    axis_ok = catalog in (digest(axis), _lf_digest(axis))
    require(union_ok and axis_ok, "Changed deletion inputs")
    with axis.open() as f:
        index = {r["h5ad_id"]: int(r["agi_col0"]) for r in csv.DictReader(f)}
    with path.open() as f:
        genes = [r["agi"] for r in csv.DictReader(f)]
    require(len(index) == 32241 and len(genes) == 3873 and sorted(set(genes)) == genes,
            "Invalid union")
    return sorted(index[g] for g in genes)


def movements(original, ablated, exclude):
    old, new, mask = set(original), set(ablated), set(exclude)
    require(len(original) == len(old) == len(ablated) == len(new) == 2000 and not new & mask,
            "Invalid paired features")
    removed = len(old & mask)
    entered = len(new - old)
    other = len(old - new - mask)
    require(entered == removed + other, "Feature accounting")
    return dict(removed=removed, entered=entered, dropped_non_list=other)
