"""Check frozen study splits, decision rules, tie handling and the published aggregate screen."""
import argparse
import csv
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from score_audit import audit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "expansion_v1_formal"))
import common
import evaluate
import policies
import splits
from common import require


def verify():
    common.prereg()
    keys = splits.plan()
    require(len(set(keys)) == 277, "Nonunique split")
    primary = [k for k in keys if k[0] == "outer" and k[1] >= 4]
    require(len(primary) == 28 and sum(k[3] != 2 for k in primary) == 23, "Primary rotation support")
    for _, study, _, tissue in primary:
        for inner in range(9):
            if inner != study:
                require(policies.inner_key(study, inner, tissue) in keys, "Missing calibration view")

    n = np.arange(7, 15)
    mass = policies.Mass(n)
    rng = np.random.default_rng(314)
    z = rng.normal(size=(sum(n), 5))
    y = np.arange(len(z)) % 5
    chunks = mass.split(np.round(z[:, 0], 1))
    score = np.concatenate(list(chunks.values()))
    limit = mass.limit(score)
    require(mass.coverage(score < limit) < .9 <= mass.coverage(score <= limit), "Full boundary tie")
    t = policies.temperature(z, y, mass.starts)
    require(.05 <= t <= 20, "Fitted temperature")
    measures = set()
    a = dict(logits=z, mahal_mlp=rng.random(len(z)), mlp_l2=rng.random(len(z)))
    detected, fraction = np.arange(len(z)), rng.random(len(z))
    for model in ("mlp11", "lightgbm", "logreg"):
        raw = policies.raw_scores(z, detected, fraction, model)
        limits = {key: mass.limit(v) for key, v in raw.items()}
        require(np.array_equal(raw["max_logit"], -z.max(1)), "Raw margin changed")
        prob = policies.softmax(z / t, axis=1).max(axis=1)
        gates = {"0": {"P": -mass.limit(-prob), "mahal_limit": mass.limit(a["mahal_mlp"])}}
        for key, pct in (("5", 95), ("8", 92)):
            d = a["mlp_l2"]
            bound = mass.limit(d, pct)
            p = -mass.limit(-prob, valid=d <= bound, nearest=True)
            gates[key] = dict(D=bound, P=p)
        policy = dict(limits=limits, temperature=t, gates=gates)
        for name, values, accepted in evaluate.scores(model, a, policy, detected, fraction):
            measures.add(name)
            require(len(accepted) == len(z) and np.isfinite(values).all(), "Score output")
    _, rates = evaluate.operating(np.ones(11), np.ones(11, bool), np.arange(11) % 6,
                                  np.arange(11) % 6, 5)
    require(rates["matched"]["unknown_reject"] == Fraction(1, 10) and
            rates["deployed"]["unknown_reject"] == 0, "Matched and deployed tie conventions")
    scores = audit()
    require(len(measures) == 21 and measures == set(scores), "Score inventory")
    passed = {m for m, row in scores.items() if row["passes"]}
    require(passed == {"mlp11:mahal_mlp", "mlp11:8+2", "lightgbm:msp_b", "lightgbm:entropy"},
            "Unexpected descriptive screen")
    require(scores[evaluate.B_METHOD]["criteria"] == (True, True, False, True), "Primary criteria")
    print("PASS | 277 splits, 28 primary rotations, 23 with endodermis, 21 scores, 4 descriptive passes")


def verify_closed(roster, folds):
    require(common.sha(roster) == common.ROW_SHA, "Unexpected cohort")
    y, study = [], []
    with roster.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            require(int(row["ordinal"]) == i, "Roster order")
            y.append(common.TISSUES.index(row["tissue"]))
            study.append(common.ORDER.index(row["study"]))
    y, study = np.array(y), np.array(study)
    with (ROOT / "results/k9/closed.csv").open(encoding="utf-8-sig") as f:
        data = {(r["study"], r["model"]): r for r in csv.DictReader(f) if r["stratum"] == "all"}
    require(len(data) == 27 and len(y) == 261139, "Closed cohort dimensions")
    for (s, m), row in data.items():
        p = folds / ("closed_" + s) / (m + ".npz")
        require(common.sha(p) == common.load(p.with_suffix(".json"))["sha256"], "Fold digest")
        with np.load(p, allow_pickle=False) as a:
            idx = a["query"]
            require(np.array_equal(idx, np.flatnonzero(study == common.ORDER.index(s))) and
                    np.array_equal(a["train"], np.flatnonzero(study != common.ORDER.index(s))), "Split")
            pred = a["classes"][a["logits"].argmax(axis=1)]
            values = evaluate.closed_metrics(y[idx], pred)
        for key, value in values.items():
            require(abs(float(value) - float(row[key])) <= 1e-14, f"{s} {m} {key}")
    print("PASS | 27 closed-set fits, 261139 cells per method, all counts and scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--folds", type=Path)
    args = parser.parse_args()
    verify()
    if args.roster or args.folds:
        if not (args.roster and args.folds):
            parser.error("Both local inputs are required for the optional closed-set check.")
        verify_closed(args.roster, args.folds)
