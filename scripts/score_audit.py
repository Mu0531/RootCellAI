"""Descriptive application of the four numerical criteria to recorded scores only."""
import csv
from fractions import Fraction
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "mlp11:msp_b"


def audit():
    with (ROOT / "results/k9/rotations.csv").open(encoding="utf-8-sig", newline="") as stream:
        data = [r for r in csv.DictReader(stream) if r["cohort"] == "new"]
    by_key = {(r["method"], r["mode"], r["study"], r["held"]): r for r in data}
    methods = sorted({r["method"] for r in data})
    keys = sorted((s, t) for m, mode, s, t in by_key if m == REFERENCE and mode == "matched")
    studies = sorted({s for s, _ in keys})
    tissues = sorted({t for _, t in keys if t != "Endodermis"})
    if len(keys) != 28 or len(studies) != 5 or len(tissues) != 5 or len(data) != len(by_key) or len(by_key) != 56 * len(methods):
        raise ValueError("Unexpected study, rotation or score inventory")

    def metric(m, s, t, name, mode="matched"):
        return Fraction(by_key[m, mode, s, t][name])

    result = {}
    for m in methods:
        def contrast(s, t, field):
            return 100 * (metric(m, s, t, field) - metric(REFERENCE, s, t, field))

        def per_study(fn):
            return [mean(fn(s, t) for ss, t in keys if ss == s) for s in studies]

        gains = per_study(lambda s, t: contrast(s, t, "unknown_reject"))
        gain = mean(gains)
        positive = sum(g > 0 for g in gains)
        risk = mean(per_study(lambda s, t: contrast(s, t, "risk")))
        # Absolute gaps are already calculated separately within each rotation.
        gap = mean(mean(contrast(s, t, "gap") for s, tt in keys if t == tt) for t in tissues)
        mad = 100 * mean(per_study(lambda s, t: metric(m, s, t, "abs_miss", "deployed")))
        flags = (gain >= 10 and positive >= 4, risk <= 1, gap <= 2, mad <= 5)
        result[m] = dict(gain=float(gain), positive=positive, risk=float(risk), gap=float(gap),
                         mad=float(mad), criteria=flags, passes=all(flags))
    return result


if __name__ == "__main__":
    for score, r in audit().items():
        print(score, *(f"{r[k]:+.4f}" for k in ("gain", "positive", "risk", "gap", "mad")),
              "".join(str(int(v)) for v in r["criteria"]))
