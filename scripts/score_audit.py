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
    print("Method and score          Gain (pp)  Positive  Risk (pp)   Gap (pp)  MAD (pp)   Criteria 1-4")
    for score, row in audit().items():
        flags = " ".join("pass" if passed else "fail" for passed in row["criteria"])
        print(f"{score:25} {row['gain']:+9.4f}  {row['positive']:>4}/5   "
              f"{row['risk']:+9.4f}  {row['gap']:+9.4f}  {row['mad']:8.4f}   {flags}")
    print("The four-criterion screen is descriptive. Only lightgbm:max_logit is the primary comparison.")
