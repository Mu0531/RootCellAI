"""Pure, fail-closed decision on aggregate rates. No I/O, models, raw scores or automatic study selection."""
from fractions import Fraction
from decimal import Decimal
from math import isfinite

CANDIDATE = "lightgbm:max_logit"
REFERENCE = "mlp11:msp_b"
OLD = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
TISSUES = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele")
ENDO = "Endodermis"
SUPPORT = {
    "SRP166333": (0,1125,1246,2905,0,5392),
    "SRP169576": (1290,2942,3720,6961,3403,4431),
    "SRP267870": (7824,14438,15134,21215,17640,39093),
    "SRP285817": (595,243,350,465,1060,2862),
    "SRP394711": (6891,8943,6580,12233,8363,11411)
}
NEW = tuple(SUPPORT)
TARGET = Fraction(9, 10)
FIELDS = {"study", "held", "method", "known_n", "unknown_n", "endo_n", "matched_coverage",
          "matched_unknown_reject", "matched_risk", "matched_endo", "deployed_coverage",
          "deployed_unknown_reject", "deployed_risk", "deployed_endo"}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def required_positive(k):
    need(type(k) is int and k >= 4, "Hard stop below four new studies")
    need(k <= 5, "Unregistered study tier")
    return (3*k+3)//4


def ratio(x):
    need(type(x) in (int, float, Decimal, Fraction) and isfinite(x) and 0 <= x <= 1,
         "Expected a finite proportion")
    return Fraction(str(x))


def mean(items):
    values = tuple(items)
    need(len(values) > 0, "Undefined mean")
    return sum(values, Fraction(0))/len(values)


def rotations(studies):
    return {s:tuple(t for t,n in zip(TISSUES, SUPPORT[s]) if n >= 50) for s in studies}


def denominators(s, t):
    counts = dict(zip(TISSUES, SUPPORT[s]))
    return sum(counts.values())-counts[t], counts[t], 0 if t == ENDO else counts[ENDO]


def _parse(rows, studies):
    eligible = rotations(studies)
    expected = {(s,t,m) for s, ts in eligible.items() for t in ts for m in (CANDIDATE, REFERENCE)}
    data = {}
    for r in rows:
        need(set(r) == FIELDS, "Missing or extraneous primary fields")
        key = s,t,m = r["study"], r["held"], r["method"]
        need(key in expected and key not in data, "Background, sensitivity, unexpected or duplicate row")
        ns = r["known_n"], r["unknown_n"], r["endo_n"]
        need(all(type(n) is int for n in ns) and ns == denominators(s,t), "Changed denominator")
        c = ratio(r["matched_coverage"])
        deploy = ratio(r["deployed_coverage"])
        need(c == TARGET and deploy > 0, "Matching target or undefined deployment risk")
        u, risk = ratio(r["matched_unknown_reject"]), ratio(r["matched_risk"])
        ratio(r["deployed_unknown_reject"])
        ratio(r["deployed_risk"])
        if t == ENDO:
            need(r["matched_endo"] is None and r["deployed_endo"] is None, "Held class is inapplicable")
            gap = None
        else:
            gap = abs(ratio(r["matched_endo"])-c)
            ratio(r["deployed_endo"])
        data[key] = u, risk, gap, abs(deploy-TARGET)
    need(set(data) == expected, "Incomplete primary table")
    return eligible, data


def _summarize(eligible, data, weights):
    """Weights are applied after averaging tissues, except in the primary gap."""
    studies = tuple(weights)

    def average_study(f, group=studies):
        valid = list(group)
        need(bool(valid), "Empty study group")
        return sum(weights[s]*f(s) for s in valid) / sum(weights[s] for s in valid)

    def difference(s,t,i):
        return data[s,t,CANDIDATE][i] - data[s,t,REFERENCE][i]

    by_study = {s:mean(difference(s,t,0) for t in eligible[s]) for s in studies}
    improvement = average_study(by_study.__getitem__)
    risk = average_study(lambda s: mean(difference(s,t,1) for t in eligible[s]))
    gap = mean(average_study(lambda s:difference(s,t,2), [s for s in studies if t in eligible[s]])
               for t in TISSUES if t != ENDO)
    sensitivity = average_study(lambda s:mean(difference(s,t,2) for t in eligible[s] if t != ENDO))
    mad = average_study(lambda s:mean(data[s,t,CANDIDATE][3] for t in eligible[s]))
    return (improvement, risk, gap, mad), by_study, sensitivity


def _report(values):
    return dict(zip(("rejection_improvement_pp", "risk_delta_pp", "gap_delta_pp", "locked_mad_pp"),
                    (float(100*x) for x in values)))


def judge(rows, *, studies=NEW, registered_four=None):
    """Default to the mandatory five studies. A four-study tier needs a separate explicit roster."""
    studies = tuple(studies)
    required = required_positive(len(studies))
    need(len(studies) == len(set(studies)) and not set(studies).intersection(OLD), "Study isolation")
    need(studies == tuple(s for s in NEW if s in studies), "Unexpected study or order")
    if len(studies) == 4:
        need(registered_four is not None and tuple(registered_four) == studies, "No silent fallback")
    else:
        need(studies == NEW and registered_four is None, "Five-study lock")
    eligible, data = _parse(rows, studies)
    n = sum(map(len, eligible.values()))
    applicable = sum(t != ENDO for ts in eligible.values() for t in ts)
    if len(studies) == 5:
        need((n, applicable) == (28, 23), "Rotation drift")
    values, by_study, secondary = _summarize(eligible, data, dict.fromkeys(studies, Fraction(1)))
    improvement, risk, gap, mad = values
    positive = sum(v > 0 for v in by_study.values())
    passed = [improvement >= Fraction(1,10) and positive >= required, risk <= Fraction(1,100),
              gap <= Fraction(2,100), mad <= Fraction(5,100)]
    return dict(K_new=len(studies), n_rotations=n, n_endo_applicable=applicable, positive=positive,
                required=required, per_study_pp={s:float(100*x) for s,x in by_study.items()},
                secondary_study_equal_gap_pp=float(100*secondary), criteria=passed,
                confirmed=all(passed), **_report(values))


def descriptive_views(rows):
    """Report-only views. No fallback decision or retraining."""
    eligible, data = _parse(rows, NEW)
    cluster = {s:Fraction(1, 2) if s in ("SRP267870", "SRP394711") else Fraction(1) for s in NEW}
    ten_x = {s:Fraction(1) for s in NEW if s != "SRP169576"}
    return {key:_report(_summarize(eligible,data,w)[0]) for key,w in
            (("laboratory_clusters",cluster), ("ten_x_only",ten_x))}
