"""Read-only Amendment 1. Run python -B amendment1_check.py <final-summary-directory>.
Needs rotations.csv and decision.json. Uses primary_exact.csv when present.
This separate result does not write to the v1.0 output or change its verdict.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECISION_SHA = "b0a86ffdb3e37b5ba22ba792782f5534c9485ccaf54465171c7b8fbd4f968690"
CANDIDATE = "lightgbm:max_logit"
COMPARATOR = "lightgbm:msp_b"

def require(ok, why):
    if not ok:
        raise ValueError(why)

def population():
    # Parse only the two literal tables from the committed decision implementation.
    # No import of the formal runner or execution of decision.py.
    suffix = "artifacts/public_release_v2/prereg/decision.py"
    paths = [HERE / suffix, HERE / "decision.py", HERE.parent.parent / suffix]
    source = next((p for p in paths if p.is_file()), None)
    require(source is not None, "Missing locked decision.py alongside bundle or in project")
    data = source.read_bytes()
    require(hashlib.sha256(data).hexdigest() == DECISION_SHA, "decision.py hash mismatch")
    literals = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(data).body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("SUPPORT", "TISSUES")}
    result = {}
    for s, counts in literals["SUPPORT"].items():
        result[s] = {t: (sum(counts)-n, n) for t, n in zip(literals["TISSUES"], counts) if n >= 50}
    require(len(result)==5 and sum(map(len, result.values()))==28, "Population mismatch")
    return result

def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def rate(value):
    x = F(value)
    require(0 <= x <= 1, "Unknown rejection rate must be a proportion")
    return x

def reported(value, nk, nu):
    # A matched tie uses an integer number of unknowns plus alpha times another
    # integer. Its reduced rate has denominator <= 10 * N_known * N_unknown.
    # Decimal summaries contain up to 17 significant digits. Recover an exact
    # rational only when no other feasible denominator can round to that value.
    x = rate(value)
    if "/" in value:
        return x, F(0)
    cap = 10 * nk * nu
    f = float(x)
    y = F.from_float(f)
    epsilon = F.from_float(math.ulp(f)) / 2
    simple = y.limit_denominator(cap)
    if float(simple)==f and F(1, simple.denominator*cap) > abs(simple-y)+epsilon:
        return simple, F(0)
    return y, epsilon

def check(folder):
    folder = Path(folder)
    studies = population()
    verdict = json.loads((folder/"decision.json").read_text(encoding="utf-8-sig"))
    flags = verdict.get("criteria")
    require(isinstance(flags,list) and len(flags)==4 and all(type(x) is bool for x in flags)
            and verdict.get("confirmed") is all(flags), "Missing or inconsistent v1.0 verdict")
    require((verdict.get("K_new"),verdict.get("n_rotations"),verdict.get("n_endo_applicable"))==(5,28,23),
            "Incomplete v1.0 population")
    exact = {}
    if (folder/"primary_exact.csv").is_file():
        for row in rows(folder/"primary_exact.csv"):
            if row["study"] in studies and row["method"] == CANDIDATE:
                key = (row["study"],row["held"])
                require(key not in exact, "Duplicate primary rotation")
                exact[key] = rate(row["matched_unknown_reject"])
        require(set(exact)=={(s,t) for s in studies for t in studies[s]}, "Incomplete primary_exact.csv")
    points = {}
    for row in rows(folder/"rotations.csv"):
        s,t,m = row["study"], row["held"], row["method"]
        if s not in studies or row["mode"]!="matched" or m not in (CANDIDATE,COMPARATOR):
            continue
        key = s,t,m
        require(row.get("cohort","new")=="new" and t in studies[s] and key not in points,
                "Unexpected or duplicate rotation "+str(key))
        nk,nu = studies[s][t]
        require((int(row["known_n"]),int(row["unknown_n"]))==(nk,nu), "Denominator drift")
        require(float(F(row["coverage"]))==0.9, "Known coverage is not matched at 90%")
        x,err = reported(row["unknown_reject"],nk,nu)
        if m==CANDIDATE and exact:
            require(float(exact[s,t])==float(x), "Two candidate summaries disagree")
            x,err=exact[s,t],F(0)
        points[key]=x,err
    per_study={}
    uncertainty=F(0)
    for s, tissues in studies.items():
        delta=F(0)
        for t in tissues:
            for m in (COMPARATOR,CANDIDATE):
                require((s,t,m) in points, "Missing "+m+" at "+s+"/"+t)
            a,e=points[s,t,CANDIDATE]
            b,h=points[s,t,COMPARATOR]
            delta+=a-b
            uncertainty+=(e+h)/(len(tissues)*len(studies))
        per_study[s]=100*delta/len(tissues)
    gain=sum(per_study.values(),F(0))/len(studies)
    err=100*uncertainty
    require(gain-err>3 or gain+err<=3, "CSV precision insufficient to determine strict 3 pp boundary")
    passed=gain>3
    return dict(metric="matched_unknown_reject",contrast="lightgbm:max_logit minus lightgbm:msp_b",
                K_new=5,n_rotations=28,per_study_pp={s:float(v) for s,v in per_study.items()},
                difference_pp=float(gain),rounding_bound_pp=float(err),strictly_greater_than_3pp=passed,
                v1_0_criteria=flags,v1_0_confirmed=verdict["confirmed"],
                amended_confirmed=verdict["confirmed"] and passed)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("summary_dir",type=Path)
    args=ap.parse_args()
    print(json.dumps(check(args.summary_dir),allow_nan=False,sort_keys=True))
