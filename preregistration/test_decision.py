"""Abstract arithmetic fixtures. These tests have no access to a dry packet or to cell labels."""
from fractions import Fraction as F
import unittest

from decision import (NEW, OLD, TISSUES, ENDO, CANDIDATE, REFERENCE, rotations, denominators,
                      required_positive, judge, descriptive_views)
from score_lock import inclusive_upper, negative_max


def synthetic(studies=NEW):
    rows = []
    for s, ts in rotations(studies).items():
        for t in ts:
            known, unknown, endo = denominators(s,t)
            for method in (REFERENCE,CANDIDATE):
                b = method == CANDIDATE
                rows.append(dict(study=s, held=t, method=method, known_n=known, unknown_n=unknown, endo_n=endo,
                                 matched_coverage=F(9,10), matched_unknown_reject=F(50+10*b,100),
                                 matched_risk=F(9+b,100), matched_endo=F(90-2*b,100) if endo else None,
                                 deployed_coverage=F(90+5*b,100), deployed_unknown_reject=F(1,2),
                                 deployed_risk=F(1,10), deployed_endo=F(9,10) if endo else None))
    return rows


def candidate(rows):
    return [r for r in rows if r["method"] == CANDIDATE]


class Primary(unittest.TestCase):
    def test_inclusive_boundaries(self):
        rows = synthetic()
        result = judge(reversed(rows))
        self.assertEqual(result["criteria"], [True]*4)
        self.assertEqual((result["n_rotations"],result["n_endo_applicable"]),(28,23))
        self.assertEqual(result["required"],4)
        self.assertTrue(result["confirmed"])

    def test_all_four_constraints_independent(self):
        eps = F(1,10**15)
        for i, (key, value) in enumerate([("matched_unknown_reject",F(3,5)-eps), ("matched_risk",F(1,10)+eps),
                                         ("matched_endo",F(88,100)-eps), ("deployed_coverage",F(95,100)+eps)]):
            rows = synthetic()
            candidate(rows)[0][key] = value
            out = judge(rows)
            self.assertEqual(out["criteria"],[j != i for j in range(4)])
            self.assertFalse(out["confirmed"])

    def test_strict_direction(self):
        for lim in (3,4):
            rows = synthetic()
            for r in candidate(rows):
                r["matched_unknown_reject"] = F(3,4) if r["study"] in NEW[:lim] else F(1,2)
            out = judge(rows)
            self.assertEqual(out["positive"],lim)
            self.assertEqual(out["confirmed"],lim==4)

    def test_four_requires_separate_roster(self):
        for absent in NEW:
            studies = tuple(s for s in NEW if s != absent)
            rows = synthetic(studies)
            for r in candidate(rows):
                r["matched_unknown_reject"] = F(7,10) if r["study"] != studies[0] else F(1,2)
            with self.assertRaises(ValueError):
                judge(rows)
            with self.assertRaises(ValueError):
                judge(rows, studies=studies)
            out = judge(rows, studies=studies, registered_four=studies)
            self.assertEqual((out["required"],out["positive"]),(3,3))
            self.assertTrue(out["confirmed"])
            for r in candidate(rows):
                if r["study"] == studies[1]:
                    r["matched_unknown_reject"] = F(1,2)
            self.assertFalse(judge(rows, studies=studies, registered_four=studies)["confirmed"])

    def test_hard_stop(self):
        for k in (0,1,2,3,6,True,4.0):
            with self.assertRaises(ValueError):
                required_positive(k)
        with self.assertRaises(ValueError):
            judge(synthetic(NEW[:3]), studies=NEW[:3], registered_four=NEW[:3])

    def test_two_equal_weight_orders(self):
        rows = synthetic()
        for r in candidate(rows):
            first = r["study"] == NEW[0]
            r["matched_unknown_reject"] = F(1) if first else F(1,2)
            if r["held"] != ENDO:
                r["matched_endo"] = F(4,5) if first else F(9,10)
        out = judge(rows)
        self.assertEqual(out["rejection_improvement_pp"], 10)
        self.assertEqual(out["gap_delta_pp"], 1.2)
        self.assertEqual(out["secondary_study_equal_gap_pp"], 2)
        self.assertFalse(out["confirmed"])

    def test_mad_before_averaging_and_absolute_gaps(self):
        rows = synthetic()
        for r in candidate(rows):
            offset = 1 if TISSUES.index(r["held"]) % 2 else -1
            r["deployed_coverage"] = F(90+offset*6,100)
            if r["held"] != ENDO:
                r["matched_endo"] = F(90+offset*3,100)
        out = judge(rows)
        self.assertEqual((out["locked_mad_pp"], out["gap_delta_pp"]), (6,3))
        self.assertFalse(out["confirmed"])

    def test_missing_duplicate_background_and_other_methods(self):
        for r in (synthetic()[:-1], synthetic()+synthetic()[:1], synthetic()[2:]):
            with self.assertRaises(ValueError):
                judge(r)
        for key, val in (("study", OLD[0]), ("method","lightgbm:msp_b"), ("held","Columella"),
                         ("unknown_n",0), ("known_n",None), ("endo_n",0), ("deployed_coverage",0),
                         ("matched_risk",float("nan")), ("matched_endo",None), ("matched_coverage",.89),
                         ("deployed_unknown_reject",True), ("deployed_risk",float("inf"))):
            rows = synthetic()
            rows[0][key] = val
            with self.assertRaises(ValueError):
                judge(rows)

    def test_sensitivities_cannot_vote(self):
        rows = synthetic()
        for r in candidate(rows):
            r["matched_unknown_reject"] = F(1) if r["study"] == NEW[1] else F(1,2)
        views = descriptive_views(rows)
        self.assertEqual(views["ten_x_only"]["rejection_improvement_pp"],0)
        self.assertEqual(views["laboratory_clusters"]["rejection_improvement_pp"],12.5)
        self.assertTrue(all("confirmed" not in v for v in views.values()))


class Score(unittest.TestCase):
    def test_shift_is_not_cancelled(self):
        a = [1,4,-3,2,1]
        self.assertEqual(negative_max([x+5 for x in a]), negative_max(a)-5)
        with self.assertRaises(ValueError):
            negative_max([1,2,3,4,float("nan")])

    def test_first_inclusive_tie(self):
        groups = {s:[-3]*8+[-2]*2 for s in range(8)}
        self.assertEqual(inclusive_upper(groups),-2)
        groups[0] = [-9]*1000
        self.assertEqual(inclusive_upper(groups),-2)
        with self.assertRaises(ValueError):
            inclusive_upper({s:[1] for s in range(7)})

    def test_integer_mass(self):
        groups = {s:[1]*(n-1)+[2] for s,n in enumerate([941,947,953,967,971,977,983,991])}
        self.assertEqual(inclusive_upper(groups),1)
        self.assertEqual(inclusive_upper({s:[1]*9+[2] for s in range(8)}),1)
