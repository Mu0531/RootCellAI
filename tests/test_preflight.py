"""Offline protocol fixtures for the cohort audit. No model fitting."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from src.data.partitions import CLASSES, STUDIES, apportion, assign, build, study_support
from src.data.preflight import MAP, PANEL, quality, read, require_memory


def fixture():
    rows = [(s,c,f"{s}|{c}|{i}") for j,s in enumerate(STUDIES) for c in CLASSES for i in range(50+j*7)]
    return pd.DataFrame(rows,columns=["study","canonical_label","stable_id"]).set_index("stable_id")


class Cohort(unittest.TestCase):
    def test_dispatch_limit(self):
        with patch("src.data.preflight.available",return_value=2**31-1):
            with self.assertRaisesRegex(ValueError,"paused"):
                require_memory()
        with patch("src.data.preflight.available",return_value=2**31):
            require_memory()

    def test_qc_both_limits(self):
        self.assertEqual(quality(np.array([200,201,199,200]),np.array([1,0,500,0])).tolist(),
                         [True,False,False,False])

    def test_mapping(self):
        x = read(MAP)
        self.assertFalse(x.duplicated(["study","source_label"]).any())
        self.assertEqual(set(x.canonical_label),set(CLASSES+[""]))
        self.assertFalse(x.decision.str.startswith("proposed").any())
        for name in ["Root hair","Non-hair","Root epidermis"]:
            self.assertEqual(set(x[x.source_label==name].canonical_label),{"Epidermis"})
        self.assertTrue(x[x.canonical_label==""].decision.eq("outside_closed_set").all())

    def test_panel_order(self):
        self.assertEqual(read(PANEL).agi.tolist(),["AT3G11430","AT5G58860","AT5G41040",
                                                   "AT5G22500","AT3G44540","AT3G44550"])

    def test_below_50_stops(self):
        x = fixture()
        with self.assertRaisesRegex(ValueError,STUDIES[0]):
            study_support(x.drop(f"{STUDIES[0]}|Endodermis|0"))

    def test_two_studies_stop(self):
        x = fixture()
        with self.assertRaisesRegex(ValueError,"fewer than three"):
            study_support(x[~(x.study.isin(STUDIES[:2]) & (x.canonical_label=="Stele"))])


class Partitions(unittest.TestCase):
    def test_exact_margins_and_rounding(self):
        rows,cols = [1,1,1,5,17,12],[7,9,21]
        m = apportion(rows,cols,list("abcdef"),"test")
        np.testing.assert_array_equal(m.sum(axis=1),rows)
        np.testing.assert_array_equal(m.sum(axis=0),cols)
        self.assertTrue(np.all(abs(m-np.outer(rows,cols)/sum(rows))<1))

    def test_impossible_margin(self):
        with self.assertRaisesRegex(ValueError,"impossible"):
            apportion([4,5],[5,5],["a","b"],"impossible")

    def test_duplicate_id_stops(self):
        x = fixture().iloc[:2]
        with self.assertRaisesRegex(ValueError,"repeated ID"):
            assign(pd.concat([x,x]),{"one":2,"two":2},"test")

    def test_stable_under_permutation(self):
        x = fixture()
        caps = {1:500,2:400,3:len(x)-900}
        a = assign(x,caps,"test")
        b = assign(x.iloc[::-1],caps,"test")
        pd.testing.assert_series_equal(a.sort_index(),b.sort_index())

    def test_no_outer_leakage_and_exact_pairs(self):
        x = fixture()
        outer,inner,folds,_,_ = build(x)
        self.assertEqual(folds.design.value_counts().to_dict(),{"A":12,"B":12,"LODO":4,"random":5})
        self.assertEqual(set(outer.stable_id),set(x.index))
        for s,part in inner.groupby("outer"):
            self.assertEqual(set(part.stable_id),set(x[x.study!=s].index))
            self.assertTrue(part.stable_id.is_unique)
            self.assertTrue(part.B.eq(part.stable_id.map(x.study)).all())
            self.assertEqual(part.A.value_counts().to_dict(),part.B.value_counts().to_dict())

    def test_rare_training_class_stops(self):
        x = fixture()
        rare = x[x.canonical_label=="Cortex"].groupby("study").head(4)
        with self.assertRaisesRegex(ValueError,"Training support failed"):
            build(pd.concat([x[x.canonical_label!="Cortex"],rare]))
