"""Gate 0 checks for the scPlantDB-only cohort. No expression fitting."""
import unittest

import pandas as pd

from src.data.scplantdb import BDR, CORE, decide, enumerate_lodo


def observation(barcode, copy, umi, label="Root stele", lib="BDR3", experiment="SRX7299165"):
    ident = f"{experiment}-{lib}-{copy}"
    return dict(study=BDR, SRX=experiment, physical_library=lib, full_barcode=barcode,
                ident=ident, Cell=ident+"@@_"+barcode, nCount_RNA=umi, role="WT",
                Celltype=label, canonical_label="Stele")


class CopySelection(unittest.TestCase):
    def test_tie_and_higher_counts_independent_of_file_order(self):
        rows = [observation("A-1",1,13),observation("A-1",2,13),
                observation("B-1",1,10),observation("B-1",2,20),
                observation("C-1",1,19),observation("C-1",2,11)]
        for order in (rows,rows[::-1]):
            data = decide(pd.DataFrame(order))
            keep = data[data.outcome=="kept_pair"].sort_values("full_barcode")
            self.assertEqual(list(keep.ident.str[-1]),["1","2","1"])
            self.assertEqual(list(keep.nCount_RNA),[13,20,19])

    def test_conflicts_before_mapping(self):
        data = decide(pd.DataFrame([observation("A-1",1,50,"Phloem"),
                                    observation("A-1",2,500,"Xylem")]))
        self.assertEqual(list(data.outcome),["label_conflict","label_conflict"])

    def test_suffix_and_physical_library_retained(self):
        data = decide(pd.DataFrame([observation("A-1",1,5), observation("A-2",2,8),
                                   observation("A-1",2,6,lib="BDR4"),
                                   observation("A-1",2,9,experiment="SRX7299166")]))
        self.assertTrue(data.outcome.eq("kept_single").all())

    def test_duplicated_identity_fails(self):
        with self.assertRaises(ValueError):
            decide(pd.DataFrame([observation("A-1",1,1)]*2))


class FoldCounts(unittest.TestCase):
    def test_each_order_and_holdout(self):
        counts = pd.DataFrame(100,columns=CORE,index=list("ABCD"))
        counts.loc["A","LRC"]=0
        folds = enumerate_lodo(counts)
        self.assertEqual(len(folds),12)
        self.assertFalse(folds.duplicated(["outer","inner"]).any())
        self.assertTrue(folds.train_LRC.ge(100).all())
        self.assertEqual(sum(folds.outer_held_zero=="LRC"),3)
        self.assertEqual(sum(folds.validation_zero=="LRC"),3)
        self.assertEqual(sum(folds.train_zero=="LRC"),0)

    def test_extreme_small_count_reported_only_below_ten(self):
        counts = pd.DataFrame(50,columns=CORE,index=list("ABC"))
        counts["Epidermis"]=[0,9,10]
        folds = enumerate_lodo(counts)
        self.assertEqual(len(folds),6)
        self.assertEqual(sum(folds.train_zero=="Epidermis"),2)
        self.assertEqual(sum(folds.train_1to9=="Epidermis"),2)
        self.assertFalse(folds.outer_endo_below_50.any())
