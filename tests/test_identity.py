"""Regression tests for count and barcode verification. No study files required."""
import unittest

import numpy as np
from src.data.counts import check_matrix, ordered_csc
from check_identity import normalise, match_status


class IdentityTests(unittest.TestCase):
    def test_suffix_rules_are_scoped(self):
        core="AAACCTGCACTTAACG"
        self.assertEqual(normalise(core+"-2","original"),core+"-2")
        self.assertEqual(normalise(core+"-2","gem2_to_local1"),core+"-1")
        with self.assertRaises(ValueError):
            normalise(core+"-1","gem2_to_local1")
        with self.assertRaises(ValueError):
            normalise(core,"original")

    def test_multiplicity(self):
        hit=("source-A","Endodermis")
        self.assertEqual(match_status([]),"unmatched")
        self.assertEqual(match_status([hit]),"single")
        self.assertEqual(match_status([hit,("source-B","Endodermis")]),"multiple_same")
        self.assertEqual(match_status([hit,("source-B","Cortex")]),"conflict")

    def test_unsorted_count_alignment(self):
        p,i,d=ordered_csc(np.array([1,0,1]),np.array([0,0,1]),np.array([2,3,4]),2,2)
        self.assertEqual(d.tolist(),[3,2,4])
        self.assertEqual(i.tolist(),[0,1,1])
        bc=["A"*16+"-1","C"*16+"-1"]
        self.assertEqual(check_matrix(["a","b"],bc,p,i,d)["total_umi"],9)
        with self.assertRaises(ValueError):
            check_matrix(["a","b"],bc,p,np.array([1,1,1]),d)
        with self.assertRaises(ValueError):
            check_matrix(["a","b"],bc,p,i,np.array([1,-2,3]))
        with self.assertRaises(ValueError):
            check_matrix(["a","b"],bc,p,i,np.array([1.0,2.5,3.0]))


if __name__=="__main__":
    unittest.main()
