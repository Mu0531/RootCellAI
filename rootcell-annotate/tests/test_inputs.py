"""Small generated fixtures for local CPU inference and input validation."""
import csv
import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy import sparse
from scipy.io import mmwrite
import anndata as ad
from rootcell_annotate.cli import load_model, annotate
from rootcell_annotate.inputs import counts, align


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.lock, _ = load_model()
        cls.genes = cls.lock["catalog"]

    def test_invalid_counts(self):
        for value in (-1, 0.1, np.nan, np.inf, 2**31):
            with self.subTest(value=value), self.assertRaises(ValueError):
                counts(sparse.csr_matrix([[1.,value]]))
        with self.assertRaisesRegex(ValueError,"normalization"):
            counts(np.array([[10000],[10000],[10000]]))

    def test_insufficient_overlap(self):
        with self.assertRaisesRegex(ValueError,"overlap"):
            align(sparse.eye(2), ["SMB","SCR"], self.lock)
        with self.assertRaisesRegex(ValueError,"overlap"):
            align(sparse.eye(2), self.genes[:2], self.lock)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            align(sparse.eye(2), [self.genes[0], self.genes[0]+".1"], self.lock)

    def test_adapters(self):
        p = len(self.genes)
        raw = sparse.csr_matrix((np.ones(1500), (np.repeat([0,1,2],[400,1000,100]),
                                  np.arange(1500))), shape=(4,p))
        ids = ["a","b","c","d"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            d = ad.AnnData(raw.astype(float))
            d.obs_names = ids
            d.var_names = self.genes
            d.layers["counts"] = raw
            d.X.data *= .31
            h5 = folder/"fixture.h5ad"
            d.write_h5ad(h5)
            q = annotate(h5,folder/"from_h5")
            self.assertEqual(q["source"],"layers/counts")
            self.assertEqual(q["reasons"]["low_detected_genes"],1)
            self.assertEqual(q["reasons"]["no_mapped_umi"],1)
            with self.assertRaisesRegex(ValueError,"integer UMI"):
                annotate(h5,folder/"bad",layer="X")
            self.assertFalse((folder/"bad").exists())
            with self.assertRaisesRegex(ValueError,"empty output"):
                annotate(h5,folder/"from_h5")
            mmwrite(folder/"matrix.mtx",raw[:,::-1].T)
            (folder/"genes.tsv").write_text("\n".join(self.genes[::-1]),encoding="utf8")
            (folder/"barcodes.tsv").write_text("\n".join(ids),encoding="utf8")
            q2 = annotate(folder,folder/"from_10x")
            self.assertEqual(q["labels"],q2["labels"])
            self.assertEqual((folder/"from_10x/annotations.tsv").read_bytes(),
                             (folder/"from_h5/annotations.tsv").read_bytes())


if __name__ == "__main__":
    unittest.main()
