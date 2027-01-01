"""Checks for fixed study selection and local model integrity."""
import json
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from rootcell_annotate.cohort import RULE, STUDIES, candidates, source, validate_counts
from rootcell_annotate.cli import load_model


class BuildChecks(unittest.TestCase):
    def test_study_manifest(self):
        self.assertEqual([s["study"] for s in STUDIES], list(RULE["study_counts"]))
        self.assertEqual(sum(len(s["libraries"]) for s in STUDIES), 40)
        self.assertEqual(sum(RULE["study_counts"].values()), 261139)
        for s in STUDIES:
            self.assertEqual(RULE["study_counts"][s["study"]], sum(s["libraries"].values()))
            self.assertEqual(s["url"].split("/")[-1], s["study"] + ".h5ad.gz")

    def test_bad_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "sample.h5ad.gz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Source mismatch"):
                with source(folder, dict(study="sample", bytes=3, sha256="0"*64)):
                    self.fail("Unverified archive opened")

    def test_duplicate_resolution(self):
        import io
        spec = dict(study="SRP235541", libraries={"a": 2})
        with h5py.File(io.BytesIO(), "w") as h:
            obs = h.create_group("obs")
            obs["_index"] = np.array([b"a-1@@_1", b"a-2@@_1", b"a-1@@_2", b"a-2@@_2",
                                      b"a-2@@_3", b"a-1@@_3", b"b@@_3"])
            obs["Celltype"] = np.array([b"Root cortex"] * 3 + [b"Xylem"] * 4)
            obs["nCount_RNA"] = [1, 2, 3, 2, 1, 1, 3]
            kept = candidates(obs, spec)
        self.assertEqual(set(kept), {1, 5})
        keys = [k for k, _ in kept.values()]
        validate_counts(keys, spec)
        with self.assertRaises(ValueError):
            validate_counts(keys[:1]*2, spec)

    def test_empty_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "weights are missing"):
                load_model(tmp)

    def test_rule_integrity(self):
        import os
        original = Path(os.environ.get("ROOTCELL_MODEL", "rootcell-model"))
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "altered"
            shutil.copytree(original, copy)
            cal = copy / "calibration.json"
            model = copy / "model.json"
            data = json.loads(cal.read_bytes())
            data["threshold"] = 0.1
            cal.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_model(copy)
            lock = json.loads(model.read_bytes())
            lock.update(data)
            lock["calibration_sha256"] = hashlib.sha256(cal.read_bytes()).hexdigest()
            model.write_text(json.dumps(lock), encoding="utf8")
            text = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                           for p in (model, cal, copy / "model.txt"))
            (copy / "SHA256SUMS").write_text(text, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "decision rule"):
                load_model(copy)
