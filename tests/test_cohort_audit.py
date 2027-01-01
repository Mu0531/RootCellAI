"""Synthetic intake fixtures live only in temporary test directories."""
import gzip
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import cohort_audit
from src.data.inspect_inputs import inspect, HDF5_MAGIC

URL = "https://zenodo.org/records/example/files/table.txt"
LABEL = b"barcode\tannotation\nabc\tclass1\n"
ITEM = {"url": URL, "path": "cellblaster/table.txt", "group": "labels",
        "format": "label_table", "published_md5": hashlib.md5(LABEL, usedforsecurity=False).hexdigest()}
STUDY = {"study": "SRP1", "bioproject": "PRJNA1", "files": [ITEM]}
HEADER = "study_accession\tsecondary_study_accession\tsample_accession\texperiment_accession\trun_accession\n"


class Reply(io.BytesIO):
    status = 200

    def __init__(self, content, length=None):
        super().__init__(content)
        self.headers = Message()
        self.headers["Content-Length"] = str(length if length is not None else len(content))

    def geturl(self):
        return URL


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        raw = patch.object(cohort_audit, "RAW", self.root)
        raw.start()
        self.addCleanup(raw.stop)
        self.path = self.root / "fixture"

    def test_missing_is_not_pass(self):
        result = cohort_audit.audit([STUDY], [])
        self.assertEqual(result["gate"], "BLOCKED")
        self.assertEqual(result["totals"], {"MISSING": 1})

    def test_download_receipt_and_reuse(self):
        with patch("cohort_audit.urllib.request.urlopen", return_value=Reply(LABEL)) as request:
            self.assertEqual(cohort_audit.fetch(STUDY, ITEM), "FETCHED")
            self.assertEqual(cohort_audit.fetch(STUDY, ITEM), "EXISTS")
            self.assertEqual(request.call_count, 1)
        result = cohort_audit.audit([STUDY], [])
        self.assertEqual(result["gate"], "REVIEW_REQUIRED")
        self.assertIsNotNone(result["files"][0]["retrieved_utc"])
        self.assertEqual(result["files"][0]["sha256"], hashlib.sha256(LABEL).hexdigest())
        cohort_audit.target(ITEM).write_bytes(b"damaged")
        self.assertEqual(cohort_audit.audit([STUDY], [])["totals"], {"ERROR": 1})

    def test_md5_mismatch_is_not_installed(self):
        with patch("cohort_audit.urllib.request.urlopen", return_value=Reply(b"bad")):
            with self.assertRaisesRegex(ValueError, "MD5"):
                cohort_audit.fetch(STUDY, ITEM)
        self.assertFalse(cohort_audit.target(ITEM).exists())

    def test_receipted_copy(self):
        with patch("cohort_audit.urllib.request.urlopen", return_value=Reply(LABEL)):
            cohort_audit.fetch(STUDY, ITEM)
        with patch.object(cohort_audit, "STAGED", self.root / "copy"):
            self.assertEqual(cohort_audit.stage_copy(ITEM), "STAGED")
            self.assertEqual(cohort_audit.stage_copy(ITEM), "VERIFIED")
            copy = cohort_audit.STAGED / ITEM["path"]
            self.assertEqual(copy.read_bytes(), LABEL)
            original = cohort_audit.target(ITEM)
            default_open = Path.open
            def restricted(path, *args, **kwargs):
                if path == original:
                    raise PermissionError
                return default_open(path, *args, **kwargs)
            with patch.object(Path, "open", restricted):
                self.assertEqual(cohort_audit.readable_input(ITEM), copy)
                copy.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                    cohort_audit.readable_input(ITEM)
            self.assertEqual(original.read_bytes(), LABEL)

    def test_truncated_is_not_installed(self):
        with patch("cohort_audit.urllib.request.urlopen", return_value=Reply(LABEL, len(LABEL)+1)):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                cohort_audit.fetch(STUDY, ITEM)
        self.assertFalse(cohort_audit.target(ITEM).exists())
        self.assertEqual(list(self.root.rglob("*.part")), [])

    def test_existing_invalid_is_preserved(self):
        dest = cohort_audit.target(ITEM)
        dest.parent.mkdir()
        dest.write_bytes(b"do not overwrite")
        with patch("cohort_audit.urllib.request.urlopen") as request:
            self.assertEqual(cohort_audit.fetch(STUDY, ITEM), "EXISTS")
            request.assert_not_called()
        self.assertEqual(dest.read_bytes(), b"do not overwrite")
        self.assertEqual(cohort_audit.audit([STUDY], [])["totals"], {"INVALID": 1})

    def test_untrusted_path(self):
        with self.assertRaises(ValueError):
            cohort_audit.target({"path": "../outside"})

    def test_umi_table_and_damage(self):
        for body, status in [(b",x,y\na,1,0\n", "SCREENED"), (b",x,x\na,1,2\n", "INVALID"),
                             (b",x,y\na,-1,0\n", "INVALID"), (b",x,y\na,0,0\n", "INVALID"),
                             (b",x,y\na,1.5,0\n", "INVALID")]:
            self.path.write_bytes(gzip.compress(body))
            self.assertEqual(inspect(self.path, STUDY, {"format": "umi_csv"})[0]["status"], status)
        self.path.write_bytes(b"no gzip")
        self.assertEqual(inspect(self.path, STUDY, {"format": "umi_csv"})[0]["status"], "INVALID")

    def test_archive_screen_does_not_extract(self):
        for fmt, filename, payload in [
            ("matrix_tar", "matrix.mtx.gz",
             gzip.compress(b"%%MatrixMarket matrix coordinate integer general\n%\n2 2 1\n1 1 1\n")),
            ("h5_tar", "library.h5", HDF5_MAGIC + bytes(64))
        ]:
            with tarfile.open(self.path, "w:gz") as archive:
                member = tarfile.TarInfo(filename)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
            self.assertEqual(inspect(self.path, STUDY, {"format": fmt})[0]["status"], "SCREENED")
            self.assertFalse((self.root / filename).exists())
        self.path.write_bytes(b"broken")
        self.assertEqual(inspect(self.path, STUDY, {"format": "h5_tar"})[0]["status"], "INVALID")

    def test_shared_run(self):
        studies = []
        for i in (1, 2):
            item = {"group": "runs", "path": f"{i}.tsv", "format": "ena_tsv", "url": "test"}
            cohort_audit.target(item).write_text(HEADER + f"PRJNA{i}\tSRP{i}\tSAMN1\tSRX1\tSRR1\n")
            studies.append({"study": f"SRP{i}", "bioproject": f"PRJNA{i}", "files": [item]})
        result = cohort_audit.audit(studies, [])
        self.assertEqual(result["gate"], "BLOCKED")
        self.assertIn("Shared run", result["overlap_or_source_flags"][0])

    def test_wrong_study(self):
        self.path.write_text(HEADER + "PRJNA5\tSRP5\tSAMN1\tSRX1\tSRR1\n")
        self.assertEqual(inspect(self.path, STUDY, {"format": "ena_tsv"})[0]["status"], "INVALID")

    def test_local_manifest(self):
        manifest = json.loads(cohort_audit.MANIFEST.read_text(encoding="utf-8"))
        with cohort_audit.SAMPLES.open(encoding="utf-8", newline="") as source:
            samples = list(cohort_audit.csv.DictReader(source))
        cohort_audit.validate(manifest["studies"], samples)
        with self.assertRaisesRegex(ValueError, "reused GEO"):
            cohort_audit.validate(manifest["studies"], samples + [samples[0]])


if __name__ == "__main__":
    unittest.main()
