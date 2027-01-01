"""Audit the scPlantDB root cohort and check the historical GEO sample mapping."""
from __future__ import annotations

import argparse
import csv
import json
from http.client import HTTPException
import os
import re
import shutil
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from src.data.inspect_inputs import BLOCK, hashes, inspect, require

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
STAGED = ROOT / "data/interim/verified"
OUT = ROOT / "results/cohort_audit"
MANIFEST = ROOT / "configs/datasets.yaml"
SAMPLES = ROOT / "data/metadata/samples.csv"
HOSTS = {"runs": "www.ebi.ac.uk", "labels": "zenodo.org", "counts": "ftp.ncbi.nlm.nih.gov"}
FORMATS = {"runs": {"ena_tsv"}, "labels": {"label_table"},
           "counts": {"matrix_tar", "h5_tar", "umi_csv"}}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_text(path: Path, value: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                     newline="\n", suffix=".tmp", delete=False) as handle:
        handle.write(value)
    Path(handle.name).replace(path)


def save_json(path, obj):
    atomic_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def target(item):
    path = (RAW / item["path"]).resolve()
    require(path.is_relative_to(RAW.resolve()), "path outside data/raw")
    return path


def validate(studies, samples):
    ids, paths, geo = set(), set(), set()
    for st in studies:
        sid = st["study"]
        require(re.fullmatch(r"SRP\d+", sid) and sid not in ids, "duplicate or invalid study")
        ids.add(sid)
        groups = set()
        for item in st["files"]:
            group, url = item["group"], urlsplit(item["url"])
            require(group in HOSTS and group not in groups, "unknown or repeated file group")
            require(url.scheme == "https" and url.hostname == HOSTS[group], "unexpected source")
            require(item["format"] in FORMATS[group], "wrong format for group")
            path = target(item)
            require(path not in paths, "duplicate input path")
            if group == "labels":
                require(re.fullmatch("[a-f0-9]{32}", item.get("published_md5", "")), "missing MD5")
            if group == "counts":
                require(st["scope"] != "perturbation_only", "perturbation-only expression input")
            paths.add(path)
            groups.add(group)
        require({"labels", "runs"} <= groups, "no metadata entry")
    for row in samples:
        gsm = row["geo_sample"]
        require(row["study"] in ids and re.fullmatch(r"GSM\d+", gsm), "invalid sample")
        require(gsm not in geo, "reused GEO sample, review independence")
        require(row["screen"] in {"wt_candidate", "exclude_perturbation", "exclude_bulk"},
                "missing sample screen")
        geo.add(gsm)
    require(studies and samples, "empty metadata")


@contextmanager
def adjacent_temp(dest):
    # Child directories created with Windows mode 0700 can produce private hard links.
    # A temporary file beside the destination inherits the project directory's ACL.
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as handle:
        path = Path(handle.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def stage_copy(item):
    """Reproduce only receipted study files in the project. Do not change the original."""
    original = target(item)
    dest = STAGED / original.relative_to(RAW.resolve())
    require(dest.resolve().is_relative_to(STAGED.resolve()), "bad copy path")
    receipt = original.with_name(original.name + ".receipt.json")
    source = json.loads(receipt.read_text(encoding="utf-8"))
    require(source["url"] == item["url"], "receipt for another URL")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        require(hashes(dest)[0] == source["sha256"] == hashes(original)[0], "copy differs")
        return "VERIFIED"
    with adjacent_temp(dest) as part:
        shutil.copyfile(original, part)
        require(hashes(part)[0] == source["sha256"], "copy checksum mismatch")
        os.link(part, dest)
    return "STAGED"


def readable_input(item):
    original = target(item)
    try:
        with original.open("rb"):
            return original
    except PermissionError:
        copy = STAGED / original.relative_to(RAW.resolve())
        require(copy.resolve().is_relative_to(STAGED.resolve()), "bad copy path")
        if not copy.is_file():
            raise
        source = json.loads(original.with_name(original.name + ".receipt.json").read_text(encoding="utf-8"))
        require(source["url"] == item["url"] and hashes(copy)[0] == source["sha256"],
                "copy receipt mismatch")
        return copy
    except FileNotFoundError:
        return original


def fetch(study, item, *, source_url=None):
    """Screen a temporary file before installing it. Never overwrite a prior input."""
    dest = target(item)
    if dest.exists():
        return "EXISTS"
    dest.parent.mkdir(parents=True, exist_ok=True)
    limit = 512 * 1024 * 1024 if item["group"] == "counts" else 32 * 1024 * 1024
    require(shutil.disk_usage(dest.parent).free > limit + 2**30, "insufficient disk space")
    url = source_url or item["url"]
    require(urlsplit(url).scheme == "https" and urlsplit(url).hostname == urlsplit(item["url"]).hostname,
            "unexpected transfer host")
    req = urllib.request.Request(url, headers={"User-Agent": "RootCellAI/1.1", "Accept-Encoding": "identity"})
    with adjacent_temp(dest) as part:
        with urllib.request.urlopen(req, timeout=75) as response, part.open("wb") as out:
            require(response.status == 200, "expected full HTTP response")
            require(urlsplit(response.geturl()).scheme == "https", "insecure redirect")
            require(response.headers.get_content_type() != "text/html", "received HTML")
            size = response.headers.get("Content-Length")
            for chunk in iter(lambda: response.read(BLOCK), b""):
                require(out.tell() + len(chunk) <= limit, "response exceeds size limit")
                out.write(chunk)
            require(size is None or out.tell() == int(size),
                    f"incomplete transfer: {out.tell()} of {size} bytes")
        report, _ = inspect(part, study, item)
        require(report["status"] == "SCREENED", report["detail"])
        os.link(part, dest)
        save_json(dest.with_name(dest.name + ".receipt.json"),
                  {"retrieved_utc": now(), "url": item["url"], "transfer_url": url,
                   "sha256": report["sha256"]})
    return "FETCHED"


def retry_transfer(study, item):
    """Retry transient failures only. All mirror paths must match the published file digest."""
    url = item["url"]
    urls = [url]
    if item["group"] == "labels" and item.get("published_md5"):
        direct = url.split("?")[0]
        urls += [direct, direct.replace("/records/", "/api/records/") + "/content", url]
    for pos, candidate in enumerate(urls):
        try:
            return fetch(study, item, source_url=candidate)
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 500, 502, 503, 504) or pos == len(urls)-1:
                raise
        except (OSError, ValueError, EOFError, HTTPException) as exc:
            if isinstance(exc, ValueError) and not str(exc).startswith("incomplete transfer"):
                raise
            if pos == len(urls)-1:
                raise
            print(item["path"], "interrupted", exc, flush=True)
        time.sleep(3 * (pos+1))


def audit(studies, samples, fetch_errors=None):
    files, flags, runs_seen = [], [], {}
    for study in studies:
        sid = study["study"]
        for item in study["files"]:
            path = target(item)
            row = {"study": sid, "group": item["group"], "path": item["path"],
                   "url": item["url"], "retrieved_utc": None}
            try:
                input_file = readable_input(item)
                row["input_source"] = "original" if input_file == path else "verified_copy"
                report, runs = inspect(input_file, study, item)
                row.update(report)
                receipt = path.with_name(path.name + ".receipt.json")
                if receipt.exists():
                    source = json.loads(receipt.read_text(encoding="utf-8"))
                    require(row.get("sha256") == source["sha256"] and source["url"] == item["url"],
                            "download receipt mismatch")
                    row["retrieved_utc"] = source["retrieved_utc"]
                for run in runs:
                    if run in runs_seen:
                        flags.append(f"Shared run {run}: {runs_seen[run]} and {sid}")
                    runs_seen[run] = sid
                if runs:
                    exps = {exp for exp, _ in runs.values()}
                    for sample in samples:
                        if sample["study"] != sid:
                            continue
                        exp, run = sample["experiment"], sample["run_verified"]
                        if exp and exp not in exps:
                            flags.append(f"{sid} missing experiment {exp}")
                        if run and (run not in runs or runs[run][0] != exp):
                            flags.append(f"{sid} inconsistent run {run}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row.update(status="ERROR", detail=str(exc))
            files.append(row)
    totals = dict(Counter(row["status"] for row in files))
    return {"stage": "Cohort intake", "gate": "BLOCKED" if flags or fetch_errors or
            totals.get("SCREENED", 0) != len(files) else "REVIEW_REQUIRED",
            "checked_utc": now(), "manifest_sha256": hashes(MANIFEST)[0],
            "samples_sha256": hashes(SAMPLES)[0], "candidates": len(studies),
            "sample_screen": dict(Counter(s["screen"] for s in samples)),
            "totals": totals, "overlap_or_source_flags": flags, "fetch_errors": fetch_errors or {},
            "files": files, "manual_review": [
                "Unresolved sources and usage terms", "Sample, library and full barcode mapping",
                "UMI evidence, genome versions, sparsity and duplicate screening",
                "Ontology, WT inclusion and exclusion counts", "Fold feasibility and protocol lock"]}


def render(result):
    lines = ["# Cohort input files", "", "**" + result["gate"] + "** · " + result["checked_utc"],
             "", "File checks cannot qualify studies. Counts below describe GEO sample records.",
             "", " / ".join(f"{k} = {v}" for k, v in result["sample_screen"].items()),
             "", "| Study | Relative file in data/raw | Status | Bytes |",
             "|---|---|---|---:|"]
    for row in result["files"]:
        lines.append(f'| {row["study"]} | {row["path"]} | {row["status"]} | {row.get("bytes", "—")} |')
    lines += ["", "## Unresolved checks", ""]
    lines += ["- " + s for s in result["overlap_or_source_flags"] + result["manual_review"]]
    lines += ["", "See [audit.json](audit.json) for hashes, validation detail and fetch errors."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="audit",
                        choices=["audit", "verify", "scplantdb", "test", "legacy-audit",
                                 "legacy-verify", "fetch", "stage"],
                        help="audit builds v1.2 tables, verify checks them, scplantdb checks the historical sample mapping.")
    parser.add_argument("--group", choices=[*HOSTS, "all"])
    parser.add_argument("--study")
    parser.add_argument("--complete", action="store_true",
                        help="With stage, retry missing inputs and retrieve ENA run metadata with titles.")
    parser.add_argument("--strict", action="store_true",
                        help="Exit with status 2 if one or more inputs fail validation.")
    args = parser.parse_args()
    if args.complete and args.command != "stage":
        parser.error("--complete is only valid with stage")
    if args.command != "fetch" and (args.group or args.study):
        parser.error("--group and --study apply only to fetch")
    if args.command == "verify":
        from runpy import run_path
        run_path(str(OUT / "v12/check.py"),run_name="__main__")
        return 0
    if args.command in ("audit", "scplantdb"):
        for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        if args.command == "scplantdb":
            from src.data.scplantdb import run
        else:
            from src.data.preflight import run
        try:
            run()
        except FileNotFoundError as exc:
            print("Missing audit input:", exc.filename)
            return 2 if args.strict else 1
        return 0
    if args.command == "legacy-verify":
        from verify_cohort_audit import rebuild, validate_support
        validate_support(*rebuild())
        return 0
    if args.command == "test":
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_*.py")
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    print("Historical GEO/CellBlaster intake only. Use audit for the scPlantDB cohort.")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    studies = manifest["studies"]
    with SAMPLES.open(encoding="utf-8-sig", newline="") as handle:
        samples = list(csv.DictReader(handle))
    validate(studies, samples)
    errors = {}
    if args.command == "stage":
        missing = []
        for study in studies:
            for item in study["files"]:
                if not target(item).is_file():
                    print(item["path"], "MISSING")
                    missing.append((study, item))
                    continue
                try:
                    print(item["path"], stage_copy(item), flush=True)
                except (OSError, ValueError, KeyError) as exc:
                    errors[item["path"]] = str(exc)
                    print(item["path"], "FAILED", exc, flush=True)
        if args.complete:
            for st in studies:
                base = next(x for x in st["files"] if x["group"] == "runs")
                fields = ",experiment_title,sample_title,experiment_alias,instrument_model"
                missing.append((st, {**base, "path": "ena/" + st["study"] + ".full.tsv",
                                     "url": base["url"].replace("&format=", fields + "&format=")}))
            for st, item in missing:
                try:
                    print(item["path"], retry_transfer(st, item), flush=True)
                except (OSError, ValueError, EOFError, HTTPException) as exc:
                    errors[item["path"]] = str(exc)
                    print(item["path"], "FAILED", exc, flush=True)
        save_json(OUT / "last_stage.json", {"checked_utc": now(), "errors": errors,
                  "requested": [item["path"] for _, item in missing] if args.complete else []})
        return int(bool(errors))
    if args.command == "fetch":
        if not args.group:
            parser.error("fetch needs an explicit --group runs, labels, counts or all")
        tasks = [(s, i) for s in studies for i in s["files"]
                 if args.group in ("all", i["group"]) and args.study in (None, s["study"])]
        if not tasks:
            parser.error("no matching manifest entry")
        for study, item in tasks:
            try:
                print(item["path"], retry_transfer(study, item), flush=True)
            except (OSError, ValueError, EOFError, HTTPException) as exc:
                errors[item["path"]] = str(exc)
                print(item["path"], "FAILED", exc, flush=True)
    result = audit(studies, samples, errors)
    save_json(OUT / "audit.json", result)
    atomic_text(OUT / "SUMMARY.md", render(result))
    if args.command == "fetch":
        save_json(OUT / "last_fetch.json", {"checked_utc": result["checked_utc"],
                  "requested": [i["path"] for _, i in tasks], "errors": errors})
    print(result["gate"], result["totals"], "-> results/cohort_audit/SUMMARY.md")
    bad = any(row["status"] in {"ERROR", "INVALID"} for row in result["files"])
    if errors or bad or result["overlap_or_source_flags"]:
        return 1
    return 2 if args.strict and result["gate"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
