"""Fetch only the four registered scPlantDB matrices. Safe to resume."""
from pathlib import Path
import csv
import datetime
import gzip
import hashlib
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def log(*args):
    print(datetime.datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def acquire(row, spec):
    study = row["study"]
    url = row["url"]
    if url != f"https://biobigdata.nju.edu.cn/scplantdb/datasets/{study}.h5ad.gz":
        raise ValueError("Unregistered source")
    gz = OUT / (study + ".h5ad.gz")
    h5 = gz.with_suffix("")
    if spec["h5ad_uncompressed_sha256"] != row["h5ad_sha256"]:
        raise ValueError("Inconsistent manifests")
    if not h5.exists():
        part = gz.with_suffix(".gz.part")
        size = int(spec["bytes"])
        if not gz.exists():
            if not part.exists() or part.stat().st_size < size:
                log("fetch", study, size)
                subprocess.run(["curl.exe" if os.name == "nt" else "curl", "-fsSL",
                                "--proto", "=https", "--retry", "5", "--retry-all-errors",
                                "--connect-timeout", "20", "--speed-limit", "1024",
                                "--speed-time", "90", "-C", "-", "-o", str(part), url], check=True)
            if part.stat().st_size != size or digest(part) != spec["sha256"]:
                raise ValueError(f"Bad archive, retained for inspection: {part}")
            part.replace(gz)
        if digest(gz) != spec["sha256"]:
            raise ValueError("Archive integrity failure")
        log("verified compressed", study)
        tmp = h5.with_suffix(".h5ad.part")
        with gzip.open(gz, "rb") as src, tmp.open("wb") as dst:
            while chunk := src.read(4 * 1024**2):
                if shutil.disk_usage(OUT).free < 11 * 1024**3:
                    raise OSError("Insufficient storage")
                dst.write(chunk)
        if digest(tmp) != row["h5ad_sha256"]:
            raise ValueError("H5AD integrity failure")
        tmp.replace(h5)
    if digest(h5) != row["h5ad_sha256"]:
        raise ValueError("H5AD changed")
    log("verified H5AD", study, h5.stat().st_size, row["h5ad_sha256"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "fetch.lock").open("a+b")
    if os.name == "nt":
        import msvcrt
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    log("start", os.getpid())
    with (ROOT / "configs/archives.csv").open() as f:
        specs = {r["local_name"].split(".")[0]: r for r in csv.DictReader(f)}
    with (ROOT / "configs/scplantdb_sources.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["scope"] == "candidate"]
    if len(rows) != 4 or set(specs) != {r["study"] for r in rows}:
        sys.exit("Unexpected cohort")
    errors = []
    for row in sorted(rows, key=lambda r: int(specs[r["study"]]["bytes"])):
        try:
            acquire(row, specs[row["study"]])
        except Exception as e:
            log("error", row["study"], repr(e))
            errors.append(row["study"])
    if errors:
        sys.exit("Incomplete: " + ", ".join(errors))
    log("complete", len(rows))
