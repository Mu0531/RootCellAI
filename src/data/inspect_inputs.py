"""Read-only intake checks. File shape alone never establishes cell identity."""
from __future__ import annotations

import csv
import gzip
import hashlib
import re
import tarfile
import zlib
from pathlib import Path

BLOCK = 1024 * 1024
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


class InvalidInput(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise InvalidInput(reason)


def hashes(path: Path):
    """MD5 compares the published Zenodo digest. SHA-256 pins the local bytes."""
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(BLOCK), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def read_runs(path: Path, study: dict):
    runs = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            run = row.get("run_accession", "")
            exp = row.get("experiment_accession", "")
            sample = row.get("sample_accession", "")
            ids = {row.get("study_accession"), row.get("secondary_study_accession")}
            require(study["study"] in ids or study["bioproject"] in ids, "foreign study")
            require(re.fullmatch(r"[SED]RR\d+", run), "invalid run ID")
            require(re.fullmatch(r"[SED]RX\d+", exp), "invalid experiment ID")
            require(sample and run not in runs, "blank sample or duplicated run")
            runs[run] = (exp, sample)
    require(runs, "empty run table")
    return runs


def check_csv(path: Path):
    """Screen the WT table without presuming genes or cells are rows."""
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, [])
        require(len(header) >= 2, "missing CSV header")
        width = rows = nonzero = 0
        names = set()
        for row in reader:
            if not rows:
                width = len(row)
                require(width >= 2 and len(header) in {width, width - 1}, "header mismatch")
                columns = header[-(width - 1):]
                require(all(columns) and len(set(columns)) == len(columns), "ambiguous columns")
            require(len(row) == width, f"uneven width at row {rows + 1}")
            require(row[0] and row[0] not in names, f"ambiguous row ID at row {rows + 1}")
            names.add(row[0])
            for value in row[1:]:
                if value == "0":
                    continue
                require(value.isascii() and value.isdecimal(), f"non-integer at row {rows + 1}")
                nonzero += int(value) > 0
            rows += 1
    require(rows and nonzero, "empty or all-zero matrix")
    return f"data rows={rows}, columns={width-1}, nonzero={nonzero}, orientation pending"


def check_archive(path: Path, kind: str):
    """Stream members without writing archive contents to the filesystem."""
    matrices = []
    seen = set()
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = member.name.lower()
            require(name not in seen, "duplicate archive member")
            seen.add(name)
            plain = name.removesuffix(".gz")
            if not plain.endswith(".mtx" if kind == "matrix_tar" else ".h5"):
                continue
            with archive.extractfile(member) as raw:
                stream = gzip.GzipFile(fileobj=raw) if name.endswith(".gz") else raw
                if kind == "h5_tar":
                    require(stream.read(8) == HDF5_MAGIC, "invalid HDF5 signature")
                    matrices.append("H5")
                else:
                    header = stream.readline(256).lower()
                    require(header.startswith(b"%%matrixmarket matrix coordinate"), "invalid MTX")
                    line = stream.readline(4096)
                    while line.startswith(b"%"):
                        line = stream.readline(4096)
                    shape = [int(x) for x in line.split()]
                    require(len(shape) == 3 and min(shape) > 0, "invalid MTX dimensions")
                    matrices.append("x".join(map(str, shape)))
    require(matrices, f"no matching matrices for {kind}")
    return f"{len(matrices)} matrix headers: {', '.join(matrices)}. Contents pending"


def inspect_body(path: Path, study: dict, item: dict):
    kind = item["format"]
    if kind == "ena_tsv":
        runs = read_runs(path, study)
        return f"{len(runs)} run IDs", runs
    if kind == "label_table":
        with path.open(encoding="utf-8-sig") as handle:
            first = handle.readline()
            require(first.strip() and not first.lstrip().startswith("<"), "invalid text table")
            lines = 1 + sum(1 for line in handle if line.strip())
        require(lines > 1, "no label records")
        return f"{lines} nonempty lines including possible header. Mapping pending", {}
    if kind == "umi_csv":
        return check_csv(path), {}
    if kind in ("h5_tar", "matrix_tar"):
        return check_archive(path, kind), {}
    raise InvalidInput("unknown format")


def inspect(path: Path, study: dict, item: dict):
    if not path.is_file():
        return {"status": "MISSING", "detail": "Not on disk"}, {}
    size = path.stat().st_size
    sha, md5 = hashes(path)
    report = {"bytes": size, "sha256": sha, "md5": md5}
    try:
        require(size, "empty file")
        if item.get("published_md5"):
            require(md5 == item["published_md5"], "published MD5 mismatch")
        detail, runs = inspect_body(path, study, item)
    except (ValueError, OSError, EOFError, zlib.error, tarfile.TarError, csv.Error) as exc:
        return {**report, "status": "INVALID", "detail": str(exc)}, {}
    return {**report, "status": "SCREENED", "detail": detail}, runs
