"""Freeze the approved source tables and audit only the six endodermal loci."""
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import sys

from results.attribution.candidates.audit_sources import OUT, ROOT, source_files, table

DEST = ROOT / "configs/attribution"
STUDIES = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")


def record(path, data):
    if sys.argv[1:] == ["--freeze"]:
        with path.open("xb") as f:
            f.write(data)
    elif path.read_bytes() != data:
        raise ValueError(path)
    return sha256(data).hexdigest()


def main():
    source = source_files()["shahan"]
    for name in ("F) Markers for SEMITONES", "G) Markers for novoSpaRc"):
        print(table(source, name, "A")[1]["A"])
    samples = table(source, "A) Sample Info", "ABC")
    print([(r["A"], r["C"]) for r in samples.values() if r.get("B") == "yes"])
    DEST.mkdir(exist_ok=True)
    hashes, panels = [], []
    for name in ("endodermis", "organelle", "ribosome", "protoplasting"):
        data = (OUT / (name + ".csv")).read_bytes().replace(b"\r\n", b"\n")
        panels.append({r["agi"] for r in csv.DictReader(data.decode().splitlines())})
        hashes.append(record(DEST / (name + ".csv"), data) + "  " + name + ".csv")
    markers = panels[0]
    union = set.union(*panels[1:])
    if [len(p) for p in [*panels, union]] != [6, 120, 246, 3533, 3873]:
        raise ValueError("Panel size")
    print("A intersection union", sorted(markers & union))
    data = ("agi\n" + "".join(g + "\n" for g in sorted(union))).encode()
    hashes.append(record(DEST / "union.csv", data) + "  union.csv")
    record(DEST / "SHA256SUMS", ("\n".join(hashes) + "\n").encode())
    print(*hashes, sep="\n")
    cache = ROOT / "data/interim/scplantdb/markers.csv.gz"
    present, hits = set(), {s: set() for s in STUDIES}
    if cache.is_file():
        with (ROOT / "configs/scplantdb_reference.csv").open() as f:
            expect = next(r["sha256"] for r in csv.DictReader(f) if r["file"] == cache.name)
        if sha256(cache.read_bytes()).hexdigest() != expect:
            raise ValueError("Cache changed")
        with gzip.open(cache, "rt", encoding="utf8") as f:
            for row in csv.DictReader(f):
                s = row["dataset"]
                if s in hits:
                    present.add(s)
                    for col in ("gene", "name"):
                        if row[col] in markers:
                            hits[s].add(row[col])
    lines = ["study,status," + ",".join(sorted(markers))]
    for s in STUDIES:
        values = [str(int(g in hits[s])) if s in present else "NA" for g in sorted(markers)]
        lines.append(",".join([s, "audited" if s in present else "unaudited", *values]))
    print(*lines, sep="\n")
    record(ROOT / "results/attribution/provenance.csv", ("\n".join(lines) + "\n").encode())


if __name__ == "__main__":
    main()
