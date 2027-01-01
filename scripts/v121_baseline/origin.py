"""Local immutable inputs and atomic writes for the CPU structure audit."""
from pathlib import Path
import csv
import hashlib
import io
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "artifacts/v121_baseline"
OLD = ROOT / "artifacts/diagnostics"
PUBLIC = Path(__file__).resolve().parents[2]
LEGACY = Path(__file__).resolve().parents[2]
REG = OUT / "protocol-amendment.md"
REG_SHA = "6d9ddcde655029eca8d017d85216dbd3273073fd24d03f6e4c7ec896a542cc9e"
OLD_SHA = "67de32881bea6a548f9479100b4aa691fedb9e2e7b511e29a17549677a22e1dc"
INVENTORY = OUT / "original_files.json"
sys.path.insert(0, str(ROOT / "scripts/diagnostics"))
from guard import frozen, exclusive, monitor, GIB, now, sha, read, require, base, psutil
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE",
                  TMP=str(OUT / "tmp"), TEMP=str(OUT / "tmp"), PYTHONHASHSEED="20261222",
                  PYTHONDONTWRITEBYTECODE="1", OMP_MAX_ACTIVE_LEVELS="1")
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "4"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def array_sha(x):
    return digest(x.tobytes(order="C"))


def keyname(p):
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def aspath(k):
    return ROOT / k


def hashes(paths):
    return {keyname(p): sha(p) for p in sorted(set(paths))}


def validate(mapping):
    for k, h in mapping.items():
        require(sha(aspath(k)) == h, "Modified: " + k)


def encoded(data):
    def convert(value):
        if hasattr(value, "item"):
            return value.item()
        raise TypeError(str(type(value)))
    return (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=convert,
                       allow_nan=False) + "\n").encode("utf8")


def csv_data(records):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return stream.getvalue().encode("utf8")


def local(p):
    require(p.resolve().is_relative_to(OUT.resolve()), "Refusing non-local write")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def put(path, content, replace=False):
    p = local(path)
    if p.exists() and not replace:
        require(p.read_bytes() == content, "Output already exists and differs: " + str(p))
    else:
        tmp = path.with_name(path.name + "." + str(os.getpid()) + ".part")
        tmp.write_bytes(content)
        for attempt in range(6):
            try:
                tmp.replace(p) if replace else tmp.rename(p)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.15)
    return digest(content)


def store(p, value, replace=False):
    return put(p, encoded(value), replace)


def save_npz(p, data):
    import numpy as np
    local(p)
    require(not p.exists(), "Refuse overwrite " + str(p))
    tmp = p.with_name(p.name + ".part")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    with np.load(tmp, allow_pickle=False) as z:
        require(set(z.files) == set(data), "Missing arrays")
        for k, value in data.items():
            a = z[k]
            require(np.isfinite(a).all() and np.array_equal(a, value), "Invalid array: " + k)
    tmp.rename(p)
    return sha(p)


def prerequisites():
    frozen()
    require(sha(REG) == REG_SHA == Path(str(REG)+".sha256").read_text().split()[0], "Registration")
    require(REG_SHA in (ROOT/"artifacts/registration/checksums.txt").read_text("utf8"), "Missing dated decision")
    require(sha(OLD / "report/verification.json") == OLD_SHA, "Old seal")
    for p in (PUBLIC/"src/baselines_models.py", PUBLIC/"src/runtime.py", ROOT/"src/rootcellai/models.py",
              LEGACY/"results/attribution/hvg.csv", LEGACY/"results/neural_models/classification/study.csv",
              ROOT/"artifacts/registration/four-study.txt"):
        require(sha(p) in REG.read_text("utf8"), p)
    require(sys.flags.optimize == 0 and sys.dont_write_bytecode, "Use python -B without -O")


def originals():
    files = [ROOT/k for k in ("artifacts/registration/four-study.txt", "artifacts/registration/four-study.txt.sha256", "artifacts/cpu-comparison.json",
             "scripts/fast/run_controls.py", "src/rootcellai/models.py", "data/processed/closed.csv",
             "data/processed/verified.json")]
    for folder in [PUBLIC, LEGACY, ROOT/"configs", ROOT/"artifacts/ood", ROOT/"artifacts/controls",
                   ROOT/"artifacts/controls_hvg", ROOT/"artifacts/evaluation", OLD,
                   ROOT/"scripts/diagnostics", ROOT/"src/rootcellai"]:
        files.extend(p for p in folder.rglob("*") if p.is_file() and p.suffix != ".pyc")
    return sorted(set(files))


def protect(create=False):
    prerequisites()
    if create:
        require(not INVENTORY.exists(), "Initial inventory already exists")
        old = read(OLD/"report/verification.json")["sha256"]
        require(len(old) == 946, "Unexpected old file count")
        validate(old)
        before = hashes(originals())
        store(INVENTORY, dict(taken=now(), registration=REG_SHA, old_seal=OLD_SHA, files=before))
        put(OUT/"original_files.sha256", (sha(INVENTORY)+"  original_files.json\n").encode())
    require(sha(INVENTORY) == (OUT/"original_files.sha256").read_text().split()[0], "Inventory seal")
    old = read(INVENTORY)["files"]
    require(set(old) == {keyname(p) for p in originals()}, "Inventory membership")
    validate(old)
    print(now(), "Protected files", len(old), sha(INVENTORY), flush=True)


if __name__ == "__main__":
    require(sys.argv[1:] in (["--snapshot"], ["--verify"]), "Expected --snapshot or --verify")
    (OUT/"tmp").mkdir(exist_ok=True)
    protect(sys.argv[1] == "--snapshot")
