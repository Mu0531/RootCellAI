"""Canonical task identity, atomic files, and restart validation."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .runtime import digest, require

CLASSES = ["Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def key(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, value, check=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as fp:
        tmp = Path(fp.name)
        if path.suffix == ".npz":
            np.savez(fp, **value)
        else:
            fp.write(canonical(value) + b"\n")
        fp.flush()
        os.fsync(fp.fileno())
    if check is not None:
        check(tmp)
    elif path.suffix == ".npz":
        with np.load(tmp, allow_pickle=False) as f:
            require(set(f.files) == value.keys() and all(
                np.array_equal(f[k], v) for k, v in value.items()), "Array write check failed")
    else:
        require(canonical(read_json(tmp)) == canonical(value), "JSON write check failed")
    os.replace(tmp, path)
    return digest(path)


def validate_arrays(path, model, fit_ids, query_ids):
    with np.load(path, allow_pickle=False) as f:
        require(np.array_equal(f["classes"], CLASSES), "Output class order")
        require(np.array_equal(f["fit_ids"], fit_ids) and
                np.array_equal(f["hvg_ids"], fit_ids) and
                np.array_equal(f["scaler_ids"], fit_ids), "Training ID mismatch")
        require(np.array_equal(f["ids"], query_ids), "Query ID mismatch")
        require(f["scores"].shape == (len(query_ids), len(CLASSES)), "Raw score shape")
        require(f["hvg"].shape == (2000,) and len(set(f["hvg"])) == 2000 and
                np.all(f["hvg"] >= 0) and np.all(f["hvg"] < f["width"]), "HVG output")
        require(f["mean"].shape == f["scale"].shape == (2000,) and
                np.all(f["scale"] > 0), "Scaler output")
        params = {k for k in f.files if k.startswith("model_")}
        require(params and all(f[k].size for k in params), "Missing parameters")
        if model == "centroid":
            require(f["model_centers"].shape == (6, 2000), "Centroid shape")
        elif model == "logreg":
            require(f["model_coef"].shape == (6, 2000) and
                    f["model_intercept"].shape == (6,), "LogReg shape")
        elif model == "lgbm":
            require(f["model_booster"].tobytes().startswith(b"tree"), "Booster format")
        elif model == "mlp":
            require(f["model_stem.0.weight"].shape == (256, 2000) and
                    f["model_head.3.weight"].shape == (6, 128), "MLP shape")
        for name in f.files:
            arr = f[name]
            if np.issubdtype(arr.dtype, np.number):
                require(np.isfinite(arr).all(), f"Non-finite output: {name}")


def completed(folder, task, fit_ids, query_ids):
    """A missing or corrupt marker never certifies a fit."""
    try:
        marker = read_json(folder / "complete.json")
        if marker["id"] != key(task) or marker["task"] != task or marker["status"] != "complete":
            return False
        require(set(marker["outputs"]) == {"fit.npz", "metadata.json"}, "Unlisted outputs")
        for name, sha in marker["outputs"].items():
            require(digest(folder / name) == sha, "Output checksum")
        meta = read_json(folder / "metadata.json")
        require(meta["task"] == task and meta["status"] == "complete" and
                meta["output_sha256"] == marker["outputs"]["fit.npz"], "Record mismatch")
        validate_arrays(folder / "fit.npz", task["model"], fit_ids, query_ids)
        return True
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return False
