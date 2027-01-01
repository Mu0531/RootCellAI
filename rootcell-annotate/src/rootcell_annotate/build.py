"""Fit one six-class CPU model from the public archives using the published rule."""
import argparse
import gc
import json
import os
import tempfile
import warnings
import zlib
from contextlib import ExitStack
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.preprocessing import StandardScaler

from . import __version__
from .cohort import (CATALOG, FEATURES, PANEL, RULE, SETTINGS, STUDIES, batches,
                     sha, source, validate_counts)
from .preprocess import BATCH, logged, require, standardize

WIDTH = 64


def pack(folder, scratch, parts):
    """Return training indices in study, library and barcode order."""
    n = sum(RULE["study_counts"].values())
    labels, chunk_rows = np.empty(n, np.int32), []
    offsets = np.cumsum([0] + [RULE["study_counts"][s["study"]] for s in STUDIES])
    for i in sorted(range(len(STUDIES)), key=lambda j: -STUDIES[j]["unpacked"]):
        spec = STUDIES[i]
        print("Checking and reading", spec["study"], flush=True)
        keys, targets, sizes = [], [], []
        with source(folder, spec, scratch) as data:
            for ids, rows, mat, totals in batches(data, spec):
                for key, target in rows:
                    keys.append(key)
                    targets.append(target)
                sizes.append(len(ids))
                block = logged(mat, PANEL, totals)
                for j, f in enumerate(parts):
                    buf = zlib.compress(block[:, j*WIDTH:(j+1)*WIDTH].tobytes(), 1)
                    f.write(len(buf).to_bytes(4, "little"))
                    f.write(buf)
        validate_counts(keys, spec)
        order = sorted(range(len(keys)), key=keys.__getitem__)
        positions = np.argsort(order) + offsets[i]
        labels[positions] = targets
        chunk_rows.extend(np.split(positions, np.cumsum(sizes)[:-1]))
        print("Verified", spec["study"], len(order), flush=True)
    require(np.array_equal(np.sort(np.concatenate(chunk_rows)), np.arange(n)), "Row ordering")
    return labels, chunk_rows


def construct(labels, rows, parts, params):
    names = [f"Column_{i}" for i in range(len(PANEL))]
    state = {"mean": [], "scale": []}
    merged = None
    for j, stream in enumerate(parts):
        stream.seek(0)
        cols = names[j*WIDTH:(j+1)*WIDTH]
        x = np.empty((len(labels), len(cols)), dtype=np.float32)
        for ids in rows:
            size = int.from_bytes(stream.read(4), "little")
            buf = zlib.decompress(stream.read(size))
            x[ids] = np.frombuffer(buf, np.float32).reshape(len(ids), -1)
        scaler = StandardScaler()
        for i in range(0, len(x), BATCH):
            scaler.partial_fit(x[i:i+BATCH])
        panel = dict(mean=scaler.mean_, scale=scaler.scale_)
        for key, values in panel.items():
            state[key].extend(values.tolist())
        standardize(x, panel)
        part = lgb.Dataset(x, label=labels, params=params, feature_name=cols,
                           free_raw_data=True).construct()
        if merged is None:
            merged = part
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Cannot add features.*|Resetting categorical.*")
                merged.add_features_from(part)
        del x, part
    merged.set_feature_name(names)
    require(merged.num_feature() == 2000 and merged.num_data() == 261139 and
            np.array_equal(merged.get_label(), labels), "Binned input sizes")
    return merged, state


def train(folder, dest, scratch=None):
    require(not dest.exists(), "Use a new model directory.")
    require(lgb.__version__ == RULE["lightgbm"], "Install the recorded LightGBM version.")
    params = {k: v for k, v in RULE["params"].items()
              if k not in {"max_bin", "bagging_freq", "bagging_fraction"}}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        parts = [stack.enter_context(tempfile.TemporaryFile(dir=scratch))
                 for _ in range(0, len(PANEL), WIDTH)]
        labels, rows = pack(folder, scratch, parts)
        data, state = construct(labels, rows, parts, params)
    gc.collect()

    def progress(env):
        if (env.iteration + 1) % 10 == 0:
            print("Round", env.iteration + 1, flush=True)

    print("Fitting LightGBM", len(labels), "cells", flush=True)
    model = lgb.train(params, data, num_boost_round=RULE["rounds"],
                      callbacks=[progress], keep_training_booster=True)
    require(model.num_trees() == 1200 and model.num_feature() == 2000, "Incomplete fit")
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        out = Path(stage) / "model"
        out.mkdir()
        model.save_model(str(out / "model.txt"))
        (out / "calibration.json").write_bytes((SETTINGS / "rule.json").read_bytes())
        meta = dict(RULE, **state, version=__version__, catalog=CATALOG, features=FEATURES,
                    model_sha256=sha(out / "model.txt"), calibration_sha256=sha(out / "calibration.json"),
                    min_catalog_fraction=.7, min_feature_fraction=.8, min_detected=200)
        (out / "model.json").write_bytes((json.dumps(meta, indent=2, allow_nan=False) + "\n").encode())
        sums = "".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()))
        (out / "SHA256SUMS").write_bytes(sums.encode())
        out.rename(dest)
    print(sums, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Nine scPlantDB .h5ad.gz archives")
    parser.add_argument("--model", type=Path, required=True, help="New local model directory")
    parser.add_argument("--scratch", type=Path, help="Temporary directory with at least 7 GiB free")
    args = parser.parse_args()
    train(args.data, args.model, args.scratch)


if __name__ == "__main__":
    main()
