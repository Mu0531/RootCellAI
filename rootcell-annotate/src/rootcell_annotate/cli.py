"""CPU inference with locked study-level calibration. Nothing is fitted on the query."""
import argparse
import csv
import os
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax

from . import __version__
from .inputs import read_input, align
from .preprocess import logged, standardize


def load_model(directory=None):
    import lightgbm as lgb
    path = Path(directory or os.environ.get("ROOTCELL_MODEL", "rootcell-model"))
    if not (path/"SHA256SUMS").is_file():
        raise ValueError("The local deployment weights are missing. Run rootcell-build first, then supply --model.")
    sums = dict(reversed(line.split()) for line in (path/"SHA256SUMS").read_text("utf8").splitlines())
    if set(sums) != {"model.json", "model.txt", "calibration.json"}:
        raise ValueError("Incomplete deployment manifest.")
    for name, digest in sums.items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Deployment checksum mismatch for {name}.")
    lock = json.loads((path/"model.json").read_text("utf8"))
    calibration = json.loads((path/"calibration.json").read_text("utf8"))
    from .cohort import CATALOG, FEATURES, RULE
    if calibration != RULE or lock["catalog"] != CATALOG or lock["features"] != FEATURES:
        raise ValueError("Unexpected decision rule or gene list.")
    model = lgb.Booster(model_str=(path/"model.txt").read_text("utf8"))
    if (lock["version"] != __version__ or lock["model_sha256"] != sums["model.txt"]
            or lock["calibration_sha256"] != sums["calibration.json"]
            or any(lock.get(k) != v for k, v in calibration.items())
            or model.current_iteration() != lock["rounds"] or lock["rounds"] != 200
            or len(lock["features"]) != model.num_feature() or len(lock["classes"]) != 6
            or model.num_model_per_iteration() != len(lock["classes"])
            or not 0 < lock["threshold"] <= 1 or not lock["temperature"] > 0):
        raise ValueError("Incompatible model or calibration metadata.")
    return model, lock, sums


def annotate(path, output, layer=None, gene_column=None, threads=2, model_dir=None):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose a new or empty output directory.")
    model, lock, digests = load_model(model_dir)
    mat, names, genes, source = read_input(path, layer, gene_column)
    x, feature_cols, coverage = align(mat, genes, lock)
    total = np.asarray(x.sum(axis=1)).ravel()
    detected = np.diff(x.indptr)
    usable = np.flatnonzero(total > 0)
    best = np.full(len(names), -1, np.int8)
    scores = np.full(len(names), np.nan)
    state = {k: np.asarray(lock[k], np.float64) for k in ("mean","scale")}
    labels = lock["classes"]
    for start in range(0, len(usable), 512):
        idx = usable[start:start+512]
        block = standardize(logged(x[idx], feature_cols, total[idx]), state)
        raw = model.predict(block, raw_score=True, num_threads=threads)
        probs = softmax(raw / lock["temperature"], axis=1)
        if not np.isfinite(probs).all():
            raise ValueError("Nonfinite model probabilities.")
        scores[idx] = probs.max(axis=1)
        best[idx] = probs.argmax(axis=1)

    reasons = Counter()
    calls = Counter()
    predicted = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        file = Path(tmp)/"annotations.tsv"
        with file.open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["cell_id","tissue","score","agi_umi","detected_agi","reason"])
            for cell, k, prob, umi, n in zip(names,best,scores,total,detected):
                if not umi:
                    reason = "no_mapped_umi"
                elif n < lock["min_detected"]:
                    reason = "low_detected_genes"
                elif prob < lock["threshold"]:
                    reason = "below_threshold"
                else:
                    reason = "accepted"
                tissue = labels[k] if reason == "accepted" else "unassigned"
                if k >= 0 and n >= lock["min_detected"]:
                    predicted[labels[k]] += 1
                reasons[reason] += 1
                calls[tissue] += 1
                writer.writerow([cell,tissue,repr(float(prob)) if umi else "NA",umi,n,reason])
        qc = dict(version=__version__, source=source, sha256=digests, calibration=lock["calibration"],
                  boosting_rounds=lock["rounds"], oof_study_equal_coverage=lock["oof_study_equal_coverage"],
                  temperature=lock["temperature"], threshold=lock["threshold"], cells=len(names),
                  min_detected=lock["min_detected"], acceptance=reasons["accepted"]/len(names),
                  reasons=dict(reasons), median_mapped_umi=float(np.median(total)),
                  median_detected_agi=float(np.median(detected)), genes=coverage,
                  labels={k:calls[k] for k in [*labels,"unassigned"]},
                  by_top_call={k:dict(qc_passing=predicted[k], accepted=calls[k],
                                      acceptance=calls[k]/predicted[k] if predicted[k] else None) for k in labels},
                  caution="Top calls are predictions. Tissue-specific coverage requires independent labels. "
                          "Unassigned does not establish a new tissue.")
        summary = Path(tmp)/"qc.json"
        summary.write_text(json.dumps(qc, indent=2, allow_nan=False)+"\n", encoding="utf8")
        output.mkdir(exist_ok=True)
        for f in (file, summary):
            f.rename(output/f.name)
    return qc


def main():
    parser = argparse.ArgumentParser(prog="rootcell-annotate", description="Assign six Arabidopsis root tissues on CPU.")
    parser.add_argument("input", type=Path, help="10x directory or .h5ad with raw UMI counts and AGI loci")
    parser.add_argument("--out", "-o", type=Path, required=True, help="New or empty results directory")
    parser.add_argument("--model", type=Path, help="Local model directory (default ROOTCELL_MODEL or rootcell-model)")
    parser.add_argument("--layer", help="h5ad X, raw or layer name. Default uses counts if present, otherwise X.")
    parser.add_argument("--gene-column", help="Column of h5ad var containing AGI IDs. Default uses var_names.")
    parser.add_argument("--threads", type=int, choices=range(1,9), default=2)
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args()
    try:
        qc = annotate(args.input, args.out, args.layer, args.gene_column, args.threads, args.model)
    except (ValueError, KeyError, OSError, RuntimeError, TypeError, ImportError) as error:
        parser.error(str(error))
    print(f"{qc['cells']} cells, {qc['acceptance']:.1%} accepted. Results in {args.out}")
