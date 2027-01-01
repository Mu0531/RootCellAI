"""Full validation, atomic compact packages, and replay-bound receipts."""
import os
from pathlib import Path
import zipfile

import numpy as np

from common import MAN_SHA, ROW_SHA, ROOT, dump, sha, rel, digest, require, writable, canon
from storage_contract import (SCHEMA, CACHES, PRESERVE, MODEL_FIELDS, DIST, RECEIPT_CAP, bitwise,
                              array_sha, specs, spec, check_bundle, is_digest, validate_runtime)

EVIDENCE = ("model_sha256", "dataset_sha256", "ordered_rows_sha256", "preprocessor_sha256",
            "environment_sha256", "recipe_sha256", "input_sha256", "original_sha256", "regenerated_sha256",
            "dtype", "shape", "reload_logits_match", "distance_match")


def group_sha(data, names):
    return digest({k:spec(data[k]) for k in names})


def stage(folder, name, full, held):
    """Count temporary artifacts only after validating the complete in-memory packet."""
    check_bundle(name, full, held, full=True)
    tmp = writable(folder / (name + ".npz.pending"))
    data = {k:v for k,v in full.items() if k not in CACHES[name]}
    check_bundle(name, data, held)
    with tmp.open("xb") as f:
        np.savez_compressed(f, **{k:data[k] for k in sorted(data)})
        f.flush()
        os.fsync(f.fileno())
    disk = read_bundle(tmp, name, held)
    require(set(disk) == set(data) and all(bitwise(disk[k], data[k]) for k in data), "NPZ bit drift")
    return disk, {k:spec(full[k]) for k in CACHES[name] if k in full}


def read_bundle(path, model, held):
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), "Duplicate NPZ member")
        disk = {k:f[k] for k in f.files}
    check_bundle(model, disk, held)
    return disk


def replay_evidence(model, data, missing, replay, meta):
    """Require the reconstructed logits, every distance and each transient representation."""
    keys = ("logits",) + DIST[model] + CACHES[model]
    require(set(replay) == set(keys), "Missing replay outputs")
    for k in ("logits",) + DIST[model]:
        require(bitwise(data[k], replay[k]), "Replay drift: " + k)
    proof = {}
    for i, key in enumerate(CACHES[model]):
        a = spec(replay[key])
        require(a == missing[key], "Representation drift: " + key)
        proof[key] = dict(model_sha256=group_sha(data, MODEL_FIELDS[model]), dataset_sha256=MAN_SHA,
                          ordered_rows_sha256=array_sha(data["train" if i == 0 else "query"]),
                          preprocessor_sha256=group_sha(data, ("genes", "mean", "scale")),
                          environment_sha256=meta["environment_sha256"], recipe_sha256=meta["recipe_sha256"],
                          input_sha256=meta["training_features_sha256" if i == 0 else "query_features_sha256"],
                          original_sha256=missing[key]["sha256"], regenerated_sha256=a["sha256"],
                          dtype=a["dtype"], shape=a["shape"], reload_logits_match=True, distance_match=True)
    return proof


def validate_permanent(model, data, held, receipts, meta):
    check_bundle(model, data, held)
    if not meta["blind_gate"]:
        require(not receipts and not meta.get("replay_performed") and meta.get("npz_reload_bitwise_equal")
                and meta.get("validation")=="formal_npz_reload" and meta.get("replay_views") is None,
                "Formal verification scope")
        omitted=meta["transient_original"]
        require(set(omitted)==(set() if held is None else set(CACHES[model])),"Transient inventory")
        for i,k in enumerate(CACHES[model] if held is not None else ()):
            v=omitted[k]
            rows=data["train" if i==0 else "query"]
            require(v["shape"]==[len(rows),128 if model=="mlp11" else 50] and
                    v["dtype"]=="float32" and is_digest(v["sha256"]),"Transient input digest")
        return
    require(set(receipts) == (set() if held is None else set(CACHES[model])), "Cache evidence")
    for i, key in enumerate(CACHES[model] if held is not None else ()):
        r = receipts[key]
        rows = data["train" if i == 0 else "query"]
        require(set(r) == set(EVIDENCE) and all(is_digest(r[h]) for h in r if h.endswith("_sha256")),
                "Incomplete recovery fields")
        require(r["model_sha256"] == group_sha(data, MODEL_FIELDS[model]) and r["dataset_sha256"] == MAN_SHA
                and r["ordered_rows_sha256"] == array_sha(rows)
                and r["preprocessor_sha256"] == group_sha(data, ("genes", "mean", "scale"))
                and r["environment_sha256"] == meta["environment_sha256"] and r["recipe_sha256"] == meta["recipe_sha256"]
                and r["input_sha256"] == meta["training_features_sha256" if i == 0 else "query_features_sha256"],
                "Unbound reconstruction evidence")
        require(r["original_sha256"] == r["regenerated_sha256"] and r["distance_match"] is True
                and r["reload_logits_match"] is True and r["dtype"] == "float32"
                and r["shape"] == [len(rows), 128 if model == "mlp11" else 50], "Unproven compaction")


def by_view(data, model, views, held):
    out = {}
    for s, rows in views.items():
        where = np.searchsorted(data["query"], rows)
        require(np.array_equal(data["query"][where], rows), "Incomplete study slice")
        out[s] = {k:spec(data[k][where]) for k in ("logits",) + (DIST[model] if held is not None else ())}
    return out


def commit(folder, model, data, missing, replay, meta, locks, views):
    validate_runtime(model, meta, locks)
    held=meta["held"]
    blind=meta["blind_gate"]
    require(blind==(replay is not None),"Unexpected validation path")
    proof=replay_evidence(model,data,missing,replay,meta) if blind else {}
    meta.update(validation="gate_full_replay" if blind else "formal_npz_reload",
                replay_performed=blind,npz_reload_bitwise_equal=True,transient_original=missing)
    validate_permanent(model,data,held,proof,meta)
    tmp=folder/(model+".npz.pending")
    dest=folder/(model+".npz")
    require(not dest.exists(),"Overwrite")
    with zipfile.ZipFile(tmp) as z:
        members={a.filename[:-4]:a.compress_size for a in z.infolist()}
        require(set(members)==set(data) and z.testzip() is None,"ZIP integrity")
    # stage() returns the actual numeric arrays read back from disk.
    outputs=("logits",)+(DIST[model] if held is not None else ())
    record=dict(meta,model=model,arrays=specs(data),full_cache_receipts=proof,
        compressed_members=members,bytes=tmp.stat().st_size,sha256=sha(tmp),
        array_views=by_view(data,model,views,held),
        replay_views=by_view(dict(replay,query=data["query"]),model,views,held) if blind else None,
        reloaded={k:spec(data[k]) for k in outputs},bitwise_equal=True,
        tensor_sha256=group_sha(data,MODEL_FIELDS[model]),logits_sha256=array_sha(data["logits"]),
        reload_logits_sha256=array_sha(data["logits"]))
    require((not blind or record["array_views"]==record["replay_views"]) and len(canon(record))<=RECEIPT_CAP,"Receipt")
    tmp.rename(dest)
    dump(dest.with_suffix(".json"),record)
    require(dest.with_suffix(".json").stat().st_size<=RECEIPT_CAP,"Receipt allocation")
    return record
