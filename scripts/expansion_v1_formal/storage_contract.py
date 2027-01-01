"""A validation-only compact contract for training heads and future inner policies."""
import hashlib
import math
import re
import numpy as np

from common import (SEED, TISSUES, ORDER, MAN_SHA, ROW_SHA, digest, canon, require)

SCHEMA = "rootcellai-expansion-compact-v1.0"
MODEL_FIELDS = {
    "mlp11": ("stem.0.weight", "stem.0.bias", "stem.1.weight", "stem.1.bias",
              "main.weight", "main.bias", "skip.weight", "head.0.weight", "head.0.bias",
              "head.3.weight", "head.3.bias"),
    "lightgbm": ("booster",),
    "logreg": ("coef", "intercept")
}
COMMON = ("classes", "genes", "mean", "scale", "train", "query", "logits")
PCA = ("pca_components", "pca_mean", "pca_singular", "pca_variance", "pca_variance_ratio", "pca_noise")
DIST = {"mlp11": ("mahal_mlp", "mlp_l2"), "lightgbm": ("pca_raw",), "logreg": ("pca_raw",)}
PRESERVE = {"mlp11": ("mahal_center", "mahal_precision") + DIST["mlp11"],
            "lightgbm": PCA + DIST["lightgbm"], "logreg": PCA + DIST["logreg"]}
CACHES = {"mlp11": ("reference_embedding", "embedding"), "lightgbm": ("reference_pca", "query_pca"),
          "logreg": ("reference_pca", "query_pca")}
TIE = "first ascending score with exact equal-study cumulative mass >= 9/10, include all ties"
FORMULA = "-max(raw_logits)"
POLICY_CAP = 65536
RECEIPT_CAP = 32768
FUTURE_FIELDS = ("model", "outer", "held", "classes", "oof_parts", "inner_study_n", "oof_ids_sha256",
                 "oof_logits_sha256", "oof_distance_sha256", "training_roster_sha256", "temperature",
                 "limits", "gates", "tie_rule", "class_support", "conformal_status", "unknown_direction",
                 "policy_sha256", "schema", "score", "protocol_sha256", "manifest_sha256",
                 "oof_index_views", "inner_acceptance")


def is_digest(a):
    return isinstance(a, str) and re.fullmatch("[0-9a-f]{64}", a) is not None


def array_sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def spec(a):
    return dict(shape=list(a.shape), dtype=str(a.dtype), sha256=array_sha(a))


def specs(data):
    return {name:spec(value) for name, value in data.items()}


def bitwise(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes("C") == b.tobytes("C")


def permanent(model, held):
    require(model in MODEL_FIELDS, "Model")
    return set(COMMON + MODEL_FIELDS[model] + (() if held is None else PRESERVE[model]))


def validate_runtime(model,meta,locks):
    require(meta['schema']==SCHEMA and meta['seed']==SEED and meta['priority']=="AboveNormal"
            and meta["processes"]==1 and meta["manifest_sha256"]==MAN_SHA and meta["roster_sha256"]==ROW_SHA,
            "Runtime")
    require(meta["device"]==("cuda:0" if model in ("mlp11","logreg") else "cpu") and meta["threads"]==locks.get(model)
            and locks==dict(preprocess=8,lightgbm=8,logreg=1,pca=8,knn=1), "Timing lock")
    for field in ("environment_sha256", "recipe_sha256", "code_sha256", "agi_sha256", "label_sha256",
                  "training_features_sha256", "query_features_sha256", "protocol_sha256"):
        require(is_digest(meta[field]), field)


def check_bundle(model, data, held, *, full=False):
    require(held is None or (type(held) is int and 0 <= held < 6), "Tissue")
    want = permanent(model, held)
    if full and held is not None:
        want.update(CACHES[model])
    require(set(data) == want, "Strict array inventory")
    for name, a in data.items():
        require(isinstance(a, np.ndarray) and a.dtype.kind in "iuf" and a.flags.c_contiguous
                and np.isfinite(a).all(), "Invalid numeric layout: " + name)
    classes = [j for j in range(6) if j != held]
    k = len(classes)
    require(data["classes"].dtype == np.int8 and np.array_equal(data["classes"], classes), "Class order")
    for name in ("train", "query"):
        v = data[name]
        require(v.ndim == 1 and v.dtype == np.int32 and len(v) and 0 <= v[0] <= v[-1] < 261139
                and (np.diff(v) > 0).all(), "Row order")
    tr, qr = data["train"], data["query"]
    require(not np.intersect1d(tr, qr, assume_unique=True).size, "Row leakage")
    genes = data["genes"]
    require(genes.dtype == np.int32 and genes.shape == (2000,) and 0 <= genes[0] < genes[-1] < 32241
            and (np.diff(genes) > 0).all(), "HVG set")
    require((data["scale"] > 0).all(), "Scaler")
    shapes = {"mean": ((2000,), np.float64), "scale": ((2000,), np.float64),
              "logits": ((len(qr), k), np.float32 if model == "mlp11" else np.float64)}
    if model == "mlp11":
        sizes = [(256, 2000), (256,), (256,), (256,), (128, 256), (128,), (128, 256),
                 (128,), (128,), (k, 128), (k,)]
        shapes.update({n:(s, np.float32) for n, s in zip(MODEL_FIELDS[model], sizes)})
    elif model == "logreg":
        shapes.update(coef=((k, 2000), np.float64), intercept=((k,), np.float64))
    else:
        a = data["booster"]
        require(a.ndim == 1 and a.dtype == np.uint8, "Native text bytes")
        body = a.tobytes().decode("utf8")
        require(body.startswith("tree\n") and f"num_class={k}\n" in body and "max_feature_idx=1999\n" in body
                and "end of trees" in body and body.count("\nTree=") == 200*k and all(s in body for s in
                   (f"[num_threads: {tree_threads()}]", "[seed: 20261222]", "[deterministic: 1]", "[force_col_wise: 1]")),
                "Booster dimensions or configuration")
    if held is not None:
        for key in DIST[model]:
            shapes[key] = ((len(qr),), np.float64)
            require((data[key] >= 0).all(), "Distance range")
        if model == "mlp11":
            shapes.update(mahal_center=((k,128), np.float64), mahal_precision=((128,128), np.float64))
        else:
            for name, shape in zip(PCA, [(50,2000), (2000,), (50,), (50,), (50,), (1,)]):
                shapes[name] = (shape, np.float64 if name == "pca_noise" else np.float32)
        if full:
            for key, rows in zip(CACHES[model], (tr, qr)):
                shapes[key] = ((len(rows), 128 if model == "mlp11" else 50), np.float32)
    for name, (shape, dt) in shapes.items():
        require(data[name].shape == shape and data[name].dtype == dt, "Shape or dtype: " + name)


def bounded(v, lower=0, upper=1):
    return type(v) in (int, float) and math.isfinite(v) and lower <= v <= upper


def policy_hash(obj):
    return digest({k:v for k,v in obj.items() if k != "policy_sha256"})


def check_policy(p, studies=ORDER):
    """Validate synthetic examples or future authorized OOF records. Never create a policy."""
    require(set(FUTURE_FIELDS) == set(p) and p["schema"] == SCHEMA and p["model"] in MODEL_FIELDS, "Fields")
    require(p["outer"] in studies and type(p["held"]) is int and p["held"] in range(6)
            and p["classes"] == [j for j in range(6) if j != p["held"]], "Outer fold")
    peers = set(studies) - {p["outer"]}
    require(len(peers) == 8 and set(p["oof_parts"]) == set(p["inner_study_n"]) ==
            set(p["oof_index_views"]) == peers, "Incomplete inner studies")
    for s in peers:
        v = p["oof_index_views"][s]
        n = p["inner_study_n"][s]
        require(type(n) is int and n > 0 and is_digest(p["oof_parts"][s]) and
                v["known_n"] == n and v["inner"] == s and v["outer"] == p["outer"] and
                v["held"] == p["held"] and is_digest(v["ordinals_sha256"]), "Directed OOF index")
    require(all(is_digest(p[k]) for k in p if k.endswith("_sha256")) and p["manifest_sha256"] == MAN_SHA
            and p["policy_sha256"] == policy_hash(p), "Policy binding")
    require(p["tie_rule"] == TIE and p["unknown_direction"] == "higher" and p["score"] == FORMULA,
            "Unnormalized score lock")
    require(bounded(p["temperature"], .05, 20) and set(p["gates"]) == {"0", "5", "8"}, "Calibration")
    require(set(p["limits"]) == {"max_logit", "energy", "entropy", "detected", "fraction"}
            and all(bounded(v, -math.inf, math.inf) for v in p["limits"].values()), "Score bounds")
    require(set(p["inner_acceptance"]) == set(p["limits"])
            and all(bounded(v) for v in p["inner_acceptance"].values()), "Inner support")
    for key, row in p["gates"].items():
        require(row["T"] == p["temperature"] and bounded(row["P"]) and bounded(row["coverage"])
                and (row["D"] is None if key == "0" else bounded(row["D"], 0, math.inf)), "Gate")
    require(len(p["class_support"]) == 5 and all(type(n) is int and n >= 0 for n in p["class_support"])
            and sum(p["class_support"]) == sum(p["inner_study_n"].values())
            and p["conformal_status"] == ("missing" if 0 in p["class_support"] else "supported"), "Class support")
    require(len(canon(p)) <= POLICY_CAP, "Policy storage envelope")



def tree_threads():
    from common import ENV,load
    return load(ENV)["threads"]["lightgbm"]

def validate_contract():
    from common import PUB,load,prereg
    prereg()
    s=load(PUB/"storage_contract_v1.json")
    r=load(PUB/"retention.json")
    require(SCHEMA==s["schema"]==r["schema"] and s["tie_rule"]==TIE and s["score"]==FORMULA
            and s["policy_fields"]==list(FUTURE_FIELDS) and list(COMMON)==s["common"]
            and s["policy_max_bytes"]==POLICY_CAP and s["receipt_max_bytes"]==RECEIPT_CAP
            and s["models"]==r["complete_heads"]=={k:list(v) for k,v in MODEL_FIELDS.items()}
            and s["permanent_distance"]==r["permanent"]=={k:list(v) for k,v in PRESERVE.items()}
            and s["transient"]==r["omit_only_after_replay"]=={k:list(v) for k,v in CACHES.items()},
            "Storage specification")
