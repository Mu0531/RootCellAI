"""Forward passes on QC-passing cells outside the closed set, after all locks."""
import numpy as np
from scipy.special import softmax

from .fold_data import read_counts, transform
from .baselines_inputs import AUDIT, DATA, SPLITS, rows
from .calibration_common import (CLASSES, CPU, ENS, MODELS, SINGLE_SEED_MLP, SEEDS, STUDIES, checked,
                           index, lodo_task, load_npz)
from .runtime import ROOT, THREADS, configure_cuda, require
from .selective import outside_scores


def outside_packet(held, ids):
    provenance = index(CPU)["inputs"]
    table = checked(AUDIT / "inputs.csv", provenance["data_version"])
    hashes = {r["path"]: r["sha256"] for r in rows(table)}
    for suffix in (".csv", ".bin"):
        path = DATA / (held+suffix)
        checked(path, hashes[path.relative_to(ROOT).as_posix()])
    wanted = set(ids)
    by_cell = {}
    for row in rows(checked(DATA / "dispositions.csv", provenance["dispositions"])):
        if row["population"] == "outside_closed_set" and row["study"] == held:
            require(row["stable_id"] in wanted and row["Cell"] not in by_cell, "Outside mapping")
            by_cell[row["Cell"]] = row["stable_id"]
    require(len(by_cell) == len(wanted) == len(ids), "Incomplete outside mapping")
    offsets, pos = {}, 0
    for r in rows(DATA / (held+".csv")):
        n = int(r["agi_n"])
        if r["Cell"] in by_cell:
            uid = by_cell[r["Cell"]]
            require(uid not in offsets and n >= 200, "Outside QC")
            offsets[uid] = (pos, n, int(r["agi_umi"]))
        pos += n
    starts, lengths, totals = zip(*(offsets[i] for i in ids))
    return dict(ids=ids, studies=np.repeat(held, len(ids)), starts=np.array(starts),
                lengths=np.array(lengths), totals=np.array(totals))


def check_route(held, counts, expected, train, state):
    require(held in STUDIES and len(expected) == len(set(expected)) > 0 and
            np.array_equal(counts.ids, expected) and np.all(counts.studies == held) and
            all(np.array_equal(state[k], train) for k in ("fit_ids", "hvg_ids", "scaler_ids"))
            and not set(train).intersection(expected) and np.array_equal(state["classes"], CLASSES),
            "Outside leakage or wrong LODO fold")


def forward(model, x, weights, torch=None):
    require(x.dtype == np.float32, "Input precision")
    if model == "logreg":
        out = x @ weights["coef"].T + weights["intercept"]
    elif model == "lgbm":
        import lightgbm as lgb
        booster = lgb.Booster(model_str=weights["booster"].tobytes().decode())
        out = booster.predict(x, raw_score=True, num_threads=THREADS)
    else:
        require(model == "mlp" and torch is not None and torch.are_deterministic_algorithms_enabled()
                and torch.backends.cuda.matmul.fp32_precision == "ieee"
                and all(v.dtype == np.float32 for v in weights.values()), "GPU determinism")
        f = torch.nn.functional
        with torch.inference_mode():
            w = {k: torch.from_numpy(v).to("cuda:0") for k, v in weights.items()}

            def linear(v, k):
                return f.linear(v, w[k+".weight"], w.get(k+".bias"))

            def norm(v, k):
                return f.layer_norm(v, (v.shape[1],), w[k+".weight"], w[k+".bias"])

            parts = []
            for v in torch.from_numpy(x).split(512):
                h = f.silu(norm(linear(v.to("cuda:0"), "stem.0"), "stem.1"))
                b = linear(h, "main") + linear(h, "skip")
                parts.append(linear(f.silu(norm(b, "head.0")), "head.3"))
            out = torch.cat(parts).cpu().numpy()
            require(out.dtype == np.float32, "Output precision")
    require(out.shape == (len(x), 6) and np.isfinite(out).all(), "Invalid forward scores")
    return out


def run_outside(held, locks):
    require(held in STUDIES and set(locks) == set(MODELS), "Incomplete locks")
    splits = index(CPU)["inputs"]["splits"]
    outside = list(rows(checked(SPLITS/"outside.csv", splits["outside.csv"])))
    closed = list(rows(checked(SPLITS/"outer.csv", splits["outer.csv"])))
    require(len(outside) == len({r["stable_id"] for r in outside}) == 7940 and
            not {r["stable_id"] for r in outside}.intersection(r["stable_id"] for r in closed),
            "Outside cohort overlap")
    ids = np.array([r["stable_id"] for r in outside if r["study"] == held])
    train = np.array([r["stable_id"] for r in closed if r["study"] != held])
    counts = read_counts(outside_packet(held, ids), DATA)
    arrays = dict(ids=ids, classes=np.array(CLASSES))
    evidence = {}
    torch = configure_cuda(SEEDS[0])
    for model, seed in [("logreg", SEEDS[0]), ("lgbm", SEEDS[0]), *(("mlp", s) for s in SEEDS)]:
        directory, marker = lodo_task(held, model, seed)
        path = checked(directory/"fit.npz", marker["outputs"]["fit.npz"])
        with np.load(path, allow_pickle=False) as z:
            fields = ("hvg", "mean", "scale", "fit_ids", "hvg_ids", "scaler_ids", "classes")
            state = {k: z[k] for k in fields}
            weights = {k[6:]: z[k] for k in z.files if k.startswith("model_")}
        check_route(held, counts, ids, train, state)
        x = transform(counts, state)
        name = f"mlp_{seed}" if model == "mlp" else model
        scores = forward(model, x, weights, torch)
        require(np.array_equal(scores, forward(model, x, weights, torch)), "Nondeterministic inference")
        arrays[name] = scores
        evidence[name] = dict(task=directory.name, sha256=marker["outputs"]["fit.npz"],
                              parameters=sum(a.size for a in weights.values()), repeat_equal=True)
    arrays[ENS] = np.mean([softmax(arrays[f"mlp_{s}"].astype(float), axis=1) for s in SEEDS], axis=0)
    result = {m: outside_scores(m, locks[m], arrays[m]) for m in MODELS}
    return result, arrays, evidence
