"""Dispatch 99 neural network fits using the baseline splits."""
from pathlib import Path
import traceback
import warnings

from src.baselines_inputs import DATA, OUT, verify_inputs
from src.records import now, read_json, save
from src.runtime import ROOT, digest, environment, require
from src.tasks import dispatch, resources, revision

CPU = OUT / "cpu"
RUN = ROOT / "artifacts/neural_models/mlp"
INDEX = RUN / "index.json"
SEEDS = (20261222, 20261223, 20261224)
LOCKS = {
    "artifacts/registration/baseline-protocol.txt": "7645582d520cde32a0ea2bfad828a8d00383124cbb2dbea7a306ed2a5d8c09dc",
    "artifacts/registration/baseline-design.txt": "71d7d59fb412c4abb4b5013cc4c2346dffe26eacf719b9461ca74d2ceba368f3",
    "artifacts/baselines/cpu/index.json": "c91c575add818f6d41ba655b8c5e52eac228901805d572a32a652364796e1c3a",
    "artifacts/baselines/cpu/assembled/manifest.json": "e6f46e9f97131386409691b2577e5b76b66e3368ca7a16a70967a51b3808cd7d",
    "results/baselines/classification/verification.json": "645e7baffa011c36e467dfdca2f396a06ac922a988ba23d64130e8e6d1887d18",
}


def inputs():
    for path, sha in LOCKS.items():
        target = ROOT / path
        if target.exists():
            require(digest(target) == sha, f"Changed evidence {path}")
        else:
            warnings.warn(f"Missing provenance file {path}; skipping checksum check.", stacklevel=2)
    data = verify_inputs()
    baseline = read_json(CPU / "index.json")
    require(dict(data, driver=digest(ROOT / "run_baselines.py")) == baseline["inputs"],
            "Different data from CPU baselines")
    return dict(data, driver=digest(Path(__file__)), locks=LOCKS)


def packets():
    # The pinned CPU index authenticates the LogReg marker for each of the 33 splits.
    result = {}
    for job in read_json(CPU / "index.json")["jobs"]:
        if job["model"] != "logreg":
            continue
        marker = CPU / "tasks" / job["id"] / "complete.json"
        require(digest(marker) == job["marker_sha256"], "Baseline marker")
        original = read_json(marker)["task"]["inputs"]
        split = job["design"], job["outer"], job["fold"]
        folder = CPU / "inputs" / "-".join(split)
        tr, va = folder / "train.npz", folder / "query.npz"
        require(digest(tr) == original["packet"] and digest(va) == original["query"],
                "Changed CPU packets")
        result[split] = tr, va, original["packet"], original["query"]
    require(len(result) == 33, "Packet count")
    return result


def main():
    state = dict(start=now(), status="running", jobs=[], free_start=resources(False))
    try:
        env_path = ROOT / "results/baselines/environment.json"
        if env_path.exists():
            check = read_json(env_path)
            require(all(check[k] == v for k, v in environment().items()) and check["deterministic"]
                    and check["matmul_precision"] == "ieee", "Changed environment")
        else:
            warnings.warn(f"Missing provenance file {env_path}; skipping environment check.", stacklevel=2)
        code = revision()
        base = inputs()
        folds = packets()
        state.update(revision=code, inputs=base)
        print(state["start"], state["free_start"], code, "33 partitions x 3 seeds", flush=True)
        for seed in SEEDS:
            for (d, h, j), (tr, va, a, b) in folds.items():
                require(revision() == code and digest(Path(__file__)) == base["driver"],
                        "Source changed during run")
                print(now(), "Starting", seed, d, h, j, flush=True)
                work, action = dispatch(directory=RUN / "tasks", model="mlp", source=DATA,
                                        train=tr, query=va, design=d, outer=h, fold=j, seed=seed,
                                        inputs=dict(base, packet=a, query=b))
                meta = read_json(work / "metadata.json")
                require(meta["inference_input"] == "blind query" and
                        len(meta["model_size"]["train_loss"]) == 30 and
                        meta["peak_vram_reserved"] >= meta["peak_vram_allocated"] > 0,
                        "Incomplete MLP fit")
                state["jobs"].append(dict(design=d, outer=h, fold=j, seed=seed, model="mlp",
                                          id=work.name, action=action,
                                          marker_sha256=digest(work / "complete.json")))
                save(INDEX, state)
                print(now(), f'{len(state["jobs"])}/99', action, seed, d, h, j,
                      round(meta["wall_s"], 2), "s, peak RAM, allocated and reserved VRAM, min free RAM",
                      meta["peak_working_set"], meta["peak_vram_allocated"], meta["peak_vram_reserved"],
                      meta["min_available_ram"], flush=True)
        require(len({r["id"] for r in state["jobs"]}) == 99, "Incomplete run")
        state.update(status="complete", end=now(), free_end=resources(False))
        save(INDEX, state)
        print(state["end"], "Complete. Evaluation is separate.", flush=True)
    except BaseException:
        state.update(status="failed", end=now(), error=traceback.format_exc())
        save(RUN / f'failure-{state["start"].replace(":", "-")}.json', state)
        raise


if __name__ == "__main__":
    main()
