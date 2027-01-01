"""Run the frozen baseline CPU tasks serially. This driver never evaluates predictions."""
from collections import Counter
from pathlib import Path
import traceback
import warnings

import numpy as np

from src.baselines_inputs import (AUDIT, DATA, OUT, frozen_ids, make_packet, rows, save_packet,
                              verify_inputs)
from src.records import now, read_json, save
from src.runtime import ROOT, digest, environment, require
from src.tasks import dispatch, resources, revision

RUN = OUT / "cpu"
INDEX = RUN / "index.json"
ENV = ROOT / "results/baselines/environment.json"


def main():
    if ENV.exists():
        check = read_json(ENV)
        require(all(check[k] == v for k, v in environment().items()), "Environment changed")
    else:
        warnings.warn(f"Missing provenance file {ENV}; skipping environment check.", stacklevel=2)
    code = revision()
    if ENV.exists():
        require(code["tree_sha256"] == "75424098d2eb8cc0a48d34ac070bf2f802a9f20ec7bf1318fa72aeb3fb9e7f20",
                "Training implementation changed")
    else:
        warnings.warn("Skipping tree_sha256 provenance pin without baseline environment.json.", stacklevel=2)
    protocol_path = ROOT / "artifacts/registration/baseline-protocol.txt"
    if protocol_path.exists():
        require(digest(protocol_path) ==
                "7645582d520cde32a0ea2bfad828a8d00383124cbb2dbea7a306ed2a5d8c09dc",
                "Protocol changed")
    else:
        warnings.warn("Missing provenance file artifacts/registration/baseline-protocol.txt; skipping checksum check.", stacklevel=2)
    base = dict(verify_inputs(), driver=digest(Path(__file__)))
    folds = list(rows(AUDIT / "folds.csv"))
    require(Counter(r["design"] for r in folds) == {"random": 5, "LODO": 4, "A": 12, "B": 12},
            "Unexpected split counts")
    state = dict(start=now(), status="running", inputs=base, revision=code, jobs=[],
                 free_start=resources(False))
    print(state["start"], state["free_start"], "33 partitions, 75 CPU fits", flush=True)
    try:
        for row in folds:
            design, h, j = row["design"], row["outer"], row["fold"]
            print(now(), "Preparing", design, h, j, flush=True)
            a, b = frozen_ids(design, h, j)
            train = make_packet(a, labeled=True)
            blind = make_packet(b, labeled=False)
            require("y" not in blind and set(a).isdisjoint(b), "Fold overlap")
            if design in ("A", "B"):
                require(h not in train["studies"] and h not in blind["studies"], "Outer study in pool")
            if design in ("LODO", "B"):
                require(j not in train["studies"] and set(blind["studies"]) == {j}, "Study overlap")
            if design == "A":
                require(len(set(train["studies"])) == 3, "Missing domain")
            for part in (train, blind):
                require(len(np.unique(part["ids"])) == len(part["ids"]), "Duplicate ID")
            folder = RUN / "inputs" / f"{design}-{h}-{j}"
            train_path, query_path = folder / "train.npz", folder / "query.npz"
            inputs = dict(base, packet=save_packet(train_path, train),
                          query=save_packet(query_path, blind))
            del train, blind
            models = ("logreg", "lgbm") if design in ("A", "B") else ("centroid", "logreg", "lgbm")
            for model in models:
                require(revision() == code, "Source changed during run")
                print(now(), "Starting", model, design, h, j, flush=True)
                work, action = dispatch(directory=RUN / "tasks", model=model, source=DATA,
                                        train=train_path, query=query_path, design=design,
                                        inputs=inputs, outer=h, fold=j)
                meta = read_json(work / "metadata.json")
                require(meta["inference_input"] == "blind query" and meta["train_n"] == len(a)
                        and meta["inference_n"] == len(b), "Task size mismatch")
                state["jobs"].append(dict(design=design, outer=h, fold=j, model=model,
                                          id=work.name, action=action,
                                          marker_sha256=digest(work / "complete.json")))
                save(INDEX, state)
                print(now(), f'{len(state["jobs"])}/75', action, model, design, h, j,
                      round(meta["wall_s"], 2), "seconds", meta["peak_working_set"], "bytes",
                      flush=True)
        require(len({r["id"] for r in state["jobs"]}) == 75, "Incomplete run")
        state.update(status="complete", end=now(), free_end=resources(False))
        save(INDEX, state)
        print(state["end"], "Complete. Evaluation is separate.", flush=True)
    except BaseException:
        state.update(status="failed", end=now(), error=traceback.format_exc())
        save(RUN / f'failure-{state["start"].replace(":", "-")}.json', state)
        raise


if __name__ == "__main__":
    main()
