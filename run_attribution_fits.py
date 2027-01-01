"""Serial ablation fits using verified baseline inputs. No evaluation."""
from pathlib import Path
import traceback
import warnings

from run_neural_models import inputs, packets
from src.ablation import UNION, frozen_columns
from src.baselines_inputs import DATA
from src.records import now, read_json, save
from src.runtime import ROOT, SEED, digest, environment, require
from src.tasks import dispatch, resources, revision

RUN = ROOT / "artifacts/attribution/ablation"
INDEX = RUN / "index.json"


def main():
    free = resources(False)
    print(now(), "Dispatch resources", free, flush=True)
    state = dict(start=now(), status="running", jobs=[], free_start=free)
    try:
        env_path = ROOT / "results/baselines/environment.json"
        if env_path.exists():
            check = read_json(env_path)
            require(all(check[k] == v for k, v in environment().items()) and check["deterministic"]
                    and check["matmul_precision"] == "ieee", "Changed environment")
        else:
            warnings.warn(f"Missing provenance file {env_path}; skipping environment check.", stacklevel=2)
        code = revision()
        base = dict(inputs(), driver=digest(Path(__file__)), union_sha256=UNION)
        frozen_columns(UNION, base["agi"])
        folds = packets()
        plan = [(m, *split) for m in ("logreg", "lgbm", "mlp") for split in folds]
        state.update(revision=code, inputs=base)
        prior = []
        if INDEX.exists():
            saved = read_json(INDEX)
            require(saved["revision"] == code and saved["inputs"] == base, "Resume inputs")
            prior = saved["jobs"]
            require(len(prior) <= 99, "Resume length")
            for i, job in enumerate(prior):
                marker = RUN / "tasks" / job["id"] / "complete.json"
                require(digest(marker) == job["marker_sha256"] and
                        tuple(job[k] for k in ("model", "design", "outer", "fold")) == plan[i],
                        "Resume marker")
                for file, sha in read_json(marker)["outputs"].items():
                    require(digest(marker.parent / file) == sha, "Resume output")
        print(now(), code, "Prior jobs", len(prior), "Planned", len(plan), flush=True)
        for i, (m, d, h, j) in enumerate(plan):
            tr, va, a, b = folds[d, h, j]
            require(revision() == code and digest(Path(__file__)) == base["driver"],
                    "Source changed during run")
            print(now(), "Starting", m, d, h, j, flush=True)
            work, action = dispatch(directory=RUN / "tasks", model=m, source=DATA,
                                    train=tr, query=va, design=d, outer=h, fold=j, seed=SEED,
                                    inputs=dict(base, packet=a, query=b))
            if i < len(prior):
                require(action == "reused" and work.name == prior[i]["id"], "Resume identity")
            meta = read_json(work / "metadata.json")
            require(meta["inference_input"] == "blind query" and meta["task"]["union_sha256"] == UNION,
                    "Task scope")
            if m == "mlp":
                require(len(meta["model_size"]["train_loss"]) == 30 and
                        meta["peak_vram_reserved"] >= meta["peak_vram_allocated"] > 0,
                        "Incomplete MLP fit")
            state["jobs"].append(dict(design=d, outer=h, fold=j, seed=SEED, model=m,
                                      id=work.name, action=action,
                                      marker_sha256=digest(work / "complete.json")))
            if i + 1 >= len(prior):
                save(INDEX, state)
            print(now(), f"{i+1}/99", action, m, d, h, j, round(meta["wall_s"], 2),
                  "s, peak RAM, allocated and reserved VRAM, min free RAM",
                  meta["peak_working_set"], meta["peak_vram_allocated"], meta["peak_vram_reserved"],
                  meta["min_available_ram"], flush=True)
        require(len({r["id"] for r in state["jobs"]}) == 99, "Incomplete run")
        state.update(status="complete", end=now())
        save(INDEX, state)
        print(state["end"], "Complete. Evaluation is separate.", flush=True)
    except BaseException:
        state.update(status="failed", end=now(), error=traceback.format_exc())
        save(RUN / f'failure-{state["start"].replace(":", "-")}.json', state)
        raise


if __name__ == "__main__":
    main()
