"""Independent direct replay of the original integer-CSR preprocessing, without a classifier."""
from pathlib import Path
import sys
import hashlib
import json
import csv
import gc
import importlib.metadata
from scanpy_audit import ROOT,BASE,sha
PUBLIC=Path(__file__).resolve().parents[2]
DEST=BASE/"historical"
sys.path.insert(0,str(PUBLIC))


def store_bytes(p,v):
    if p.exists():
        assert p.read_bytes()==v
    else:
        pending=p.with_suffix(p.suffix+".part")
        pending.write_bytes(v)
        pending.rename(p)


def execute(indices):
    import numpy as np
    from rootcellai.cohort import Cohort,STUDIES,DATA
    from src import fold_data as legacy
    assert sys.dont_write_bytecode and not sys.flags.optimize
    assert Path(sys.executable).resolve()==(ROOT/".venv/Scripts/python.exe").resolve()
    assert Path(legacy.__file__).resolve()==(PUBLIC/"src/fold_data.py").resolve()
    assert sha(Path(legacy.__file__))=="65d9018edfba69eeb0d7123c5138108e87a84cc89598566dc1c239f61f2b8b18"
    versions=json.loads((ROOT/"results/baselines/environment.json").read_text())["packages"]
    for lib in ("numpy","scipy","scikit-learn","scikit-misc","scanpy","pandas"):
        assert importlib.metadata.version(lib)==versions[lib],lib
    c=Cohort()
    ids=np.array([r["stable_id"] for r in csv.DictReader((DATA/"closed.csv").open())])
    studies=np.array(STUDIES)[c.study]
    manifest=json.loads((DEST/"scope.json").read_text())
    def run_one(label):
        spec=manifest[label]
        data=BASE/spec["file"]
        assert sha(data)==spec["sha256"]
        with np.load(data) as f:
            tr=f["train"]
            genes,mean,scale=f["genes"],f["mean"],f["scale"]
        assert hashlib.sha256(tr.tobytes()).hexdigest()==spec["train_sha256"]
        packet=dict(ids=ids[tr],studies=studies[tr],starts=c.start[tr],lengths=c.size[tr],totals=c.total[tr])
        print(label,"direct upstream integer CSR",len(tr),flush=True)
        counts=legacy.read_counts(packet,DATA)
        assert counts.matrix.dtype==np.int32 and counts.matrix.has_canonical_format
        x,state=legacy.preprocess(counts,packet["ids"])
        assert np.array_equal(state["hvg_ids"],packet["ids"]) and np.array_equal(state["scaler_ids"],packet["ids"])
        gx=state["hvg"]
        common,z,j=np.intersect1d(genes,gx,return_indices=True)
        same=(np.array_equal(mean[z],state["mean"][j]) and np.array_equal(scale[z],state["scale"][j]))
        assert same,"Shared feature scaler mismatch"
        new=dict(genes=gx,mean=state["mean"],scale=state["scale"])
        saved=DEST/(label+".npz")
        assert not saved.exists()
        tmp=saved.with_suffix(".part")
        with tmp.open("wb") as out:
            np.savez(out,**new)
        tmp.rename(saved)
        source_only=np.setdiff1d(gx,genes)
        archive_only=np.setdiff1d(genes,gx)
        report=dict(label=label,train_n=len(tr),sha256=sha(saved),train_sha256=spec["train_sha256"],
            x_sha256=hashlib.sha256(memoryview(x).cast("B")).hexdigest(),
            old_replay_only=source_only.tolist(),archive_only=archive_only.tolist(),
            shared=len(common),all_equal=bool(np.array_equal(gx,genes)),shared_scaler_equal=bool(same))
        if report["all_equal"]:
            assert report["x_sha256"]==spec["x_sha256"],"HVG matrix mismatch"
        store_bytes(DEST/(label+".json"),json.dumps(report,sort_keys=True,indent=2).encode())
        print("reference",label,report["shared"],archive_only,source_only,same,flush=True)
    for name in indices:
        run_one(name)
        gc.collect()


if __name__=="__main__":
    execute(sys.argv[1:])
