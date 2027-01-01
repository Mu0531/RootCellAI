"""Independent preprocessing-only Scanpy replay, one study at a time, never a model fit."""
import os
from pathlib import Path
import sys
import json
import csv
import hashlib
from importlib.metadata import version

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"artifacts/v121_baseline"
DEST=BASE/"validate_runs"
tmp=BASE/"tmp"
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="4"
os.environ.update(NUMBA_CACHE_DIR=str(tmp/"numba"),MPLCONFIGDIR=str(tmp/"mpl"),
                  TMP=str(tmp),TEMP=str(tmp),PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="")
sys.path.insert(0,str(ROOT/"src"))


def sha(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def batch(study,tissue):
    import numpy as np
    import scanpy as sc
    import anndata as ad
    from scipy.sparse import csr_matrix
    from rootcellai.cohort import Cohort,STUDIES
    c=Cohort()
    ix=np.flatnonzero((c.study==study)&(c.label!=tissue))
    offsets=np.r_[0,np.cumsum(c.size[ix])].astype(np.int32)
    columns=np.empty(offsets[-1],np.int32)
    counts=np.empty(offsets[-1],np.float32)
    for ids,block in c.blocks(ix):
        start=int(np.searchsorted(ix,ids[0]))
        span=slice(offsets[start],offsets[start+len(ids)])
        columns[span]=block.indices
        counts[span]=block.data
    x=csr_matrix((counts,columns,offsets),shape=(len(ix),32241),copy=False)
    x.sort_indices()
    assert x.has_canonical_format and np.array_equal(x.sum(axis=1,dtype=np.float64).A1,c.total[ix])
    data=ad.AnnData(x)
    data.obs["study"]=STUDIES[study]
    sc.pp.highly_variable_genes(data,n_top_genes=2000,flavor="seurat_v3",batch_key="study",check_values=True)
    scores=data.var["variances_norm"].to_numpy(dtype=np.float64)
    assert scores.shape==(32241,) and np.isfinite(scores).all() and data.var.highly_variable.sum()==2000
    return scores,ix


def run():
    import numpy as np
    assert sys.flags.optimize==0 and sys.dont_write_bytecode
    assert Path(sys.executable).resolve()==(ROOT/".venv/Scripts/python.exe").resolve()
    metadata=json.loads((ROOT/"results/baselines/environment.json").read_text())
    expected=metadata["packages"]
    versions={key:version(key) for key in ("numpy","scipy","scikit-learn","scikit-misc","scanpy")}
    assert all(expected[k]==v for k,v in versions.items()),versions
    assert len(sys.argv)==2 and sys.argv[1].isdigit() and int(sys.argv[1]) in range(4)
    i=int(sys.argv[1])
    dest=DEST/f"scanpy{i}.npz"
    assert not dest.exists()
    outputs={}
    for t in range(-1,6):
        a,ix=batch(i,t)
        outputs[f"variance_{t}"]=a
        outputs[f"rows_{t}"]=ix
        print("Scanpy",i,t,len(ix),hashlib.sha256(a.tobytes()).hexdigest(),flush=True)
    with dest.with_suffix(".part").open("wb") as out:
        np.savez(out,**outputs)
    dest.with_suffix(".part").rename(dest)
    print(versions,sha(dest),flush=True)


if __name__=="__main__":
    run()
