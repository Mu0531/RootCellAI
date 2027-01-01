"""Verify all saved primary attribution vectors and report a native-float endpoint cross-check."""
from pathlib import Path
from guard import OUT,OLD,ROOT,read,require,sha
from outputs import read_csv,verify,publish,HERE
from ig_integrate import DEST,PROFILES,MAIN,LEGACY,CLASS,result_files,STUDIES
import numpy as np

QC=OUT/"ig_checks"


def measures(delta,abs_error):
    ok=delta!=0
    return dict(unfloored_p95=float(np.percentile(abs_error[ok]/abs(delta[ok]),95)),
                protocol_p95=float(np.percentile(abs_error/np.maximum(abs(delta),1.),95)),
                absolute_median=float(np.median(abs_error)),absolute_p95=float(np.percentile(abs_error,95)),
                absolute_maximum=float(abs_error.max()))


def run():
    verify(DEST)
    verify(PROFILES)
    primary=read_csv(DEST/"residuals.csv")
    evidence=read(PROFILES/"v121_reference.json")
    require(all(sha(Path(evidence["root"])/p)==v for p,v in evidence["sha256"].items()),"Baseline evidence")
    raw=[]
    for i,s in enumerate(STUDIES):
        path,receipt=result_files(i)
        require(read(receipt)["sha256"]==sha(path),"Integral receipt")
        idx=np.load(path,allow_pickle=False)
        with idx as z,np.load(OLD/f"out{i}-full-mlp.npz",allow_pickle=False) as old:
            require(np.array_equal(old["query"],z["query"]) and np.array_equal(old["genes"],z["genes"]),
                    "Query identity")
            ix=z["primary"]
            require(np.array_equal(ix,np.flatnonzero(z["label"]==CLASS)),"Class membership")
            phi=z["phi_primary"]
            require(phi.shape==(len(ix),2000) and np.isfinite(phi).all(),"Attribution matrix")
            summed=phi.sum(1,dtype=np.float64)
            stored=z["sum_"+MAIN][ix]
            np.testing.assert_allclose(summed,stored,rtol=1e-11,atol=1e-11)
            d0=z["delta32"].astype(float)
            d1=z["delta64"][ix]
            raw.append((s,d0,d1,summed,stored,z["error32"].astype(float)))
    raw.append(("pooled",*(np.concatenate(x) for x in zip(*(v[1:] for v in raw)))))
    rows=[]
    for s,d0,d1,summed,stored,error0 in raw:
        for method,delta,e in [(LEGACY,d0,abs(error0)),(MAIN,d1,abs(stored-d1))]:
            expected=next(x for x in primary if x["study"]==s and x["method"]==method and x["group"]=="primary")
            for col,v in measures(delta,e).items():
                np.testing.assert_allclose(float(expected[col]),v,atol=1e-15,rtol=1e-12)
        rows.append(dict(study=s,n=len(d0),max_sum_difference=float(np.max(abs(summed-stored))),
                  max_endpoint_difference=float(np.max(abs(d0-d1))),**measures(d0,abs(summed-d0))))
    require(rows[-1]["n"]==4879,"Original population")
    publish(QC,dict(native_endpoint=rows),[Path(__file__),DEST/"audit.json",PROFILES/"audit.json",
               HERE/"ig_integrate.py",HERE/"outputs.py"],dict(primary=4879,features=2000,
               integral="float64",reference="native float32 endpoint difference"))
    print(rows[-1])


if __name__=="__main__":
    run()
