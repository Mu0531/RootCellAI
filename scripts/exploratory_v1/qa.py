"""Synthetic join/score tests and clean aggregate-only baseline smoke test. No pilot predictions are scored."""
import finalize as Z
from queue_local import *
def main():
    stamp_check()
    p=X/"tmp/synthetic_check.csv"
    n=60
    truth=np.tile(np.arange(6),10)
    study=np.full(n,6,dtype=int)
    base=[dict(cell_ordinal=i,assigned=TISSUES[j if j else 1],score=int(i%3==0),native_reject=i%2,secondary=1.,multi="")
          for i,j in reversed(list(enumerate(truth)))]
    def test(rows):
        put(p,R.csv_bytes(rows))
        return evaluate_prediction(p,("outer",6,None,0),"SingleR",study,truth)
    op,cl,q=test(base)
    require(len(op)==4 and op[0]["risk"]==0 and op[0]["coverage"]==F(9,10) and not cl and q["n"]==n,"test metrics")
    v=Z.aggregate(op,[])[0]
    require(len(v)==4 and not any(r["complete"] for r in v),"incomplete flags")
    base[1]["secondary"]="NA"
    op,_,q=test(base)
    require(q["nonfinite_secondary"]==1 and len(op)==2,"score skip")
    base[1]["cell_ordinal"]=0
    try:
        test(base)
        raise RuntimeError("duplicate accepted")
    except ValueError:pass
    p.unlink()
    rows,closed=Z.formal()
    ou,by,cl=aggregate(rows,closed)
    require(len(ou)==10 and len(by)==50 and len(cl)==6,"baseline methods")
    eq={v["method"]:v for v in ou if v["mode"]=="matched"}
    require(abs(float(100*(eq[C]["gap_tissue_equal"]-eq[A]["gap_tissue_equal"]))-checked()["decision"]["gap_delta_pp"])<1e-12,
            "external aggregation")
    for nme in ("environment.json","control.json","timestamp.json"):require(load(X/nme),"receipts")
    text=Z.verify_signature()
    require(text.count(b"Verification: OK")>=4,"signature")
    temp={p.name:p.read_bytes() for p in S.glob("*.csv")}
    if not STORE.exists():
        cfg={"CellTypist":{"majority_voting":False}}
        rows,cl,count,missing=Z.collect(cfg,False)
        require(count==0 and missing==148,"empty status")
        body={name:(X/name).read_bytes() for name in Z.ASSETS if (X/name).exists()}
        body.update({k+".csv":(S/(k+".csv")).read_bytes() for k in Z.CSV_NAMES if (S/(k+".csv")).exists()})
        body["REPORT.md"]=Z.report(cfg,False,rows,cl,count,missing).encode("utf8")
        body["tsverify.log"]=text
        for f in Z.ASSETS:body.setdefault(f,b"{}")
        for k in Z.CSV_NAMES:body.setdefault(k+".csv",b"analysis,status\n")
        Z.scan(body)
        try:
            Z.scan(dict(body,**{"score_checks.csv":b"analysis,cell_ordinal,assigned\n"}))
            raise RuntimeError("unsafe schema not rejected")
        except ValueError:pass
        try:
            Z.scan(dict(body,**{"REPORT.md":b"TCGAACAGATTTGGTG-1"}))
            raise RuntimeError("barcode not rejected")
        except ValueError:pass
    print(now(),"PASS evaluator integration, signature, status and privacy checks")
if __name__=="__main__":main()
