"""No accuracy calculation. Inspect all split contracts and validate pilot file structure only."""
from queue_local import *
def main():
    stamp_check()
    with mutex():
        try:
            with mutex():raise AssertionError("mutex accepted a duplicate")
        except RuntimeError as e:
            require("Another" in str(e),"unexpected")
    rec=[]
    for key in keys():
        i,t=key[1],key[3]
        f=split_for(key,0)
        d=split_for(key,2000)
        require(np.array_equal(f.query,d.query) and np.isin(d.train,f.train).all(),"subset")
        counts=np.zeros((9,6),int)
        np.add.at(counts,(d.study[d.train],d.classes[d.y]),1)
        expected=np.minimum(2000,splits.support())
        expected[i]=0
        if t is not None:expected[:,t]=0
        require(np.array_equal(counts,expected),"stratum")
        rec.append(dict(study=ORDER[i],held="closed" if t is None else TISSUES[t],ref_full=len(f.train),
                        ref_cap2000=len(d.train),n_query=len(f.query),genes=len(panel(i)),
                        reference_exclusion=True,query_blackout=True,cap_by_study_class=True))
    summary("panel_checks.csv",rec)
    for p in sorted((X/"tmp").glob("*.csv")):
        name=p.name
        if not name.startswith(("CellTypist","SingleR","lightgbm","Seurat","srG")):continue
        i=6 if any(name.startswith(v+"S") for v in ("CellTypist","SingleR","Seurat","lightgbm")) else 7
        if name.endswith("_c.csv"):continue
        key=("closed",i,None,None)
        check_result(p,key,"SingleR" if name.startswith(("SingleR","srG")) else "other")
        print(now(),name,"format OK",flush=True)
    print(now(),"PASS 37 keyed splits and lock",flush=True)
if __name__=="__main__":main()
