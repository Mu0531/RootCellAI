"""Join truth only in the evaluator. Publish a strictly allowlisted aggregate snapshot with verified hashes."""
from queue_local import *
import re,subprocess as sp,zipfile
RETURN=X/"replay_delivery"
CLOSED_METRICS=["n","accuracy"]+[name+"_"+u for name in TISSUES for u in ("n","pred","F1")]+["macro_F1","macro_F1_present"]
OPEN_COLS=["study","held","method","mode","known_n","unknown_n","endo_n",*E.METRICS]
QC=["study","held","method","n","nonfinite_secondary","multilabel_rate"]
def formal():
    for file,digest in checked()["identical_bytes"].items():
        require(sha(PUB/file)==digest,"formal source changed")
    def decode(k,value):
        if not value:return None
        if k in ("study","held","method","mode"):return value
        return int(value) if k=="n" or k.endswith(("_n","_pred")) else F(value)
    rows=[{k:decode(k,r[k]) for k in OPEN_COLS} for r in table(PUB/"rotations.csv")
          if r["cohort"]=="new" and r["method"] in BASE]
    closed=[dict(study=r["study"],method=r["model"],**{k:decode(k,r[k]) for k in CLOSED_METRICS})
             for r in table(PUB/"closed.csv") if r["stratum"]=="all"]
    require(len(rows)==280 and len(closed)==27,"formal comparison rows")
    return rows,closed
def collect(cfg,final):
    opens,closed=formal()
    missing=[];qc=[];profiles=[]
    if final:study,truth=splits.roster([])
    for key in keys():
        _,i,_,t=key
        pairs={}
        for m in methods(cfg):
            item=dict(study=ORDER[i],held=TISSUES[t] if t is not None else "closed",method=m)
            dest=path_for(key,m)
            if not dest.exists():
                reason=load(fail_path(key,m))["error"] if fail_path(key,m).exists() else ("uncommitted" if final else "pending")
                missing.append(dict(**item,reason=reason))
                continue
            try:
                rec=inspect_commit(key,m)
                if m in ("Seurat",LABELS[-1]):
                    pairs[m]=rec["train_sha256"]
                    require(len(set(pairs.values()))==1,"cap discrepancy")
                prof=rec["resources"]
                profiles.append(dict(**item,seconds=prof["seconds"],peak_rss_gib=prof["peak_rss_gib"],
                                     peak_private_gib=prof["peak_private_gib"],min_available_gib=prof["min_available_gib"],
                                     kmeans_warnings=(LOG/(prof["run"]+".worker.log")).read_text(encoding="utf8",errors="replace").count("convergence failure for k-means")))
                if not final:continue
                op,cl,q=evaluate_prediction(dest/"cells.csv",key,m,study,truth)
                opens.extend(op);closed.extend(cl);qc.append(q)
                if t is not None and q["nonfinite_secondary"]:
                    missing.append(dict(item,method="SingleR:delta.next",reason="nonfinite values "+str(q["nonfinite_secondary"])))
            except Exception as err:
                record_error(key,m,err,[])
                missing.append(dict(**item,reason="evaluation failure "+type(err).__name__))
    rows,by,cl=aggregate(opens,closed)
    summary("open_rotations.csv",opens)
    summary("open_by_study.csv",by)
    summary("open_summary.csv",rows)
    summary("closed_studies.csv",closed)
    summary("closed_summary.csv",cl)
    summary("score_checks.csv",qc,QC)
    summary("missing.csv",missing,["study","held","method","reason"])
    summary("runtime_by_split.csv",profiles,["study","held","method","seconds","peak_rss_gib","peak_private_gib","min_available_gib","kmeans_warnings"])
    return rows,cl,len(profiles),len(missing)
def missing_count():return len(table(S/"missing.csv"))

def report(cfg,final,rows,closed,count,missing):
    def fmt(v,factor=100):
        return "—" if v is None else f"{float(v)*factor:.4f}"
    phase="complete" if final else "in progress"
    warns=sum(int(v["kmeans_warnings"]) for v in table(S/"runtime_by_split.csv"))
    lines=["# Post-unblinding exploratory analyses", "", "The primary hypothesis remains unconfirmed.",
        f"Snapshot {now()} ({phase}). Committed {count}/{37*len(methods(cfg))} combinations, {missing} missing rows and {warns} SingleR warnings.",
        "", "## Paired query-cell resampling conditional on fixed models and deployment cutoffs", "",
        "|Endpoint|Estimate (pp)|Lower 95%|Upper 95%|","|---|---:|---:|---:|"]
    for v in table(S/"bootstrap_intervals.csv"):
        lines.append("|{endpoint}|{point_pp}|{lower95_pp}|{upper95_pp}|".format(**v))
    lines+=["","## Open set", "", "Compare methods only at matched coverage. The absolute gap uses equal tissue weights.",
            "", "|Method|Mode|Known accepted (%)|Unknown rejected (%)|AUROC|Risk (%)|Gap (pp)|",
            "|---|---|---:|---:|---:|---:|---:|"]
    for v in rows:
        values=[v["method"],v["mode"],fmt(v["coverage"]),fmt(v["unknown_reject"]),fmt(v["auroc"],1),fmt(v["risk"]),fmt(v["gap_tissue_equal"])]
        lines.append("|"+"|".join(values)+"|")
    lines+=["","## Closed set before rejection","","|Method|Cohort|Studies|All classes|Supported classes|","|---|---|---:|---:|---:|"]
    for v in closed:
        lines.append("|{}|{}|{}|{}|{}|".format(v["method"],v["cohort"],v["studies"],fmt(v["macro_F1"],1),fmt(v["macro_F1_present"],1)))
    lines+=["","See the study and omission tables, panel, runtime and overlap audits and the deviation log for limitations. No inference across studies."]
    return "\n".join(lines)+"\n"

CSV_NAMES={"positive_control","bootstrap_intervals","bootstrap_tests","study_and_leave_one_out","R_packages",
    "study_aliases","training_overlap","evidence_access","pilot_resources","open_rotations","open_by_study",
    "open_summary","closed_studies","closed_summary","score_checks","missing","runtime_by_split","runtime_projection","panel_checks"}
ASSETS={"ANALYSIS_PLAN.md","analysis_plan.zip","analysis_plan.tsq","analysis_plan.tsr","timestamp.json",
        "control.json","DEVIATIONS.md","environment.json","compute_lock.json","compute_lock.sha256","bootstrap_tests.json","bootstrap_done.json"}
def verify_signature():
    stamp_check()
    o="openssl"
    z=X/"analysis_plan.zip"
    raw=(LOG/"tsverify.log").read_bytes()
    s=raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf8")
    for flag,file in [("-queryfile",z.with_suffix(".tsq")),("-data",z)]:
        res=sp.run([o,"ts","-verify","-in",z.with_suffix(".tsr"),flag,file,"-CAfile",LOG/"trust.pem"],
                   capture_output=True,timeout=20,creationflags=sp.CREATE_NO_WINDOW)
        text=(res.stdout+res.stderr).decode(errors="replace")
        require(res.returncode==0 and "Verification: OK" in text,"TSA verification "+text)
        s+="\n"+now()+" recheck "+flag+"\n"+text
    return s.encode("utf8")
def scan(body):
    allowed={k+".csv" for k in CSV_NAMES}|ASSETS|{"REPORT.md","tsverify.log"}
    require(set(body)==allowed,"unexpected files")
    with zipfile.ZipFile(io.BytesIO(body["analysis_plan.zip"])) as z:
        require(sorted(z.namelist())==["ANALYSIS_PLAN.md","control.json","evaluator.py"],"ZIP allowlist")
        for f in z.namelist():
            require(z.read(f)==((HERE if f.endswith(".py") else X)/f).read_bytes(),"stamp member")
    for name,b in body.items():
        if name.endswith((".zip",".tsq",".tsr")):continue
        text=b.decode("utf-8-sig")
        require(not re.search(r"(?i)(?<![ACGT])[ACGT]{14,}(?![ACGT])",text),"barcode "+name)
        require(not re.search(r"(?i)\bAT[1-5CM]G\d{5}\b",text),"feature trace "+name)
        if name.endswith(".csv"):
            rows=csv.DictReader(io.StringIO(text))
            fields=rows.fieldnames
            require(fields and len(fields)<=60 and "analysis" in fields and
                    not set(map(str.lower,fields))&{"label","labels","barcode","cell_ordinal","assigned","logits","feature","expression","source_row","cell_id","cell_key","profile_sha256","predicted.id","gene","predictions","query","train","ordinal","scores","score"},"schema "+name)
            count=0
            for v in rows:
                count+=1
                require(v["analysis"]==TAG and None not in v and all(u is not None and len(u)<850 for u in v.values()),name+" row")
                if "study" in fields:require(v["study"] in (*ORDER,""),"study")
                if "held" in fields:require(v["held"] in (*TISSUES,"closed"),"tissue")
            require(count<=1200,"not a bounded aggregate "+name)
        elif name.endswith(".json"):
            data=json.loads(text)
            def walk(o):
                if isinstance(o,dict):
                    require(not set(o)&{"cell_ordinal","barcode","counts_matrix","assigned","logits","predictions","query_labels","labels"},"json data")
                    for value in o.values():walk(value)
                if isinstance(o,list):
                    require(len(o)<=1500 and not any(isinstance(v,list) and len(v)>100 for v in o),"array")
                    for value in o:walk(value)
            walk(data)

def build(cfg,final):
    rows,cl,count,missing=collect(cfg,final)
    body={name:(X/name).read_bytes() for name in ASSETS}
    body.update({name+".csv":(S/(name+".csv")).read_bytes() for name in CSV_NAMES})
    body["tsverify.log"]=verify_signature()
    body["REPORT.md"]=report(cfg,final,rows,cl,count,missing).encode("utf8")
    scan(body)
    body["verification.json"]=json.dumps(dict(analysis=TAG,at=now(),final=final,verified=True,
        aggregate_allowlist=True,nested_zip_checked=True,barcode_and_feature_scan=True,
        timestamp_query_and_data_verified=True,standalone_cell_labels=False,expression_matrices=False,
        committed=count,expected=37*len(methods(cfg)),missing_rows=missing,main_conclusion="unconfirmed"),
        ensure_ascii=False,indent=2).encode("utf8")
    manifest="".join(hashlib.sha256(b).hexdigest()+"  "+n+"\n" for n,b in sorted(body.items()))
    body["SHA256SUMS"]=manifest.encode("ascii")
    staging=X/("delivery."+str(time.time_ns())+".pending")
    staging.mkdir()
    for n,b in body.items():put(staging/n,b)
    verify_folder(staging)
    backup=X/("snapshot."+str(time.time_ns()))
    if RETURN.exists():os.rename(RETURN,backup)
    try:os.rename(staging,RETURN)
    except Exception:
        if backup.exists():os.rename(backup,RETURN)
        raise
    verify_folder(RETURN)
    log("delivery pass "+str((final,count,missing)))
def verify_folder(p):
    pairs={n:h for h,n in (line.split("  ") for line in (p/"SHA256SUMS").read_text().splitlines())}
    require(set(t.name for t in p.iterdir())==set(pairs)|{"SHA256SUMS"} and
            all(sha(p/n)==h for n,h in pairs.items()),"delivery SHA256")
if __name__=="__main__":
    with mutex():build(config(),final="--final" in sys.argv)
