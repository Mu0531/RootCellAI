"""Aggregate-only exports. Keep exact decision input and portable SHA256SUMS."""
from common import *
from evaluate import B_METHOD, M_METHOD, summary_tables, F
from policies import POL_SEAL
import io
import math

PRIVATE=OUT/"results"
PUBLIC=OUT/"public_k9_summaries"
FINAL=OUT/"verification.json"
TITLES=dict(zip(ORDER,("Ryu","Denyer","Zhang","Wendrich","Jean-Baptiste","Shulse","Shahan","Gala","Nolan")))

def number(x):
    if x is None:
        return ""
    if isinstance(x,(F,float)):
        require(math.isfinite(x),"Nonfinite summary")
        return format(float(x),".17g")
    return x

def csv_bytes(rows,exact=False):
    text=io.StringIO(newline="")
    fields=list(rows[0])
    w=csv.DictWriter(text,fieldnames=fields,lineterminator="\n")
    w.writeheader()
    for r in rows:
        require(set(r)==set(fields),"CSV schema")
        w.writerow({k:str(v) if exact and isinstance(v,F) else number(v) for k,v in r.items()})
    return text.getvalue().encode("utf-8-sig")

def fmt(x,m=100):
    return "—" if x is None else "%.3f"%(float(x)*m)

def render(r):
    agg=summary_tables(r)
    tables={**agg,**{k:r[k] for k in ("rotations","strata","closed","hvg")}}
    artifacts={k+".csv":csv_bytes(v) for k,v in tables.items()}
    artifacts["primary_exact.csv"]=csv_bytes(r["primary"],True)
    for key in ("decision","sensitivities","copilot"):
        artifacts[key+".json"]=canon(r[key])+b"\n"
    return artifacts,{k:len(v) for k,v in tables.items()}

def publish(result,proof):
    payload,counts=render(result)
    require(counts["by_study"]==378 and counts["by_tissue"]==504 and counts["study_equal"]==84
            and counts["contrasts_pp"]==104 and counts["rotations"]==2184 and counts["hvg"]==7,
            "Summary coverage")
    require(result["decision"]["K_new"]==5 and result["decision"]["n_rotations"]==28
            and result["decision"]["n_endo_applicable"]==23,"Decision denominators")
    for name,raw in payload.items():
        if name.endswith(".csv"):
            reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            require(not set(reader.fieldnames)&{"barcode","label","ordinal","query","train","tissue","profile_sha256",
                "cell_key","source_row","selection_row","logits","predictions"} and
                sum(1 for _ in reader)==(56 if name=="primary_exact.csv" else counts[name[:-4]]),"Aggregate schema")
    files={k:hashlib.sha256(v).hexdigest() for k,v in payload.items()}
    verification=dict(verified=True,protocol_sha256=PROTO,storage_sha256=SPEC,identity_sha256=sha(IDENT),
            policy_lock_sha256=sha(POL_SEAL),gate_sha256=sha(GATE),heads=831,policies=156,splits=277,
            self_checks=proof,files=files,aggregate_rows=counts,per_cell_data_in_summaries=False)
    payload["verification.json"]=canon(verification)+b"\n"
    payload["SHA256SUMS"]="".join(hashlib.sha256(payload[k]).hexdigest()+"  "+k+"\n" for k in sorted(payload)).encode()
    for dest in (PRIVATE,PUBLIC):
        tmp=dest.with_name(dest.name+"."+str(time.time_ns())+".pending")
        if not dest.exists():
            for k,b in payload.items():
                write(tmp/k,b)
            tmp.rename(dest)
        require({p.name for p in dest.iterdir()}==set(payload) and
                all((dest/k).read_bytes()==v for k,v in payload.items()),"Summary reload")
    sealed(FINAL,verification)
