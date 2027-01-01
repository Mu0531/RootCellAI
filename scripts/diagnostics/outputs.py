"""Local-only, deterministic tables, receipts and descriptive study aggregates."""
import csv
import hashlib
import json
import io
import math
from pathlib import Path
from statistics import fmean, stdev
from collections import defaultdict

from guard import ROOT, OUT, require, read, sha, now, save_json

HERE = Path(__file__).resolve().parent


def safe(path):
    path = path.resolve()
    require(any(path.is_relative_to(x.resolve()) for x in
                [OUT,ROOT/"artifacts/controls_hvg/analysis"]), "Output location")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True).encode("utf8")


def put(path, data):
    path = safe(path)
    data = data if isinstance(data, bytes) else data.encode("utf8")
    if path.exists():
        require(path.read_bytes() == data, "Preserve existing report: "+str(path))
    else:
        tmp = path.with_suffix(path.suffix+".part")
        tmp.write_bytes(data)
        tmp.rename(path)
    return sha(path)


def table(path, rows):
    require(len(rows)>0, f"Empty table {path}")
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(set(row)==set(rows[0]),f"Inconsistent columns in {path}")
        require(all(not isinstance(x,float) or math.isfinite(x) for x in row.values()),path)
        writer.writerow(row)
    return put(path,buf.getvalue())


def read_csv(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def hashset(files):
    return {p.resolve().relative_to(ROOT).as_posix():sha(p) for p in files}


def check_set(data):
    for name,v in data.items():
        require(sha(ROOT/name)==v, "Changed file: "+name)


def publish(dest, tables, sources, details=None):
    outputs = {}
    for name,rows in tables.items():
        p=dest/(name+".csv")
        outputs[p.name]=dict(rows=len(rows),sha256=table(p,rows))
    payload=dict(inputs=hashset(sources),outputs=outputs,details=details or {})
    put(dest/"audit.json",encode(payload))
    verify(dest)
    print(now(),dest.name,{k:len(r) for k,r in tables.items()},flush=True)


def verify(dest):
    report = read(dest/"audit.json")
    check_set(report["inputs"])
    for name,value in report["outputs"].items():
        path = dest/name
        require(sha(path)==value["sha256"],path)
        with path.open(encoding="utf8",newline="") as fp:
            require(sum(1 for _ in csv.reader(fp))==value["rows"]+1, name)
    return report


def groups(rows, keys):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    for values,items in out.items():
        yield dict(zip(keys,values)),items


def stats(x):
    x=list(x)
    return dict(mean=fmean(x),sd=stdev(x) if len(x)>1 else None,lo=min(x),hi=max(x))


def grid_means(rows, keys, metrics):
    """Report each study, each tissue, and equal study means from a complete grid."""
    report=[]
    for header, group in groups(rows, keys):
        require(len(group)==len({(r["study"],r["held"]) for r in group})==24,
                f"Not a 4x6 grid {header}")
        by_study=[]
        for axis in ("study","held"):
            for k,sub in groups(group,[axis]):
                x=dict(**header,axis=axis,value=k[axis],n=len(sub))
                for key in metrics:
                    values=[r[key] for r in sub if r[key] is not None]
                    x[key]=fmean(values) if values else None
                if axis=="study":
                    by_study.append(x)
                report.append(x)
        require(len(by_study)==4, "Four studies required")
        for op,fn in [("mean",fmean),("min",min),("max",max)]:
            row=dict(**header,axis="study_"+op,value="all",n=4)
            for m in metrics:
                vals=[r[m] for r in by_study if r[m] is not None]
                row[m]=fn(vals) if vals else None
            report.append(row)
    return report
