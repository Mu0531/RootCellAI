"""Presentation only. Render study tables using verified aggregate CSVs."""
import csv
import hashlib
import json
from pathlib import Path

OUT = Path("results/calibration")
STUDIES = ["SRP171040", "SRP173393", "SRP182008", "SRP235541"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(name):
    with (OUT/(name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def rows():
    proof = json.loads((OUT/"verification.json").read_text("utf8"))
    for name, expected in proof["outputs"].items():
        if digest(OUT/name) != expected:
            raise ValueError(name)
    def key(r):
        return tuple(r.get(k, "") for k in ("model", "state", "policy", "label", "comparison"))
    source = {}
    data = []
    for r in records("summary"):
        table = r["table"]
        if table not in source:
            lookup = source[table] = {}
            for v in records(table):
                lookup[key(v), v["study"]] = v
        cols = [source[table][key(r), h][r["metric"]] for h in STUDIES]
        if sum(c != "NA" for c in cols) != int(r["valid_k"]):
            raise ValueError("Invalid coverage")
        data.append([table, *key(r), r["metric"], *cols, r["mean"], r["sample_sd"],
                     r["minimum"], r["maximum"], r["worst"], r["valid_k"],
                     r["min_study"], r["max_study"]])
    return data


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RootCellAI · Reliability across studies</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f4;color:#142f34;font:15px/1.55 system-ui,sans-serif}
main{max-width:1290px;padding:28px 34px;margin:auto}a{color:#006859}header{display:flex;
justify-content:space-between;flex-wrap:wrap;border-bottom:1px solid #b6c7c6;padding-bottom:12px}
header b,small{font:600 12px/1.55 system-ui;letter-spacing:1px}nav{display:flex;gap:16px}
h1{font-size:clamp(26px,3.2vw,42px);letter-spacing:-1.4px;margin:22px 0 8px;line-height:1.2}
h2{font-size:20px;margin:0 0 8px}p{max-width:94ch;margin:8px 0 15px}section{background:white;
border:1px solid #d9e1e0;border-radius:10px;padding:20px 24px;margin-top:18px} .pair{display:grid;
grid-template-columns:1fr 1fr;gap:16px}strong{color:#00695c}
svg{width:100%;display:block;max-width:610px;font-size:13px;fill:#19373b} .controls{display:flex;
flex-wrap:wrap;gap:12px;margin:12px 0}label{font-size:12px;color:#37565a}select{display:block;
border:1px solid #b2c7c4;color:#173638;border-radius:6px;padding:8px;font:inherit;font-size:14px;
background:white;max-width:100%}table{border-collapse:collapse;font:13px/1.45 system-ui;width:100%;
font-variant-numeric:tabular-nums}td,th{padding:8px 9px;white-space:nowrap;text-align:right;
border-bottom:1px solid #dfebea}th{text-align:right;background:#eaf1ef}td:first-child,th:first-child{
text-align:left;position:sticky;left:0;background:#f4f8f7}td:nth-child(7){background:#ebf7f2;font-weight:650}
tr:hover td{background:#fcf4df}.scroll{overflow:auto}.caption{color:#4b6669;font-size:13px}
#caption{font-weight:600;color:#05675a}footer{padding:20px 2px;color:#415d61;font-size:13px}
@media(max-width:900px){main{padding:14px}.pair{grid-template-columns:1fr;gap:0}section{padding:14px}}
</style></head><body><main><header><b>ROOTCELLAI &nbsp; / &nbsp; CALIBRATION &nbsp; / &nbsp; FOUR HELD-OUT STUDIES</b>
<nav><a href="REPORT.md">Report</a><a href="reliability.html">Calibration &amp; risk plots</a>
<a href="verification.json">Verification</a></nav></header>
<h1>How well did the 90% target transfer?</h1>
<p>For the single-seed MLP, inner-LODO calibration moved coverage closer to the target in
<strong>three of four studies</strong> compared with in-domain calibration. Risk among accepted
cells rose in all four. The signed Endodermis gap increased in two studies and decreased in two.</p>
<b style="color:#b34a1b">● A &nbsp; In-domain TS</b> &nbsp; &nbsp;
<b style="color:#007b6a">● B &nbsp; Inner-LODO TS</b>
<div class="pair"><section><small>COVERAGE TRANSFER &nbsp; / &nbsp; Single MLP</small>
<h2>Absolute deviation from 90%</h2><div id="dev"></div>
<p class="caption">Closer to zero means better transfer. Mean deviation fell from 7.73 to 2.45 percentage points.
The uncalibrated reference averaged 2.21 points.</p></section>
<section><small>TISSUE COVERAGE &nbsp; / &nbsp; Single MLP</small><h2>Endodermis coverage minus overall coverage</h2>
<div id="gap"></div><p class="caption">Negative values indicate lower coverage of Endodermis.
The signed mean changed from −1.84 to −2.10 points. Opposite signs across studies limit its interpretation.</p>
</section></div>
<section><h2>Study estimates and paired changes</h2>
<div class="controls">
<label>Results<select id="table"><option value="selective">Selective prediction</option>
<option value="calibration">Calibration</option><option value="classes">Reference class</option>
<option value="switches">Acceptance switches</option><option value="thresholds">Predicted class cutoffs</option>
<option value="outside">Outside supplement</option></select></label>
<label>Model<select id="model"><option value="mlp_20261222">Single MLP</option><option value="mlp_ens">MLP ensemble</option>
<option value="logreg">LogReg</option><option value="lgbm">LightGBM</option></select></label>
<label>Rule<select id="policy"></select></label><label>View<select id="comparison"></select></label>
<label>State<select id="state"></select></label><label>Class<select id="label"></select></label>
</div><div id="caption"></div>
<div class="scroll"><table><thead><tr><th>Measure</th><th>K</th><th>SRP171040</th><th>SRP173393</th>
<th>SRP182008</th><th>SRP235541</th><th>Mean</th><th>SD</th><th>Min</th><th>Max</th><th>Worst study</th>
</tr></thead><tbody id="body"></tbody></table></div>
<p class="caption">Entries are proportions, scores or counts. SD uses K − 1. Hover over a minimum or maximum for
the corresponding studies. NA indicates an undefined value. Temperature and threshold extrema have no preferred direction.
Outside acceptance has no biological correctness interpretation. <a id="download">Open source table</a></p></section>
<footer>Each study receives equal weight. The study count remains four across seeds and models. All classification
errors refer to scPlantDB silver labels. The 7,940 outside cells are separate from the 52,384 closed-set cells.
See <a href="summary.csv">summary statistics</a>, <a href="bins.csv">bin counts</a> and
<a href="reach.csv">source-to-acceptance accounting</a>.</footer></main>
<script>
const data=DATA_ROWS, $=id=>document.getElementById(id)
const names={U:"Uncalibrated",A:"In-domain TS",B:"Inner-LODO TS",locked:"Locked 90% target",
fixed80:"Fixed MSP ≥ 0.80",budget90:"Retrospective 90%",budget80:"Retrospective 80%",
by_class:"B by predicted class",B_minus_A:"B − A",ensemble_minus_single_seed:"Ensemble − single MLP",
by_class_minus_global:"By class − global B"}
const metrics={deviation:"Absolute deviation",gap:"Signed gap",T:"Temperature",tau:"Threshold",
accepted:"Accepted",errors:"Errors",relative_rejection:"Relative rejection",coverage:"Class coverage",
hits:"Correct and accepted",recall:"Effective recall",share:"Class share",rejection:"Class rejection",
nll:"NLL",brier:"Brier",ece:"ECE",aurc:"AURC",risk:"Selective risk",C_endo:"Endodermis coverage",
R_endo:"Effective recall",c:"Overall coverage",lower:"Coverage lower bound",n:"Cells",endo_n:"Reference Endodermis",
endo_share:"Endodermis share",endo_accepted:"Accepted Endodermis",endo_hits:"Correct accepted Endodermis",
random_C:"Random coverage",random_R:"Random effective recall",random_risk:"Random risk"}
function chart(k,id,lo,hi){
 const a=data.filter(r=>r[0]==="selective"&&r[1]==="mlp_20261222"&&r[3]==="locked"&&r[6]===k)
 const x=v=>100+310*(v-lo)/(hi-lo)
 let s='<svg viewBox="0 0 540 194" role="img" aria-label="'+metrics[k]+' in percentage points">'
 s+='<text x="0" y="14">Study</text><text x="253" y="14" text-anchor="middle">Percentage points</text>'
 s+='<text x="457" y="14" fill="#b34a1b" text-anchor="end">A</text><text x="530" y="14" fill="#007b6a" text-anchor="end">B</text>'
 s+='<path d="M'+x(0)+' 26V168" stroke="#749398" stroke-dasharray="3 3"/>'
 ;[lo,hi,...(lo<0?[0]:[])].forEach(t=>s+='<text text-anchor="middle" x="'+x(t)+'" y="187">'+t+'</text>')
 ;["171040","173393","182008","235541"].forEach((study,i)=>{
 const y=44+i*36, u=100*a.find(r=>r[2]==="A")[7+i],v=100*a.find(r=>r[2]==="B")[7+i]
 s+='<text x="0" y="'+(y+4)+'">SRP'+study+'</text><line x1="'+x(u)+'" x2="'+x(v)+'" y1="'+y+'" y2="'+y+'" stroke="#a7bdbe" stroke-width="3"/>'
 ;[u,v].forEach((t,j)=>{let c=j?"#007b6a":"#b34a1b"
 s+='<circle cx="'+x(t)+'" cy="'+y+'" r="5" fill="'+c+'"/><text x="'+(457+73*j)+'" y="'+(y+4)+'" fill="'+c+'" text-anchor="end">'+t.toFixed(2)+'</text>'})
 })
 $(id).innerHTML=s+'</svg>'
}
function render(){
 const t=$("table").value, m=$("model").value
 let rows=data.filter(r=>(r[0]===t||r[0]===t+"_changes")&&r[1]===m)
 for(const [id,j] of [["policy",3],["comparison",5],["state",2],["label",4]]){
   let e=$(id), before=e.value, keys=[...new Set(rows.map(r=>r[j]))]
   if(id==="policy")keys.sort((a,b)=>Object.keys(names).indexOf(a)-Object.keys(names).indexOf(b))
   const fallback=({label:"Endodermis",policy:"locked",state:"B",comparison:""})[id]
   e.replaceChildren(...keys.map(k=>new Option(names[k]||k||"Estimates",k)))
   e.value=keys.includes(before)?before:keys.includes(fallback)?fallback:keys[0]
   e.parentElement.hidden=keys.length===1&&!keys[0]
   rows=rows.filter(r=>r[j]===e.value)
 }
 let order="T tau nll brier ece aurc n accepted c deviation risk endo_n endo_accepted endo_share lower C_endo gap R_endo".split(" ")
 function rank(k){return order.includes(k)?order.indexOf(k):100}
 rows.sort((a,b)=>rank(a[6])-rank(b[6]))
 const format=v=>v==="NA"?"NA":Number.isInteger(+v)?String(+v):(+v).toFixed(5)
 $("body").innerHTML=rows.map(r=>'<tr><td>'+(metrics[r[6]]||r[6].replaceAll("_"," "))+'</td><td>'+r[16]+
 '</td>'+r.slice(7,13).map(v=>'<td>'+format(v)+'</td>').join("")+
 '<td title="'+r[17]+'">'+format(r[13])+'</td><td title="'+r[18]+'">'+format(r[14])+
 '</td><td>'+(r[15]==="NA"||t==="outside"?"—":r[15].replaceAll("|",", "))+'</td></tr>').join("")
 $("download").href=rows[0][0]+".csv"
 $("caption").textContent=t==="outside"?"Separate QC-passing outside cohort · post-lock inference":
 t==="switches"?"B relative to A · incoming and outgoing sets":$("comparison").value?names[$("comparison").value]:
 t==="thresholds"?"Predicted class from B · fallback details in source table":"Closed set · four studies"
}
chart("deviation","dev",0,14);chart("gap","gap",-13,13)
document.querySelectorAll("select").forEach(e=>e.onchange=render);render()
</script></body></html>
"""


if __name__ == "__main__":
    data = rows()
    path = OUT/"index.html"
    tmp = path.with_suffix(".part")
    tmp.write_text(HTML.replace("DATA_ROWS", json.dumps(data, separators=(",", ":"))),
                   encoding="utf8", newline="\n")
    tmp.replace(path)
    print(len(data), "verified summary rows rendered", digest(path))
