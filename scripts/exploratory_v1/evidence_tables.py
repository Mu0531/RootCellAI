from pathlib import Path
import io,zipfile,re,xml.etree.ElementTree as ET,csv
d=Path(__file__).resolve().parents[2]/"artifacts/exploratory_v1/sources"
def sheets(b):
    z=zipfile.ZipFile(io.BytesIO(b))
    txt=[]
    if "xl/sharedStrings.xml" in z.namelist():
        txt=["".join(item.itertext()) for item in ET.fromstring(z.read("xl/sharedStrings.xml"))]
    for name in z.namelist():
        if not re.match(r"xl/worksheets/sheet\d+\.xml",name):continue
        rows=[]
        for row in ET.fromstring(z.read(name)).findall(".//{*}row"):
            a=[]
            for c in row.findall("{*}c"):
                v=c.findtext("{*}v")
                a.append(txt[int(v)] if c.get("t")=="s" else v if v is not None else "".join(c.itertext()))
            rows.append(a)
        yield name,rows
if __name__=="__main__":
    with zipfile.ZipFile(d/"llm_zip") as z:
        for k in ("Table S1.xlsx","Table S2.xlsx","Table S3.xlsx"):
            for name,rows in sheets(z.read(k)):
                print(k,name,len(rows),str(rows[:2])[:310])
                if k.startswith("Table S1"):
                    with (d/"llm_s1.csv").open("w",encoding="utf8",newline="") as f:csv.writer(f).writerows(rows)
                    for i,r in enumerate(rows):
                        if re.search(r"root|SRP171040|SRP169576|SRP285817|SRP267870",str(r),re.I):print(i+1,str(r)[:150])
