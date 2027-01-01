import os as _network_os
if _network_os.environ.get("ROOTCELL_ALLOW_NETWORK") != "1":
    raise SystemExit("Network utility disabled. See the replay notes.")
"""Public bibliographic, dataset and supplement lookup only. No model execution."""
import pathlib,urllib.request as u,concurrent.futures as cf,sys,hashlib,zipfile,json
x=pathlib.Path(__file__).resolve().parents[2]/"artifacts/exploratory_v1"
d=x/"sources";d.mkdir(exist_ok=True)
urls={
 "ann_data":"https://github.com/chunyang-sea/scPlantAnnotate/tree/main/data",
 "ann_api":"https://api.github.com/repos/chunyang-sea/scPlantAnnotate/contents/data",
 "llm_xml":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12417071/fullTextXML",
 "llm_supp":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12417071/supplementaryFiles",
 "db_xml":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10767885/fullTextXML",
 "db_supp":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10767885/supplementaryFiles",
 "db":"https://biobigdata.nju.edu.cn/scplantdb/",
 "former":"https://www.researchsquare.com/article/rs-5219487/v1",
 "former_meta":"https://api.crossref.org/works/10.21203/rs.3.rs-5219487/v1",
 "former_github":"https://github.com/zhanglab-wbgcas/scPlantFormer",
 "llm_github":"https://github.com/compbioNJU/scPlantLLM",
}
if sys.argv[1:]==["supplements"]:
    urls={k:v for k,v in urls.items() if k in ("llm_supp","db_supp")}
    urls["llm_zip"]="https://pmc-oa-opendata.s3.amazonaws.com/PMC12417071.1/qzaf024_supplementary_data.zip"
elif len(sys.argv)>1:urls=dict(zip(sys.argv[1::2],sys.argv[2::2]))
def fetch(k):
    try:
        with u.urlopen(urls[k],timeout=150) as f:
            b=f.read(80000000)
            (d/k).write_bytes(b)
            print(k,urls[k],f.status,len(b),hashlib.sha256(b).hexdigest(),flush=True)
            if zipfile.is_zipfile(d/k):
                z=zipfile.ZipFile(d/k)
                print(k,[n for n in z.namelist() if n.endswith((".csv",".xlsx",".tsv",".xls",".docx",".txt",".zip"))][:60],flush=True)
    except Exception as e:print(k,urls[k],str(e),flush=True)
with cf.ThreadPoolExecutor(7) as pool:list(pool.map(fetch,urls))
