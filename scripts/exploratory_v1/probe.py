import os as _network_os
if _network_os.environ.get("ROOTCELL_ALLOW_NETWORK") != "1":
    raise SystemExit("Network utility disabled. See the replay notes.")
import urllib.request as u, concurrent.futures, json, pathlib,traceback,sys
x=pathlib.Path(__file__).resolve().parents[2]/"artifacts/exploratory_v1"
urls={
"pcte_github":"https://api.github.com/search/repositories?q=PCTE-Bench",
"pcte_doi":"https://doi.org/10.64898/2026.12.12.773536",
"pcte_crossref":"https://api.crossref.org/works/10.64898/2026.12.12.773536",
"cran":"https://cloud.r-project.org/bin/windows/base/",
"cran45":"https://cloud.r-project.org/bin/windows/contrib/4.5/PACKAGES.gz",
"bioc":"https://bioconductor.org/packages/3.22/bioc/bin/windows/contrib/4.5/PACKAGES.gz",
"ct":"https://pypi.org/pypi/celltypist/json",
}
def get(k):
    try:
        with u.urlopen(urls[k],timeout=15) as r:
            b=r.read()
            (x/"tmp"/k).write_bytes(b)
            return [k,r.status,r.url,len(b)]
    except Exception as e:
        return [k,urls[k],str(e)]
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    for res in pool.map(get,urls): print(res,flush=True)
