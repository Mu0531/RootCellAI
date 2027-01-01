"""Post-unblinding study-level evidence, not an overlap claim about individual cells."""
from bootstrap import *
from evidence_tables import sheets
import xml.etree.ElementTree as ET
import re
SRC_AN="https://github.com/chunyang-sea/scPlantAnnotate/blob/main/data/arabidopsis_dataset_tissue_celltypes.csv"
SRC_LL="https://academic.oup.com/gpb/article/23/3/qzaf024/8081791"
SRC_ZIP="https://pmc-oa-opendata.s3.amazonaws.com/PMC12417071.1/qzaf024_supplementary_data.zip"
SRC_F="https://doi.org/10.21203/rs.3.rs-5219487/v1"
F_LINK="https://www.researchgate.net/publication/385120930_scPlantFormer_A_Lightweight_Foundation_Model_for_Plant_Single-Cell_Omics_Analysis"
def main():
    stamp_check()
    d=X/"sources"
    inv=table(E.ADM/"inventory.csv")
    old={r["study"]:r["url"] for r in table(ROOT/"configs/scplantdb_sources.csv")}
    llm_zip=d/"llm_zip"
    require(sha(llm_zip)=="aba08e1b0a25d2cef0a9bf77b9c7f1719c1db6d0cf5228dd23177eee9a6d374e","S1 hash")
    with zipfile.ZipFile(llm_zip) as z:
        _,llm=next(sheets(z.read("Table S1.xlsx")))
    require(len(llm)==240 and "training" in llm[0][0],"S1 header")
    with (d/"ann.csv").open(encoding="utf8",newline="") as f:
        ann=list(csv.reader(f,delimiter="\t"))
    a={r[0]:i for i,r in enumerate(ann,1) if r and r[0].startswith(("SRP","ERP","DRP","CRA"))}
    require(len(a)==26,"scPlantAnnotate CSV")
    lltext=" ".join(ET.parse(d/"llm_xml").getroot().itertext())
    require("GSE122687" in lltext and "excluded from the pretraining" in lltext,"Exclusion")
    aliases=[];out=[]
    years=[2019,2019,2019,2020,2019,2019,2022,2021,2023]
    for s,year in zip(ORDER,years):
        metadata=[r for r in inv if r["study"]==s]
        srp,series,prj,author=next(iter({tuple(r[k] for k in ("study","series","project","name")) for r in metadata}))
        require(all((srp,series,prj,author)==tuple(r[k] for k in ("study","series","project","name")) for r in metadata),"aliases")
        use={r["SRX"] for r in metadata if r["keep"]=="True"}
        file=load(E.PRE/"counts"/(s+".json"))["archive"]
        if s in old:url=old[s]
        else:
            receipt=load(ROOT/(file["source"]+".receipt.json"))
            require(receipt["sha256"]==file["sha256"],"archive")
            url=receipt["url"]
        require(url.endswith(s+".h5ad.gz"),"scPlantDB")
        matches={i:r for i,r in enumerate(llm,1) if len(r)>12 and r[0]=="Arabidopsis thaliana" and
                 (s==r[3] or prj==r[2] or (r[-1].startswith(author+" ") and str(year) in r[-1]))}
        require(matches and all(r[2]==prj and r[3]==s and r[-1].startswith(author+" ") and
                 str(year) in r[-1] for r in matches.values()),"alias inconsistency "+s)
        lib=set(re.findall(r"SRX\d+"," ".join(r[1] for r in matches.values())))
        ref=next(iter(matches.values()))
        alias=dict(study=s,GSE=series if series!="none" else "GSE unavailable",PRJNA=prj,author_year=f"{author} {year}",
                   PMID=ref[-2],scPlantDB_id=s,scPlantDB_tissue=ref[4])
        aliases.append(dict(**alias,scPlantDB_source=url,project_admitted_SRX=len(use),
                            S1_table_SRX=len(lib),S1_shared_admitted_SRX=len(use&lib)))
        for model in ("scPlantAnnotate","scPlantLLM","scPlantFormer"):
            if model=="scPlantAnnotate":
                status="study overlap" if s in a else "absent from list"
                note=f"Arabidopsis training CSV row {a[s]} matches the SRP. Study-level evidence only, no library list." if s in a else "No SRP or matching alias in this version of the 26-study Arabidopsis list."
                src=SRC_AN;other="https://pmc.ncbi.nlm.nih.gov/articles/PMC13669912/"
            elif model=="scPlantLLM":
                status="study overlap" if s!="SRP169576" else "unresolved"
                note=f"Training Table S1 rows {min(matches)}–{max(matches)} match SRP, BioProject and author-year. Admitted SRX count {len(use)}, matches {len(use&lib)}."
                if s=="SRP169576":note+=" The article reports GSE122687 excluded from pretraining and used for independent testing and fine-tuning, in conflict with the table."
                src=SRC_ZIP;other=SRC_LL
            else:
                status="unresolved"
                note="The preprint cites scPlantDB and refers to Supplementary Table 3. HTTP 403 at source. The accessible text and repository lack a verifiable pretraining list."
                if s in ("SRP169576","SRP171040"):note+=" A downstream integration example does not establish pretraining overlap."
                src=SRC_F;other=F_LINK
            out.append(dict(model=model,**alias,training_overlap=status,evidence=note,source=src,context=other))
    summary("study_aliases.csv",aliases)
    summary("training_overlap.csv",out)
    summary("evidence_access.csv",[
        dict(resource="PCTE-Bench",result="Full-evidence and in situ hybridization scoring skipped across all nine studies. DOI HTTP 403 and GitHub rate limits prevented verification of code and terminology.",url="https://doi.org/10.64898/2026.12.12.773536",digest=sha(X/"tmp/pcte_crossref")),
        dict(resource="scPlantAnnotate",result="Training CSV accessible on GitHub. Git blob SHA-1 recorded.",url=SRC_AN,digest="28a57a6992427dc9cafc34e295fb4dfb701d2b2a"),
        dict(resource="scPlantLLM",result="Europe PMC supplement returned HTTP 429. Used Table S1 from the open PMC archive. ZIP SHA-256 recorded.",url=SRC_ZIP,digest=sha(llm_zip)),
        dict(resource="scPlantLLM_text",result="Text available for independent testing and fine-tuning statements. Article XML SHA-256 recorded.",url=SRC_LL,digest=sha(d/"llm_xml")),
        dict(resource="scPlantFormer",result="Research Square HTTP 403. Supplementary Table 3 unavailable in the accessible preprint and repository. Repository snapshot SHA-256 recorded.",url="https://github.com/zhanglab-wbgcas/scPlantFormer",digest=sha(d/"former_github")),
        dict(resource="scPlantDB",result="Dynamic catalog and HTTP 429 for Europe PMC supplements. Cross-checked nine admission records, download receipts and the training supplement. Inventory SHA-256 recorded.",url="https://biobigdata.nju.edu.cn/scplantdb/",digest=sha(E.ADM/"inventory.csv"))])
    print(now(),"audit complete",len(out))
if __name__=="__main__":main()
