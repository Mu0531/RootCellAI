"""Test-only leaf audit. Read raw integer CSR counts without changing any training input."""
import csv
from pathlib import Path
import re
from collections import Counter
import h5py
import numpy as np
from scipy.sparse import csr_matrix

from guard import ROOT,OUT,require,sha,read,now,cpu_only
from outputs import HERE,read_csv,publish,verify
from leaf_source import MATRIX,ARCHIVE,RECEIPT

LEAF=OUT/"leaf"
CHECK=LEAF/"eligibility"
GENES=ROOT/"configs/agi_features.csv"
LIBS=ROOT/"configs/scplantdb_libraries.csv"
TYPES=("Mesophyll","Leaf guard cell")
SAMPLES={f"SRX{10136411+i}":(f"GSM{5097888+i}",
           "Col-0 (ATML1p::YFP-RCI2A)" if i==0 else "Col-0 (TMMp::TMM-YFP)") for i in range(4)}


def authenticated():
    rec=read(RECEIPT)
    require(sha(MATRIX)==rec["matrix_sha256"]=="ac7d6b662f537902bd9e343ad3aee119d7b957abdfa785940753bbaff5a347dc"
        and sha(ARCHIVE)==rec["archive_sha256"]=="f04dfd881497501dbba53534278b140f7de815a32e0b87dd8933efc691763e4d",
        "Unexpected matrix")
    libraries=read_csv(LIBS)
    require(not set(SAMPLES).intersection(r["SRX"] for r in libraries),"Overlapping run")
    require(not {v[0] for v in SAMPLES.values()}.intersection(
        v for r in libraries for v in (r["sample"],r["physical_library"])),"Overlapping sample")


def axes(f):
    genes=read_csv(GENES)
    col=np.array([int(r["h5ad_col0"]) for r in genes])
    gene_names=f["raw/var/_index"].asstr()[:]
    require(len(gene_names)==len(set(gene_names))==53678 and len(col)==32241 and
             np.array_equal(gene_names[col],[r["h5ad_id"] for r in genes]) and
             np.array_equal(np.arange(len(col)),[int(r["agi_col0"]) for r in genes]),"AGI axis")
    obs=f["obs"]
    for key,v in [("Dataset","SRP307169"),("Condition","Normal"),("Organ","Leaf"),
                  ("Tissue","True leaf"),("ACE","10 days after germination"),("Libraries","10x Genomics")]:
        require((obs[key].asstr()[:]==v).all(),key)
    ids=obs["_index"].asstr()[:]
    library=obs["Orig.ident"].asstr()[:]
    require(len(ids)==len(set(ids))==17441 and set(library)==set(SAMPLES),"Library identity")
    require(all(re.fullmatch(re.escape(lib)+r"@@_[ACGT]{16}-[0-9]+",cell)
                for cell,lib in zip(ids,library)),"Barcode identity")
    require(all(SAMPLES[k][1]==g for k,g in zip(library,obs["Genotype"].asstr()[:])),"Genotype")
    x=f["raw/X"]
    ind=x["indptr"][:].astype(np.int64)
    require(x.attrs["encoding-type"]=="csr_matrix" and tuple(x.attrs["shape"])==(len(ids),len(gene_names))
         and len(ind)==len(ids)+1 and ind[0]==0 and ind[-1]==len(x["indices"])==len(x["data"]) and
         np.all(np.diff(ind)>0) and np.array_equal(np.diff(ind),obs["nFeature_RNA"][:]),"CSR structure")
    return col,library,obs["Celltype"].asstr()[:],ind


def blocks(f,ind,axis):
    x=f["raw/X"]
    counts=f["obs/nCount_RNA"][:]
    for lo in range(0,len(ind)-1,512):
        hi=min(lo+512,len(ind)-1)
        span=slice(ind[lo],ind[hi])
        v,j=x["data"][span],x["indices"][span]
        require(v.min()>0 and v.max()<2**31 and np.array_equal(v,np.floor(v)) and
                j.min()>=0 and j.max()<53678,"Integer raw counts")
        a=csr_matrix((v.astype(np.int32),j,ind[lo:hi+1]-ind[lo]),shape=(hi-lo,53678))
        nnz=a.nnz
        a.sum_duplicates()
        require(nnz==a.nnz and np.array_equal(a.sum(axis=1,dtype=np.int64).A1,counts[lo:hi]),"UMI totals")
        yield np.arange(lo,hi),a[:,axis]


def audit():
    cpu_only()
    authenticated()
    with h5py.File(MATRIX,"r") as f:
        axis,lib,types,ind=axes(f)
        detected,total=np.zeros((2,len(types)),dtype=np.int64)
        for idx,x in blocks(f,ind,axis):
            detected[idx]=x.getnnz(axis=1)
            total[idx]=x.sum(axis=1,dtype=np.int64).A1
        raw=f["obs/nCount_RNA"][:]
    keep=(detected>=200)&(total>0)&np.isin(types,TYPES)
    require((total<=raw).all() and all(np.any(keep&(types==t)) for t in TYPES),"Eligible leaf types")
    candidates=[]
    for name in sorted(set(types)):
        for srx,(gsm,genotype) in SAMPLES.items():
            mask=(types==name)&(lib==srx)
            select=keep&mask
            candidates.append(dict(srx=srx,gsm=gsm,reporter=genotype,label=name,
                total=int(mask.sum()),eligible=int(select.sum()),label_in_scope=name in TYPES,
                median_agi_detected=float(np.median(detected[select])) if select.any() else None,
                median_agi_umi=float(np.median(total[select])) if select.any() else None,
                geo="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="+gsm))
    rows=[dict(row=int(i),srx=lib[i],label=types[i],detected=int(detected[i]),umi=int(total[i]))
          for i in np.flatnonzero(keep)]
    details=dict(total=len(types),unique=len(set(lib)),axis_length=len(axis),integer_counts=True,
                raw_nnz=int(ind[-1]),label_counts=dict(Counter(types)),
                qc_removed_target=int(np.sum(np.isin(types,TYPES)&~keep)),eligible=dict(Counter(types[keep])),
                disjoint_gsm_srx=True,role="test_only",annotation="scPlantDB Celltype",
                agi_umi_fraction=float(total[keep].sum()/raw[keep].sum()))
    publish(CHECK,dict(by_library=candidates,test_only=rows),
             [MATRIX,RECEIPT,ARCHIVE,GENES,LIBS,Path(__file__),HERE/"leaf_source.py",HERE/"outputs.py"],details)
    print(now(),details)


def query(saved):
    """Use only the registered gene axis and the training-derived transformation."""
    from representations import scale
    from permutation import cp10k
    records=read_csv(CHECK/"test_only.csv")
    rows=np.array([int(r["row"]) for r in records])
    total=np.array([int(r["umi"]) for r in records])
    label=np.array([TYPES.index(r["label"]) for r in records],dtype=np.int8)
    code=np.array([list(SAMPLES).index(r["srx"]) for r in records],dtype=np.int8)
    inputs=np.empty((len(rows),len(saved["genes"])),dtype=np.float32)
    with h5py.File(MATRIX,"r") as f:
        axis,lib,types,ind=axes(f)
        require(np.array_equal(lib[rows],[r["srx"] for r in records]) and
                np.array_equal(types[rows],[r["label"] for r in records]),"Leaf rows")
        for idx,x in blocks(f,ind,axis):
            lo,hi=np.searchsorted(rows,[idx[0],idx[-1]+1])
            if hi==lo:
                continue
            data=x[rows[lo:hi]-idx[0]]
            require(np.array_equal(data.sum(axis=1,dtype=np.int64).A1,total[lo:hi]),"Leaf denominator")
            inputs[lo:hi]=cp10k(data[:,saved["genes"]].toarray(),total[lo:hi])
    return scale(inputs,saved),label,code


if __name__=="__main__":
    audit()
