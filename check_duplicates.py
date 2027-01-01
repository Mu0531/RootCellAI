"""Compare count fingerprints on common loci without changing the cohort."""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json

import numpy as np

import cohort_audit as g
from check_counts import CACHE
from check_identity import PRIVATE, OUT, table, read_table
from src.data.inspect_inputs import hashes, require


def screen():
    stats = json.loads((OUT/"matrix_checks.json").read_text(encoding="utf-8"))
    shared=(OUT/"shared_tair.txt").read_text(encoding="utf-8").splitlines()
    lookup={k:v for v,k in enumerate(shared)}
    require(shared and len(lookup)==len(shared), "invalid shared IDs")
    n=sum(m["cells"] for m in stats.values())
    # Screen near duplicates using equal count vectors on subsets of loci. No claim of exhaustive recall.
    nblocks=64
    size=((len(shared)+nblocks-1)//nblocks)*nblocks
    rng=np.random.default_rng(20261221)
    multipliers=rng.integers(1,2**63,size=size,dtype=np.uint64)
    signatures=np.zeros((n,nblocks),dtype=np.uint64)
    keys, fingerprints, barcode_sets = [], defaultdict(list), defaultdict(list)
    summaries=[]
    for lib,meta in sorted(stats.items()):
        path=CACHE/(lib+".npz")
        require(hashes(path)[0]==meta["cache_sha256"],"stale matrix cache")
        with np.load(path,allow_pickle=False) as a:
            local=[lookup.get(k,-1) for k in a["genes"].tolist()]
            require(sum(k>=0 for k in local)==len(shared),"incomplete feature alignment")
            idx=np.asarray(local,dtype=np.int32)[a["i"]]
            v,p,cells=a["v"],a["p"],a["cells"].tolist()
        counts,genes = [],[]
        for j,bc in enumerate(cells):
            block=slice(p[j],p[j+1])
            pos,vals=idx[block],v[block]
            valid=pos>=0
            require(valid.any(), "empty projection")
            counts.append(int(vals.sum()))
            genes.append(len(vals))
            k=len(keys)
            keys.append((meta["study"],lib,j,bc))
            barcode_sets[bc.split("-")[0]].append(k)
            vec=np.zeros(size,dtype="<i4")
            vec[pos[valid]]=vals[valid]
            fingerprints[hashlib.sha256(vec.tobytes()).digest()].append(k)
            weighted=vec.astype(np.uint64)*multipliers
            signatures[k]=weighted.reshape(-1,nblocks).sum(axis=0,dtype=np.uint64)
        require(sum(counts)==meta["total_umi"] and sum(genes)==meta["nnz"], "summary mismatch")
        summaries.append(dict(library=lib,n=len(counts),min_umi=min(counts),median_umi=np.median(counts),
                              max_umi=max(counts),min_genes=min(genes),median_genes=np.median(genes),
                              max_genes=max(genes)))
    table(OUT/"library_qc.csv",summaries)
    require(len(keys)==n, "missing cells")
    exact={pair for members in fingerprints.values() for pair in combinations(members,2)}
    barpairs={pair for members in barcode_sets.values() for pair in combinations(members,2)}
    proposed=set()
    for col in signatures.T:
        order=np.argsort(col)
        values=col[order]
        for start in np.flatnonzero((values[1:]==values[:-1]) & (values[:-1]!=0)):
            j=start+1
            while j<n and values[j]==values[start]:
                proposed.add(tuple(sorted([int(order[start]),int(order[j])])))
                j+=1
    candidates=proposed | barpairs | exact
    wanted=defaultdict(list)
    for a,b in candidates:
        for k in (a,b):
            wanted[keys[k][1]].append(k)
    profiles={}
    for lib,rows in wanted.items():
        with np.load(CACHE/(lib+".npz"),allow_pickle=False) as a:
            local=np.array([lookup.get(k,-1) for k in a["genes"].tolist()],dtype=np.int32)
            idx,v,p=local[a["i"]],a["v"],a["p"]
            for k in sorted(set(rows)):
                j=keys[k][2]
                sl=slice(p[j],p[j+1])
                keep=idx[sl]>=0
                profiles[k]=(idx[sl][keep],v[sl][keep])
    pairs, near = [], []
    for a,b in sorted(candidates):
        va,vb=np.zeros((2,len(shared)),dtype=np.int32)
        va[profiles[a][0]]=profiles[a][1]
        vb[profiles[b][0]]=profiles[b][1]
        score=float(np.minimum(va,vb).sum()/np.maximum(va,vb).sum())
        if score>=.95:
            near.append((a,b))
        pairs.append(dict(id_a="|".join(map(str,keys[a])),id_b="|".join(map(str,keys[b])),
                          same_core=(a,b) in barpairs, weighted_jaccard=score))
    if pairs:
        table(PRIVATE/"profile_pairs.csv",pairs)
    metrics=dict(cells=n,shared_ids=len(shared),cell_pairs=n*(n-1)//2,
                 distinct_profiles=len(fingerprints),exact_pair_count=len(exact),
                 shared_barcode_core_pairs=len(barpairs),
                 cross_study_shared_barcode_pairs=sum(keys[a][0]!=keys[b][0] for a,b in barpairs),
                 subset_fingerprint_pairs=len(proposed),pairs_checked=len(pairs),
                 max_weighted_jaccard=max((row["weighted_jaccard"] for row in pairs),default=None),
                 pairs_ge_095=len(near), screening_only=True)
    g.save_json(OUT/"duplicate_screen.json",metrics)
    print(metrics)


if __name__=="__main__":
    screen()
