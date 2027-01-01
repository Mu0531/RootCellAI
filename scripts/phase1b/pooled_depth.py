"""Supplemental check at the empirically pooled TMMp median of 442 UMI."""
from depth_stats import *
A=D/'pooled442'
PLAN=A/'scope.json'
def simulate(c,o,q,genes):
    rng=np.random.Generator(np.random.PCG64([SEED_ROOT,o,6]))
    note=hashlib.sha256()
    parts=[]
    totals=[]
    detect=[]
    for idx,x in c.blocks(q):
        n=x.data.astype('int32')
        p=np.minimum(1.,442/c.total[idx])
        v=rng.binomial(n,np.repeat(p,np.diff(x.indptr))).astype('int32')
        must(np.all(n==x.data) and (v>=0).all() and (v<=n).all(),'Thinning')
        note.update(v.tobytes())
        totals.extend(np.add.reduceat(v,x.indptr[:-1],dtype=np.int64))
        detect.extend(np.add.reduceat(v>0,x.indptr[:-1],dtype=np.int64))
        x.data=v
        x=x[:,genes]
        x.eliminate_zeros()
        parts.append(x)
    return vstack(parts,format='csr'),np.array(totals),np.array(detect),note.hexdigest()

def main():
    policies=guard()
    check(read(D/'identity.json')['code'])
    verify_reference()
    verify()
    must(read(D/'state.json')['status']=='complete','Incomplete main depth analysis')
    store(PLAN,dict(target=442,index=6,method='Paired same roots, independent binomial draw',
          files=hashes([CODE/'pooled_depth.py',CODE/'depth_stats.py',D/'identity.json',
          DIAG/'leaf/eligibility/test_only.csv'])))
    c=Cohort()
    records=[]
    qc=[]
    for o,s in enumerate(STUDIES):
        study=bundle(D/'studies'/(s+'.npz'))
        q,genes=study['rows'],study['genes']
        must(np.array_equal(q,np.flatnonzero(c.study==o)),'Study roster')
        x,umi,dt,checksum=simulate(c,o,q,genes)
        must((umi<=c.total[q]).all() and (dt<=umi).all(),'Sampling')
        qc.append(dict(study=s,n=len(q),median_umi=np.median(umi),median_detected=np.median(dt),
                       below_200=(dt<200).sum(),failure=(dt<200).mean(),zeros=(umi==0).sum(),
                       draw_sha256=checksum))
        sh=packet(A/(s+'.npz'),dict(rows=q,total=umi,detected=dt))
        for t,tissue in enumerate(CLASSES):
            target=A/(jobname(o,t)+'.npz')
            receipt=target.with_suffix('.json')
            must(verify_job(o,t),'Main control not verified')
            ref=bundle(pathjob(o,t))
            idx=c.label[q]!=t
            must(np.array_equal(q[idx],ref['rows']),'Pairing')
            if receipt.exists():
                r=read(receipt)
                must(r['draw']==checksum and r['study']==sh and r['file']==sha(target)
                     and r['plan']==sha(PLAN),'Existing supplement')
                out=bundle(target)
            else:
                print(now(),s,tissue,flush=True)
                mlp,nets,fixed,_=load_heads(c,o,t)
                col=np.searchsorted(genes,mlp['genes'])
                must(np.array_equal(genes[col],mlp['genes']),'HVG union')
                query,frac=take_matrix(x[idx],col,umi[idx],mlp['mean'],mlp['scale'])
                out={'rows':q[idx]}
                for m,z,side in forward(nets,fixed,query):
                    keys=list(CORE[m])
                    if m=='mlp11':
                        side.update(detected=dt[idx],fraction=frac)
                        keys.extend(['detected','fraction'])
                    for k,(sc,reject) in readouts(m,z,policies[f'{m}-s{o}-t{t}'],side,keys).items():
                        key=k if k in ('fraction','detected') else m+'_'+k
                        out[key]=sc
                        out[key+'_reject']=reject
                store(receipt,dict(draw=checksum,study=sh,file=packet(target,out),plan=sha(PLAN)))
                del query,nets,mlp,fixed
            store(A/'state.json',dict(done=6*o+t+1,active=jobname(o,t),time=now(),pid=os.getpid()),True)
            for m,k,key in pairs():
                for scope,sel in [('all',np.ones(idx.sum(),bool)),('retained',dt[idx]>=200)]:
                    orig=ref[key+'_reject'][0,sel]
                    new=out[key+'_reject'][sel]
                    both=sel if scope=='all' else sel&(study['detected'][-1,idx]>=200)
                    records.append(dict(study=s,held=tissue,model='depth' if k==key else m,score=k,
                           scope=scope,n=len(new),n_common=int(both.sum()),rejection=new.mean(),
                           paired_baseline=orig.mean(),drift_pp=100*(new.mean()-orig.mean()),
                           auroc=auc(ref[key][0,sel],out[key][sel]),
                           vs450_common_pp=100*(out[key+'_reject'][both].mean()-ref[key+'_reject'][-1,both].mean())))
            gc.collect()
    df=pd.DataFrame(records)
    must(len(df)==768,'Supplement grid')
    cols=['rejection','paired_baseline','drift_pp','auroc','vs450_common_pp']
    by=df.groupby(['model','score','scope','study'])[cols].mean().reset_index()
    summary=by.groupby(['model','score','scope'])[cols].mean().reset_index()
    for k,data in [('folds',df),('study',by),('summary',summary),('qc',pd.DataFrame(qc))]:
        table(A/(k+'.csv'),data)
    store(A/'state.json',dict(done=24,status='complete',time=now(),pid=os.getpid(),active=None),True)
    print(summary[summary.scope=='all'].to_string(index=False))

if __name__=='__main__':
    with single('pooled442',1.6):main()
