"""Reload all accepted heads, verify holdout identities and recompute outer and inner logits."""
from run_sensitivity import *
from sklearn.preprocessing import normalize
from scipy.special import softmax

DIR=OUT/'checks/heads'
def verify_heads(prefix=False):
    guard()
    check(read(ID)['code'])
    c=cohort()
    state=read(STATE)
    if not prefix:must(state['status']=='complete','Incomplete fits')
    plans={r['name']:r for r in read(ID)['folds']}
    results=[]
    for name,o,t,i in jobs():
        if not all(completed(m,name) for m in HEADS):
            must(prefix,name)
            break
        a,b=(read(location(m,name).with_suffix('.json')) for m in HEADS)
        must(a['inputs']==b['inputs'] and a['inputs']['query']==plans[name]['query'] and
             a['inputs']['train']==plans[name]['train'] and a['ended']<=b['started'],'Identical classifier inputs')
        train=(c.study!=o)&(c.study!=i)
        query=c.study==(o if i==-1 else i)
        if t is not None:
            train&=c.label!=t
            if i!=-1:query&=c.label!=t
        tr=np.flatnonzero(train)
        q=np.flatnonzero(query)
        global_ids=np.asarray([k for k in range(6) if k!=t])
        must(len(q)>0 and len(tr)>0 and not (train&query).any() and
             set(c.study[tr]).isdisjoint(set(c.study[q])) and
             np.array_equal(np.unique(c.label[tr]),global_ids),'Split isolation')
        inputs=None
        for m in HEADS:
            p=location(m,name)
            z=bundle(p)
            rec=read(p.with_suffix('.json'))
            must(np.array_equal(z['train'],tr) and np.array_equal(z['query'],q) and
                 np.array_equal(z['classes'],global_ids),'Stored IDs')
            layout=tuple(digest(z[k]) for k in ('genes','mean','scale'))
            must(len(np.unique(z['genes']))==2000 and (z['scale']>0).all(),'Preprocessing')
            if inputs is None:
                inputs=layout
                x=c.transform(q,z['genes'])
                x-=z['mean']
                x/=z['scale']
                np.clip(x,-10,10,out=x)
                must(digest(x)==rec['inputs']['q'],'Query reconstruction')
            else:must(layout==inputs,'Preprocessing mismatch')
            if m=='mlp11':
                import torch
                net=head11(z,len(global_ids))
                with torch.inference_mode():
                    logits=torch.cat([net(b0) for b0 in torch.from_numpy(x).split(512)]).numpy()
                if t is not None:
                    a0,b0=normalize(z['reference_embedding']),normalize(z['embedding'])
                    v=rep.mahal_query((z['mahal_center'],z['mahal_precision']),z['embedding'])
                    must(np.max(np.abs(v-z['mahal_mlp']))<1e-8,'Mahalanobis reload')
            else:
                tree=aux_head(m,z)
                logits=tree.predict(x,raw_score=True,num_threads=4)
                if t is not None:
                    a0,b0=z['reference_pca'],z['query_pca']
                    projected=x@z['pca_components'].T-z['pca_mean'][None,:]@z['pca_components'].T
                    must(np.allclose(projected,b0,rtol=3e-5,atol=5e-5),'PCA reload')
            must(digest(logits)==digest(z['logits'])==rec['logits'],'Exact logits')
            discrepancy=0.
            if t is not None:
                view=VIEWS[m]
                must(a0.shape[0]==len(tr) and b0.shape[0]==len(q),'Distance rows')
                for row in (0,len(q)//2,len(q)-1):
                    distances=np.linalg.norm(a0.astype(float)-b0[row].astype(float),axis=1)
                    diff=abs(float(np.sort(distances)[49])-z[view][row])
                    discrepancy=max(discrepancy,diff)
                must(discrepancy<1e-8,'kNN reload')
                del a0,b0
            results.append(dict(job=name,outer=STUDIES[o],held=CLASSES[t] if t is not None else 'none',
                        fold='outer' if i==-1 else STUDIES[i],model=m,n_train=len(tr),n_query=len(q),
                        logits_exact=True,max_knn_abs=discrepancy,hash=sha(p),inputs=rec['inputs']['q']))
            del z
        if len(results)%10==0:print(now(),len(results),'reloads checked',info(),flush=True)
        del x
        gc.collect()
    if prefix:
        print('Pilot reloads passed',len(results))
        return
    df=pd.DataFrame(results)
    must(len(df)==200 and df.logits_exact.all() and (df.held=='none').sum()==8,'Job completion')
    table(DIR/'reloads.csv',df)
    store(DIR/'audit.json',dict(logits_identical=len(df),query_rows=int(df.n_query.sum()),
              knn_queries=192*3,max_knn_abs=df.max_knn_abs.max(),sha256=hashes(
              [CODE/'check_retrain.py',DIR/'reloads.csv',ID,T/'state.json'])))
    print('Verified',len(df),'heads, queries',df.n_query.sum(),'kNN max',df.max_knn_abs.max())

if __name__=='__main__':
    with single('reloads',1.2):verify_heads('--pilot' in sys.argv)
