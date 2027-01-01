"""Matrix availability is separate from per-cell tissue annotation."""
from labels import *
from itertools import combinations
from collections import Counter

def author_matrices(x):
    libs=libraries()
    old=reader(LEGACY/'configs/library_map.csv').set_index('geo_sample')
    records=[]
    def register(gsm,name,source,barcode):
        lib=libs[gsm]
        must(lib.SRX==old.loc[gsm,'experiment'] and lib.study==old.loc[gsm,'study'],gsm)
        records.append(dict(study=lib.study,GSM=gsm,SRX=lib.SRX,library=lib.physical_library,
                            matrix=name,source_barcode=source,barcode=barcode,stable_id=stable(lib,barcode)))
    paths={old.loc[gsm,'source_matrix_library']+'/filtered_gene_bc_matrices/TAIR10/barcodes.tsv':gsm
           for gsm in libs if gsm.startswith('GSM349')}
    with tarfile.open(GEO/'GSE123013_RAW_matrices.tar.gz','r|gz') as tar:
        for member in tar:
            if member.name in paths:
                for b in tar.extractfile(member).read().decode().splitlines():
                    register(paths[member.name],member.name,b,b)
    with gzip.open(GEO/'GSE123818_Root_single_cell_wt_datamatrix.csv.gz','rt') as f:
        head=next(csv.reader(f))
        for b in head[1:]:
            seq,gem=b.split('-')
            gsm={'1':'GSM3511858','2':'GSM3511859'}[gem]
            must(old.loc[gsm,'barcode_rule']=='gem'+gem+'_to_local1','GEM rule')
            register(gsm,'GSE123818_WT',b,seq+'-1')
    with tarfile.open(GEO/'GSE141730_RAW.tar') as tar:
        for name in tar.getnames():
            gsm,bdr=name.split('_')[:2]
            must(libs[gsm].physical_library==bdr,'Biological replicate')
            with h5py.File(io.BytesIO(tar.extractfile(name).read()),'r') as h:
                groups=[v for v in h if 'barcodes' in h[v]]
                must(len(groups)==1,'One matrix per GEM')
                for b in h[groups[0]]['barcodes'].asstr()[:]:
                    register(gsm,name,b,b)
    ref=pd.DataFrame(records)
    must(ref.stable_id.is_unique and len(ref[ref.study=='SRP171040'])==7522,'Unique GEO keys')
    must(set(ref.GSM)=={k for k in libs if k.startswith('GSM')},'Library coverage')
    table(DEST/'author_matrix_keys.csv',ref)
    g=x[x.study.isin(set(ref.study))].copy()
    g['in_author_matrix']=g.stable_id.isin(ref.stable_id)
    g['present_elsewhere_only']=~g.in_author_matrix & g[['study','barcode']].apply(
        tuple,axis=1).isin(set(zip(ref.study,ref.barcode)))
    table(DEST/'author_matrix_coverage.csv',coverage_bias(g,'AuthorMatrix',g.in_author_matrix))
    table(DEST/'author_matrix_hit.csv',g[['study','stable_id','in_author_matrix','present_elsewhere_only']])
    sizes=[]
    for key,group in g.groupby(['study','SRX','library']):
        u=ref[(ref.study==key[0])&(ref.SRX==key[1])&(ref.library==key[2])]
        sizes.append(dict(study=key[0],srx=key[1],library=key[2],matrix=len(u),target=len(group),
                    matched=int(group.in_author_matrix.sum()),matrix_retention=group.in_author_matrix.sum()/len(u),
                    cohort_retention=group.in_author_matrix.mean(),other_only=group.present_elsewhere_only.sum()))
    table(DEST/'author_matrix_libraries.csv',pd.DataFrame(sizes))
    ryu=g[g.study=='SRP171040']
    summary=[]
    for scope,part in [('entire',ryu),('CB_overlap',ryu[ryu.CellBlaster!=''])]:
        for lib,rows in [('all',part),*part.groupby('library')]:
            l=rows[rows.scPlantDB=='LRC']
            hit=l[l.in_author_matrix]
            miss=l[~l.in_author_matrix]
            for col in (['agi_umi','raw_total'] if scope=='CB_overlap' else ['agi_umi']):
                minby=rows[rows.in_author_matrix].groupby('library')[col].min()
                summary.append(dict(study='SRP171040',scope=scope,library=lib,unit=col,n=len(l),
                       matched=len(hit),missed=len(miss),retention=len(hit)/len(l),
                       median_retained=hit[col].median(),median_missed=miss[col].median(),
                       missed_below_library_match_min=int((miss[col]<miss.library.map(minby)).sum()),
                       elsewhere_only=miss.present_elsewhere_only.sum()))
    tab=pd.DataFrame(summary)
    z=tab[(tab.library=='all')&(tab.scope=='CB_overlap')&(tab.unit=='raw_total')].iloc[0]
    must(z.n==1140 and z.matched==4 and z.median_missed==2627.5 and z.missed_below_library_match_min==1135,
         'Historical low-UMI control')
    table(DEST/'ryu_lrc.csv',tab)
    print(tab[tab.library=='all'].to_string(index=False))
    print(pd.DataFrame(sizes).to_string(index=False))

def agreement(a,b):
    """Return agreement, kappa and both marginals on a shared support."""
    lab=sorted(set(a)|set(b))
    j={x:i for i,x in enumerate(lab)}
    n=len(a)
    ma=np.array([j[z] for z in a],dtype=int)
    mb=np.array([j[z] for z in b],dtype=int)
    m=len(lab)
    mat=np.bincount(m*ma+mb,minlength=m*m).reshape(m,m)
    hits=int(np.trace(mat))
    expected=int(mat.sum(0)@mat.sum(1))
    kap=(hits*n-expected)/(n*n-expected) if n*n!=expected else np.nan
    return hits/n,kap,lab,mat

def compare(x,sources,dest):
    stats=[]
    counts=[]
    per=[]
    support=[]
    for s,g in [('all',x),*x.groupby('study')]:
        for a,b in combinations(sources,2):
            both=(g[a]!='')&(g[b]!='')
            six=g[a].isin(CLASSES)&g[b].isin(CLASSES)
            support.append(dict(study=s,left=a,right=b,population=len(g),left_n=(g[a]!='').sum(),
                  right_n=(g[b]!='').sum(),both_n=both.sum(),six_both_n=six.sum()))
            for view,mask in [('extended',both),('six',six),('cap_pair',g[a].isin(['Columella','LRC'])&
                                g[b].isin(['Columella','LRC'])),('closed_six',six&(g.population=='closed')),
                                ('outside_extended',both&(g.population=='outside_closed_set'))]:
                if not mask.any():continue
                u=g.loc[mask,a].to_numpy()
                v=g.loc[mask,b].to_numpy()
                head=dict(study=s,left=a,right=b,scope=view)
                acc,k,lab,mat=agreement(u,v)
                c_to_l=int(np.sum((u=='Columella')&(v=='LRC')))
                l_to_c=int(np.sum((u=='LRC')&(v=='Columella')))
                pc=int(np.sum(u=='Columella'))
                pl=int(np.sum(u=='LRC'))
                compat=(u==v)|((u=='Root cap')&np.isin(v,['Columella','LRC']))|(
                               (v=='Root cap')&np.isin(u,['Columella','LRC']))
                stats.append(dict(**head,n=len(u),agree_n=int(np.trace(mat)),agreement=acc,kappa=k,
                       parent_compatible=compat.mean(),left_col=pc,left_lrc=pl,col_to_lrc_n=c_to_l,
                       lrc_to_col_n=l_to_c,col_to_lrc=c_to_l/pc if pc else np.nan,
                       lrc_to_col=l_to_c/pl if pl else np.nan))
                for i,tissue in enumerate(lab):
                    n=int(mat[i].sum())
                    n2=int(mat[:,i].sum())
                    per.append(dict(**head,tissue=tissue,left_n=n,right_n=n2,agree=mat[i,i],
                              conditional_left=mat[i,i]/n if n else np.nan,conditional_right=mat[i,i]/n2 if n2 else np.nan))
                    for j,t2 in enumerate(lab):
                        counts.append(dict(**head,left_label=tissue,right_label=t2,count=mat[i,j]))
    for k,frame in [('agreement',stats),('matrix',counts),('by_class',per),('pair_support',support)]:
        table(dest/(k+'.csv'),pd.DataFrame(frame))
    print(pd.DataFrame(stats).query("study=='all' and scope in ['extended','six']")[[
         'left','right','scope','n','agreement','kappa','col_to_lrc','lrc_to_col']].to_string(index=False))

def raw(x):
    rows=[]
    cm=[]
    for s,g in [('all',x),*x.groupby('study')]:
        a=g[g.CellBlaster!='']
        for label,ok in [('both',np.ones(len(a),bool)),('closed',a.population=='closed'),
                         ('outside',a.population=='outside_closed_set')]:
            u=a[ok]
            if not len(u):continue
            for name,val in [('literal',u.Celltype),('synonyms',u.Celltype.replace(RENAME)),
                             ('synonyms_parent',u.Celltype.replace(RENAME).replace({'Non-hair':'Epidermis'}))]:
                v,k,lab,mat=agreement(val,u.CBraw)
                rows.append(dict(study=s,scope=label,resolution=name,n=len(u),agreement=v,kappa=k))
                for i,t in enumerate(lab):
                    for j,b in enumerate(lab):
                        if mat[i,j]:
                            cm.append(dict(study=s,scope=label,resolution=name,obs=t,cellblaster=b,n=mat[i,j]))
    table(DEST/'cb_raw_agreement.csv',pd.DataFrame(rows))
    table(DEST/'cb_raw_matrix.csv',pd.DataFrame(cm))

def preliminary():
    x=reader(DEST/'base_cells.csv')
    x['raw_total']=pd.to_numeric(x.raw_total,errors='coerce')
    author_matrices(x)
    raw(x)
    b=reader(DEST/'bulk/cells.csv')
    x=x.merge(b[['stable_id','bulk','rho','margin']],on='stable_id',how='left',validate='1:1')
    x['bulk']=x.bulk.fillna('')
    must((x.bulk!='').sum()==53295 and (x.loc[x.population=='closed','bulk']!='').all(),'Bulk scope')
    compare(x,['scPlantDB','CellBlaster','bulk'],DEST/'preliminary')
    cap=x[x.scPlantDB=='Root cap']
    table(DEST/'root_cap.csv',cap.groupby(['study','SRX','bulk']).agg(n=('stable_id','size'),
        median_umi=('agi_umi','median'),median_rho=('rho','median'),median_margin=('margin','median')).reset_index())
    table(DEST/'core_cells.csv',x)

if __name__=='__main__':
    with single('matrix_keys',.8):preliminary()
