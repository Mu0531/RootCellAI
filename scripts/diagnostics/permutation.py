"""Three deterministic null queries with explicitly checked marginal distributions."""
from guard import require
import numpy as np
from representations import scale

KINDS=("joint","column","cell")
PSEED=20261227


def raw_block(c,rows,genes):
    require(np.all(np.diff(rows)>0) and np.unique(c.study[rows]).size==1,"Query order")
    out=np.empty((len(rows),len(genes)),dtype=np.int32)
    for idx,counts in c.blocks(rows):
        block=counts[:,genes].toarray()
        ix=np.searchsorted(rows,idx)
        out[ix]=block
        require(np.array_equal(out[ix],block),"Integer counts")
    require(out.min()>=0 and np.all(out.sum(1,dtype=np.int64)<=c.total[rows]),"UMI counts")
    return out


def hvg_fraction(c,rows,genes):
    fraction=np.empty(len(rows),float)
    for idx,counts in c.blocks(rows):
        subtotal=counts[:,genes].sum(axis=1,dtype=np.float64).A1
        fraction[np.searchsorted(rows,idx)]=subtotal/c.total[idx]
    require(np.isfinite(fraction).all() and np.all((fraction>=0)&(fraction<=1)),"UMI fraction")
    return fraction


def cp10k(raw,total):
    out=raw.astype(np.float32)
    out*=np.float32(10000)/total[:,None].astype(np.float32)
    np.log1p(out,out=out)
    return out


def coupled_swaps(raw,rng,passes=8):
    """Switch equal-count opposite corners in disjoint cell pairs, preserving both margins."""
    y=raw.copy()
    switches=0
    for _ in range(passes):
        perm=rng.permutation(len(y))
        for i,j in perm[:len(y)//2*2].reshape(-1,2):
            a,b=y[i],y[j]
            left=np.flatnonzero((a>0)&(b==0))
            right=np.flatnonzero((a==0)&(b>0))
            if not (left.size and right.size):
                continue
            va,vb=a[left],b[right]
            for v in np.intersect1d(va,vb):
                ix=left[va==v]
                jx=right[vb==v]
                n=min(len(ix),len(jx))
                if len(ix)>n:
                    ix=rng.choice(ix,n,replace=False)
                if len(jx)>n:
                    jx=rng.choice(jx,n,replace=False)
                a[ix],b[ix]=0,v
                a[jx],b[jx]=v,0
                switches+=n
    return y,switches


def same_margin(a,b,axis):
    x,y=(a,b) if axis==1 else (a.T,b.T)
    for k in range(0,len(x),128):
        if not np.array_equal(np.sort(x[k:k+128],axis=1),np.sort(y[k:k+128],axis=1)):
            return False
    return True


def offdiag(x,cols):
    z=x[:,cols].astype(float)
    z-=z.mean(0)
    norm=np.linalg.norm(z,axis=0)
    z/=np.where(norm>0,norm,1)
    return (z.T@z)[np.triu_indices(len(cols),1)]


def generate(c,rows,saved,o,t):
    """Yield one synthetic matrix at a time. Only known cells from a single study are used."""
    require((c.study[rows]==o).all() and (c.label[rows]!=t).all(),"Positive query scope")
    raw=raw_block(c,rows,saved["genes"])
    total=c.total[rows]
    baseline=cp10k(raw,total)
    cols=np.random.default_rng([PSEED,o,t,99]).choice(raw.shape[1],min(128,raw.shape[1]),replace=False)
    r=offdiag(baseline,cols)
    rms=lambda v:float(np.sqrt(np.mean(v*v)))
    for number,kind in enumerate(KINDS):
        rng=np.random.default_rng([PSEED,o,t,number])
        switches=0
        if kind=="column":
            y=rng.permuted(baseline,axis=0)
            row_equal=same_margin(baseline,y,1)
            col_equal=same_margin(baseline,y,0)
            require(col_equal,"Column shuffle failed")
            unit="log1p_cp10k"
        else:
            if kind=="joint":
                scrambled,switches=coupled_swaps(raw,rng)
                require(switches>0,"No admissible exchanges")
            else:
                scrambled=rng.permuted(raw,axis=1)
            row_equal=same_margin(raw,scrambled,1)
            col_equal=same_margin(raw,scrambled,0)
            require(row_equal and (kind=="cell" or col_equal),"Raw margin mismatch")
            y=cp10k(scrambled,total)
            unit="raw_hvg_counts"
            del scrambled
        corr=offdiag(y,cols)
        changed=int(np.count_nonzero(y!=baseline))
        require(changed>0,"Unchanged control")
        record=dict(kind=kind,fold=o,tissue=t,seed=[PSEED,o,t,number],n=len(rows),unit=unit,
            cells_equal=row_equal,genes_equal=col_equal,switches=switches,
            changed_fraction=changed/y.size,changed_cells=int(np.any(y!=baseline,axis=1).sum()),
            original_rms=rms(r),permuted_rms=rms(corr),rms_difference=rms(r-corr))
        yield kind,scale(y,saved),record
        del y
