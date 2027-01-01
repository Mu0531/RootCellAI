"""Evaluate a single preregistered contrast from aggregate metrics, without an estimator."""
from fractions import Fraction
import math

CANDIDATE='lightgbm:max_logit'
REFERENCE='mlp11:msp_b'

def ratio(v):
    if isinstance(v,(bool,str)) or not math.isfinite(v) or not 0<=v<=1:
        raise ValueError('Finite proportion required')
    return Fraction(str(v))

def average(values):
    values=list(values)
    if not values:raise ValueError('Empty mean')
    return sum(values,Fraction(0))/len(values)

def judge(rows,old,support):
    """One row per new study, eligible tissue and primary method.

    Rates are fractions, not percentages. No imputation and no autoselection.
    The caller must keep background and exploratory rows in separate tables.
    """
    studies=set(support)
    if len(studies)<2 or studies&set(old):raise ValueError('Study isolation')
    expected={(s,t,m) for s in studies for t in support[s] for m in [CANDIDATE,REFERENCE]}
    if any(len(set(tissues))!=len(tissues) or len(tissues)<4 or 'Endodermis' not in tissues
           for tissues in support.values()):raise ValueError('Incomplete roster')
    data={}
    for r in rows:
        key=r['study'],r['held'],r['method']
        if key not in expected or key in data:raise ValueError('Unexpected or duplicate primary row')
        a=ratio(r['matched_coverage'])
        if abs(a-Fraction(9,10))>Fraction(1,10**12):raise ValueError('Wrong matching target')
        u=ratio(r['matched_unknown_reject'])
        risk=ratio(r['matched_risk'])
        deployed=ratio(r['deployed_coverage'])
        for k in ('deployed_unknown_reject','deployed_risk'):ratio(r[k])
        gap=None
        if r['held']!='Endodermis':
            gap=abs(ratio(r['matched_endo'])-a)
            ratio(r['deployed_endo'])
        data[key]=(u,risk,gap,abs(deployed-Fraction(9,10)))
    if set(data)!=expected:raise ValueError('Incomplete primary table')
    def diff(s,t,i):
        return data[s,t,CANDIDATE][i]-data[s,t,REFERENCE][i]
    per_study={s:average(diff(s,t,0) for t in support[s]) for s in sorted(studies)}
    delta=average(per_study.values())
    positive=sum(v>0 for v in per_study.values())
    required=(3*len(studies)+3)//4
    risk=average(average(diff(s,t,1) for t in support[s]) for s in studies)
    tissues=set().union(*map(set,support.values()))-{'Endodermis'}
    gap=average(average(diff(s,t,2) for s in studies if t in support[s]) for t in tissues)
    by_study_gap=average(average(diff(s,t,2) for t in support[s] if t!='Endodermis') for s in studies)
    deploy=average(average(data[s,t,CANDIDATE][3] for t in support[s]) for s in studies)
    passed=[delta>=Fraction(1,10) and positive>=required,risk<=Fraction(1,100),
            gap<=Fraction(2,100),deploy<=Fraction(5,100)]
    return dict(K_new=len(studies),n_rotations=len(expected)//2,
                rejection_improvement_pp=float(100*delta),positive=positive,required=required,
                per_study_pp={s:float(100*v) for s,v in per_study.items()},
                risk_delta_pp=float(100*risk),gap_delta_pp=float(100*gap),
                secondary_study_equal_gap_pp=float(100*by_study_gap),
                locked_mad_pp=float(100*deploy),criteria=passed,confirmed=all(passed))
