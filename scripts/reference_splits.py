"""Deterministic stratification with exact row and column margins. No model input."""
import hashlib
import itertools
from functools import lru_cache

import numpy as np
import pandas as pd

# Adapted from RootCellAI v1.2.1, src/data/partitions.py (MIT).
def check(condition, message):
    if not condition:
        raise ValueError(message)


SEED = 20261222
CLASSES = ["Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele"]
STUDIES = ["SRP171040", "SRP173393", "SRP182008", "SRP235541"]


def rank(*fields):
    return hashlib.sha256("|".join(map(str, (SEED, *fields))).encode("utf-8")).digest()


def apportion(sizes, capacities, keys, design):
    """Round proportional quotas to floor or ceiling with exact fold sizes.

    Use integer remainders to prioritize choices. Backtrack if a local choice
    would leave an infeasible margin for later strata.
    """
    n = sum(sizes)
    check(n == sum(capacities) and min(sizes) > 0 and min(capacities) > 0,
          f"{design}: inconsistent margins")
    floor, rem = np.divmod(np.outer(sizes, capacities), n)
    extra = np.asarray(sizes) - floor.sum(axis=1)
    choices = []
    for i, k in enumerate(extra):
        valid = np.flatnonzero(rem[i])
        options = itertools.combinations(valid, int(k))
        choices.append(sorted(options, key=lambda js: (
            -sum(rem[i,j] for j in js), rank(design, keys[i], *js))))

    @lru_cache(None)
    def search(i, left):
        if i == len(sizes):
            return () if not any(left) else None
        for js in choices[i]:
            if all(left[j] for j in js):
                remain = tuple(v - int(j in js) for j, v in enumerate(left))
                if max(remain) > len(sizes)-i-1:
                    continue
                tail = search(i+1, remain)
                if tail is not None:
                    return (js,) + tail
        return None

    rounded = search(0, tuple(np.asarray(capacities) - floor.sum(axis=0)))
    check(rounded is not None, f"{design}: no feasible integer margins {capacities}")
    for i, js in enumerate(rounded):
        floor[i,list(js)] += 1
    check(np.array_equal(floor.sum(axis=0), capacities) and np.array_equal(floor.sum(axis=1), sizes),
          f"{design}: allocation mismatch")
    return floor


def assign(pool, capacities, design):
    check(pool.index.is_unique, f"{design}: repeated ID")
    groups = [sorted(g.index, key=lambda key: (rank(design,key), key))
              for _,g in pool.groupby(["study","canonical_label"], sort=True)]
    counts = apportion(list(map(len,groups)), list(capacities.values()), [g[0] for g in groups], design)
    parts = {}
    for ids, row in zip(groups, counts):
        start = 0
        for fold, k in zip(capacities,row):
            parts.update(dict.fromkeys(ids[start:start+k],fold))
            start += k
    labels = pd.Series(parts).reindex(pool.index)
    check(labels.value_counts().to_dict() == capacities, f"{design}: incomplete assignment")
    return labels


def study_support(cells):
    counts = pd.crosstab(cells.study,cells.canonical_label).reindex(index=STUDIES,columns=CLASSES,fill_value=0)
    check((counts.gt(0).sum()>=3).all(), f"Class in fewer than three studies: {counts}")
    for s,r in counts.iterrows():
        check(r.Endodermis>=50 and r.sum()-r.Endodermis>=1, f"{s}: study support {r.to_dict()}")
    return counts


def build(cells):
    counts = study_support(cells)
    check(cells.index.is_unique and counts.to_numpy().sum()==len(cells),"Invalid closed cohort")
    cells = cells.sort_index()
    outer = pd.DataFrame({"study":cells.study})
    folds, composition, distributions, inner = [], [], [], []
    q,r = divmod(len(cells),5)
    outer["random_fold"] = assign(cells,{j:q+int(j<=r) for j in range(1,6)},"random")
    outer["lodo_holdout"] = cells.study

    def record(pool, design, held, fold, mask, expected):
        tr, va = pool[~mask], pool[mask]
        context = dict(design=design,outer=held,fold=fold)
        check(set(tr.study)==expected and len(va)>0, f"Study support failed {context}")
        row = dict(**context,train_n=len(tr),validation_n=len(va))
        for role,part in [("train",tr),("validation",va)]:
            table = pd.crosstab(part.study,part.canonical_label).reindex(columns=CLASSES,fill_value=0)
            values = table.sum()
            if role=="train":
                check(values.min()>=10, f"Training support failed {context}: {values.to_dict()}")
            row.update({role+"_"+name:int(values[name]) for name in CLASSES})
            for s,v in table.iterrows():
                composition.append(dict(**context,role=role,study=s,**v.to_dict()))
        folds.append(row)

    for j in range(1,6):
        record(cells,"random","all",j,outer.random_fold==j,set(STUDIES))
    for held in STUDIES:
        pool = cells[cells.study!=held]
        members = [s for s in STUDIES if s!=held]
        record(cells,"LODO",held,held,cells.study==held,set(members))
        caps = {s:int(counts.loc[s].sum()) for s in members}
        a = assign(pool,caps,"A_"+held)
        b = pool.study
        inner.append(pd.DataFrame({"outer":held,"stable_id":pool.index,
                                   "A":a,"B":b},index=pool.index))
        for s in members:
            check((a==s).sum()==(b==s).sum()==caps[s], f"{held}/{s}: capacity mismatch")
            record(pool,"A",held,s,a==s,set(members))
            record(pool,"B",held,s,b==s,set(members)-{s})
        pair = pd.DataFrame({"study":b,"A_train_n":len(pool)-a.map(caps),
                             "B_train_n":len(pool)-b.map(caps)})
        distributions.append(pair.value_counts(sort=False).rename("cells").reset_index().assign(outer=held))
    inside = pd.concat(inner,ignore_index=True)
    check(len(folds)==33 and len(inside)==3*len(cells) and
          not inside.duplicated(["outer","stable_id"]).any(),"Incomplete fold coverage")
    return (outer.rename_axis("stable_id").reset_index(),inside,pd.DataFrame(folds),
            pd.DataFrame(composition),pd.concat(distributions,ignore_index=True))
