"""Local post hoc marker tabulation using the archived diagnostic LightGBM assignments."""
from pathlib import Path
import csv
import hashlib
import numpy as np

import argparse

PUBLIC = Path(__file__).resolve().parents[1]
MARKERS = ["AT3G61930", "AT2G04025", "AT1G78520", "AT1G33280", "AT1G79580"]
LABELS = ["Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele"]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def calculate(root):
    catalog = {r["h5ad_id"]: int(r["agi_col0"]) for r in rows(root/"configs/agi_features.csv")}
    genes = np.array([catalog[m] for m in MARKERS])
    cells = rows(root/"data/processed/closed.csv")
    conf = rows(PUBLIC/"results/neural_models/classification/confusion.csv")
    for i, study in enumerate(("SRP171040", "SRP173393")):
        with np.load(root/f"artifacts/controls/out{i}-full-lightgbm.npz", allow_pickle=False) as saved:
            ids = saved["query"]
            pred = saved["logits"].argmax(axis=1)
            assert np.array_equal(ids, [j for j,r in enumerate(cells) if r["study"] == study])
        labels = np.array([LABELS.index(cells[j]["canonical_label"]) for j in ids])
        for j,t in enumerate(LABELS):
            r, = [r for r in conf if (r["model"],r["study"],r["design"],r["label"]) == ("lgbm",study,"LODO",t)]
            assert np.array_equal(np.bincount(pred[labels==j], minlength=6),[int(r[v]) for v in LABELS])
        store = np.memmap(root/f"data/processed/{study}.bin", dtype="<i4", mode="r").reshape(-1,2)
        for label, call in [(0,4),(0,0),(4,0),(4,4)]:
            use = ids[(labels==label)&(pred==call)]
            if not len(use):
                continue
            found = np.zeros(len(genes), np.int64)
            for k in use:
                r = cells[k]
                start = int(r["start"])
                v = store[start:start+int(r["agi_n"])]
                assert np.all(v[:,1]>0) and v[:,1].sum()==int(r["agi_umi"])
                idx = np.searchsorted(v[:,0], genes)
                found += (idx<len(v)) & (v[np.minimum(idx,len(v)-1),0]==genes)
            yield [study,LABELS[label],LABELS[call],len(use),*found]
        del store


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count detected loci by reference and predicted root cap class.")
    parser.add_argument("--work", type=Path, required=True, help="Local four-study analysis directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = list(calculate(args.work))
    path = args.out/"marker_detection.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["study","reference","prediction","n",*MARKERS])
        w.writerows(result)
    (path.parent/"SHA256SUMS").write_bytes((hashlib.sha256(path.read_bytes()).hexdigest()+"  "+path.name+"\n").encode())
    print(path.read_text(encoding="utf8"))
