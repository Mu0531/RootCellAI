"""Validate real GEO count matrices. Local intermediates contain original IDs."""
import json
import os
from pathlib import Path
import numpy as np

import gate0
from src.data.counts import check_matrix, mtx_libraries, csv_libraries, h5_libraries
from src.data.inspect_inputs import hashes, require

CACHE = gate0.ROOT / "data/interim/counts"


def build():
    CACHE.mkdir(parents=True,exist_ok=True)
    intake = json.loads((gate0.OUT / "audit.json").read_text(encoding="utf-8"))
    require(intake["manifest_sha256"]==hashes(gate0.MANIFEST)[0], "run intake on the current manifest")
    ledger = {row["path"]:row for row in intake["files"]}
    libraries = {}
    for st in json.loads(gate0.MANIFEST.read_text(encoding="utf-8"))["studies"]:
        for item in st["files"]:
            if item["group"] != "counts":
                continue
            entry = ledger[item["path"]]
            src = gate0.readable_input(item)
            require(entry["status"]=="SCREENED" and hashes(src)[0]==entry["sha256"], "stale count receipt")
            readers = {"matrix_tar":mtx_libraries, "umi_csv":csv_libraries,
                       "h5_tar":lambda p:h5_libraries(p,CACHE)}
            for name, genes, cells, ptr, idx, data, more in readers[item["format"]](src):
                require(name not in libraries and Path(name).name==name, "unsafe or repeated library")
                stats = check_matrix(genes,cells,ptr,idx,data)
                print(name,stats,flush=True)
                dest = CACHE/(name+".npz")
                with gate0.adjacent_temp(dest) as tmp:
                    with tmp.open("wb") as f:
                        np.savez(f,genes=np.array(genes),cells=np.array(cells),p=ptr.astype("<i8"),
                                 i=idx.astype("<i4"),v=data.astype("<i4"))
                    os.replace(tmp,dest)
                libraries[name] = dict(study=st["study"], source_sha256=entry["sha256"],
                                       cache_sha256=hashes(dest)[0], **stats, **more)
    require(len(libraries)==10,"expected 5 MTX, 2 WT groups and 3 HDF5 libraries")
    gate0.save_json(gate0.OUT/"matrix_checks.json", libraries)


if __name__=="__main__":
    build()
