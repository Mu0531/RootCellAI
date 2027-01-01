"""Run a technical check on a newly generated synthetic matrix."""
import argparse
import gzip
import tempfile
from pathlib import Path

import numpy as np

from .cli import annotate
from .cohort import CATALOG
from .preprocess import require


def example(folder):
    folder.mkdir()
    rng = np.random.default_rng(1946)
    depths = [1700, 2100, 950, 1000, 1500, 2000, 1300, 1700, 1850, 450, 120, 0]
    entries = []
    for j, depth in enumerate(depths, 1):
        for k in np.sort(rng.choice(len(CATALOG), size=depth, replace=False)):
            entries.append(f"{k+1} {j} {rng.geometric(.65)}\n")

    def write(name, body):
        (folder / (name + ".gz")).write_bytes(gzip.compress(body.encode("ascii"), mtime=0))

    write("matrix.mtx", "%%MatrixMarket matrix coordinate integer general\n% Synthetic technical example\n"
          f"{len(CATALOG)} {len(depths)} {len(entries)}\n" + "".join(entries))
    write("barcodes.tsv", "".join(f"SIM-{j:03d}\n" for j in range(1, len(depths)+1)))
    write("features.tsv", "".join(f"{g}\t{g}\tGene Expression\n" for g in CATALOG))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        example(folder / "input")
        qc = annotate(folder / "input", folder / "out", model_dir=args.model)
        require(qc["cells"] == 12 and qc["reasons"] == dict(accepted=4, below_threshold=6,
                low_detected_genes=1, no_mapped_umi=1), "Unexpected synthetic check totals")
        print("Synthetic check passed", qc["reasons"])


if __name__ == "__main__":
    main()
