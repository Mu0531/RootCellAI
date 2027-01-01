"""Download and verify exactly the nine pinned public archives."""
import argparse
import shutil
import tempfile
import urllib.request
from pathlib import Path

from .cohort import STUDIES, archive_path, sha
from .preprocess import require


def fetch(folder, verify_only=False):
    if not verify_only:
        folder.mkdir(parents=True, exist_ok=True)
    for spec in STUDIES:
        dest = archive_path(folder, spec)
        url = spec["url"]
        require(url == "https://biobigdata.nju.edu.cn/scplantdb/datasets/" + dest.name,
                "Unexpected source URL")
        if not dest.exists() and not verify_only:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp) / dest.name
                print("Downloading", url, flush=True)
                with urllib.request.urlopen(url, timeout=120) as resp, stage.open("xb") as f:
                    require(resp.geturl().startswith("https://"), "Unexpected redirect")
                    shutil.copyfileobj(resp, f, length=4 * 2**20)
                require(stage.stat().st_size == spec["bytes"] and sha(stage) == spec["sha256"],
                        "Archive checksum failed for " + dest.name)
                stage.rename(dest)
        else:
            require(dest.is_file() and dest.stat().st_size == spec["bytes"] and
                    sha(dest) == spec["sha256"], "Missing or changed archive " + dest.name)
        print("Verified", dest.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    fetch(args.data, args.verify_only)


if __name__ == "__main__":
    main()
