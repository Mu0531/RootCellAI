"""Write or verify the 24 report tables in citation order."""
import argparse
import csv
import io
from pathlib import Path

import build_report as report


def payload():
    ctx = report.load_context()
    tables = report.article_tables(ctx, report.build_report_data(ctx), report.exploratory_report.build())
    keys = tuple(map(str, range(1, 5))) + report.SUPPLEMENT_TABLE_KEYS
    if set(tables) != set(keys):
        raise ValueError("Table inventory changed")
    index = ["# Main and supplemental tables", "", "Cells retain the units and precision of the [analysis report](../report/RootCellAI_Report.md). See its notes for denominators and definitions.", ""]
    for key in keys:
        t = tables[key]
        name = "Table_" + key + ".csv"
        index.append(f"- [Table {key}]({name}) {t.title}")
        f = io.StringIO(newline="")
        writer = csv.writer(f, lineterminator="\n")
        # The short print headers in Table S10 name two permutation controls.
        labels = {"Gene": "Within-gene shuffle", "Cell": "Within-cell shuffle"} if key == "S10" else {}
        writer.writerow([labels.get(c, c) for c in t.headers])
        for row in t.rows:
            if len(row) != len(t.headers):
                raise ValueError(f"Unexpected width in table {key}")
            writer.writerow(row)
        yield name, f.getvalue().encode()
    yield "README.md", ("\n".join(index) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "tables"
    folder.mkdir(exist_ok=True)
    files = dict(payload())
    for name, data in files.items():
        path = folder / name
        if args.check:
            if path.read_bytes() != data:
                raise ValueError(name)
        else:
            path.write_bytes(data)
    if set(files) != {f.name for f in folder.iterdir()}:
        raise ValueError("Unexpected file in table directory")
    print("Verified four main and twenty supplemental tables")


if __name__ == "__main__":
    main()
