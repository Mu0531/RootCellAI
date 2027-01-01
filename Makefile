# Run from the repository root. Override PYTHON to select a Python 3.12 interpreter.
PYTHON ?= python
RUN := $(PYTHON) -B

.PHONY: help verify scores splits test data figs report tables

help:
	@echo "make verify   Verify the published results offline with Python 3.12"
	@echo "make scores   Recalculate the four criteria for 21 scores"
	@echo "make splits   Check the 277 splits and the rules for ties"
	@echo "make test     Run the synthetic tests"
	@echo "make data     Check the study manifests without downloading counts"
	@echo "make figs     Rebuild 4 main and 10 supplemental figures in three formats"
	@echo "make report   Rebuild the text, PDF and output checksums with Tectonic"
	@echo "make tables   Export the 24 tables and the table index"
	@echo "See ANALYSIS.md for dependencies and commands that replace files."

verify:
	$(RUN) scripts/check_release.py

scores:
	$(RUN) scripts/score_audit.py

splits:
	$(RUN) scripts/verify_benchmark.py

test:
	$(RUN) -m pytest tests -q -ra -p no:cacheprovider

data:
	$(RUN) -c "from pathlib import Path; from json import loads; studies=loads(Path('rootcell-annotate/src/rootcell_annotate/settings/studies.json').read_text(encoding='utf8')); assert len(studies)==9 and sum(len(s['libraries']) for s in studies)==40; print('9 studies, 40 libraries. See DATA.md for accessions.')"

figs:
	$(RUN) scripts/make_figures.py

report:
	$(RUN) scripts/build_report.py

tables:
	$(RUN) scripts/export_tables.py
