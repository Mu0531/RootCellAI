# RootCellAI Command Entrypoint
#
# All default targets operate strictly on published aggregate CSV summaries
# under results/ and deterministic figure deliverables under figures/.

PYTHON ?= python
PYFLAGS := -B

.PHONY: help data test figs report verify

help:
	@echo "RootCellAI targets:"
	@echo "  make verify   Run standard-library release integrity, link, number, hygiene, and prereg checks"
	@echo "  make report   Rebuild report/RootCellAI_Report.{md,tex,pdf} from published CSV summaries"
	@echo "  make figs     Regenerate all 10 figure sets (30 files: fig1..fig8, figS1 & figS2) from CSVs"
	@echo "  make data     Verify public sample metadata and print data acquisition guide"
	@echo "  make test     Run synthetic unit/negative-control suite (requires ALLOW_SYNTHETIC_PYTEST=1)"

data:
	@echo "Checking public sample metadata (see DATA.md for scPlantDB download instructions)..."
	$(PYTHON) $(PYFLAGS) -c "from pathlib import Path; assert Path('data/metadata/samples.csv').exists() and Path('preregistration/samples_prereg_k9.csv').exists(); print('Public sample metadata present. Raw H5AD matrices are not redistributed; see DATA.md.')"

test:
	@if [ "$${ALLOW_SYNTHETIC_PYTEST:-0}" != "1" ]; then \
		echo "[Guard] Set ALLOW_SYNTHETIC_PYTEST=1 to run synthetic pytest suites:"; \
		echo "  ALLOW_SYNTHETIC_PYTEST=1 make test"; \
	else \
		PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $(PYFLAGS) -m pytest tests -v -ra -p no:cacheprovider; \
	fi

figs:
	$(PYTHON) $(PYFLAGS) scripts/make_figures.py

report:
	$(PYTHON) $(PYFLAGS) scripts/build_report.py

verify:
	$(PYTHON) $(PYFLAGS) scripts/check_release.py
