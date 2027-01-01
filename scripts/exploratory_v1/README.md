# Post-unblinding exploratory analyses

## Offline reproduction from aggregates

Run the following from the repository root with Python 3.12. The report also needs Tectonic and the same cached TeX bundle as the main manuscript.

```sh
python -B scripts/verify_exploratory.py
python -B scripts/build_report.py
```

These commands do not call the training, download or timestamp utilities in this directory. The verifier checks the aggregate manifest and both provenance maps. It executes the frozen decision function on the exact primary rows, checks the matched and deployment summaries against every rotation, reconstructs both closed-set means and recalculates the eight effects for the full, individual and omitted-study views. The reverse path is cross-checked against the archived MLP max-logit rotations. Interval endpoints are read from the paired bootstrap summary. The private draws and original cell predictions are unavailable for regenerating the endpoints from these tables.

## What the files represent

- [Aggregate provenance](../../results/exploratory_v1/source_map.csv) records the original and distributed SHA-256 digests. The CSVs retain the original numeric strings and row order. Text, analysis identifiers and access notes are in English. The environment and compute files contain selected fields. Method settings come from the frozen design and analysis scripts. The timestamp metadata describes the original receipt. The signed package contains non-English material and is excluded. None of these edited files inherits its timestamp.
- [Source provenance](source_map.csv) lists every original workflow script, its two digests and the changes for distribution. Relative paths describe a project layout. The original evaluation code and all original input and output files remain separate from these copies.
- The new analyses were planned after unblinding. They have no role in the frozen decision. Rates are fractions except where a column names percentage points. The primary absolute Endodermis gap averages studies within held-out tissue and then tissues. Endodermis acceptance in the open summary is study-weighted. A simple rotation mean instead uses the nonempty values in the rotation table.
- SingleR and its secondary score share native pruning. There is no deployment threshold for the capped tree. The three pretrained models were audited for study overlap only. The two access and overlap tables preserve uncertainty and the conflict over Shulse.

## Original workflow source

The 24 source files document the original Windows analysis. They are not a standalone training distribution. Full replay requires the [formal expansion source](../expansion_v1_formal/fit.py), admitted counts and masks, the original formal outputs, held-out scores, runtime libraries, dependency locks, local evidence files and fresh control records. The large intermediates and host records remain local. Do not point a replay at an archived delivery.

| Stage | Source files |
| --- | --- |
| Positive controls, scoring, resampling | evaluator.py, bootstrap.py |
| Panel checks, pilots, resource settings | inputs.py, precheck.py, pilot.py, monitor.py, lock_config.py |
| Reference and query processing | run_R.R, run_ct.py, capped_tree.py |
| Runtime inventory and R setup | environment.py, environment.R, inspect.R, r_sources.py, r_install.py |
| Study and evidence audit | audit.py, evidence_tables.py, sources.py, probe.py |
| Timestamp, scheduling, checks and output | stamp.py, check_exploratory.ps1, queue_local.py, qa.py, finalize.py |

The replay sources resolve OpenSSL on PATH and allow ROOTCELL_RSCRIPT and ROOTCELL_CT_PYTHON overrides. The monitor reads a separate replay delivery. Online utilities require the ROOTCELL_ALLOW_NETWORK opt-in. They are unnecessary for local aggregate verification. Timestamping a modified evaluator would create a different record.
