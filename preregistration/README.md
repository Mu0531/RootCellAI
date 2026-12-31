# RootCellAI v2 Expansion Preregistration Package (v1.0)

Start with the formal preregistered protocol: [`PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md).

As of this v1.0 public release (29 December 2026), **zero outer fits, zero calibration policies, zero query inferences, and zero evaluation metrics have been executed on the five expansion studies (`S_new`)**. This self-verifying package locks the population, exact arithmetic decision rules, raw score conventions, storage/retention schemas, and the Target-Host Bitwise Parity Gate prior to formal `K = 9` queue execution.

## Contents (15 files)

- **Protocol & metadata**
  - [`PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) — Formal v1.0 preregistered study expansion protocol (`K = 9`, `261,139` six-class cells; `S_new` `5` studies, `31` libraries, `208,755` six-class cells, `28` primary rotations, `23` Endodermis-applicable rotations), including the deterministic workstation host clause and mandatory Target-Host Bitwise Parity Gate.
  - [`samples_prereg.csv`](samples_prereg.csv) — Public accession and condition register for the 31 newly admitted wild-type libraries (`100` SRR runs).
  - [`samples_prereg_k9.csv`](samples_prereg_k9.csv) — Complete 40-library public register across `S_old` (`4` studies) and `S_new` (`5` studies).
  - [`support_k9.csv`](support_k9.csv) — Locked six-class cell denominators across all nine studies.
  - [`scplantdb_ontology.csv`](scplantdb_ontology.csv) — Locked mapping from scPlantDB `obs/Celltype` labels to the six canonical root tissues and excluded non-six labels.
  - [`population.json`](population.json) — Cryptographic SHA-256 commitments to the private ordered cell roster, overlap audit, structural-zero mask, and sensitivity masks.
- **Executable decision & storage contracts**
  - [`decision.py`](decision.py) — Fail-closed exact rational arithmetic evaluator for the four simultaneous `S_new` confirmatory criteria and prespecified descriptive reweightings (`K_cluster = 4`, 10x-only).
  - [`score_lock.py`](score_lock.py) — Immutable `-max(raw_logits)` score function and arbitrary-precision LCM integer-mass tie-inclusive 90% inner threshold selector.
  - [`test_decision.py`](test_decision.py) — Synthetic arithmetic unit tests (`12` tests using invented rates only; zero expression matrices or fitted models).
  - [`storage_contract_v1.json`](storage_contract_v1.json) — Compact NPZ array inventory, deterministic host/device specification (`cuda:0` IEEE-754 deterministic or deterministic CPU for `MLP 11`, CPU thread lock over `{4, 8, 12, 16}`), unlabeled integer sparse cache rules, and target-host gate requirements.
  - [`retention.json`](retention.json) — Replay-verified compaction rules and permanent array retention invariants.
  - [`bitwise_receipt.json`](bitwise_receipt.json) — Stage 0B blinded `Ryu <-> Denyer` (`Cortex` inner holdout) two-process parity receipt (`53/53` permanent arrays byte-identical, zero query labels decoded).
- **Integrity & license**
  - [`SHA256SUMS`](SHA256SUMS) — SHA-256 checksums for all 14 companion files in this package.
  - [`LICENSE`](LICENSE) — MIT License for code and protocol documentation.

## Self-Verification

1. Verify file integrity (before any newline conversion):
   ```sh
   sha256sum -c SHA256SUMS
   ```
2. Run the synthetic decision and tie-lock unit tests (Python 3.12 standard library only):
   ```sh
   python -B -m unittest test_decision -v
   ```

No raw count matrices, per-cell barcodes, cell-level annotations, or trained model weights are included in this archive.
