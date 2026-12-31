# RootCellAI v2 Expansion — Amendment 1 (Pre-Unblinding Filing)

This directory archives Amendment 1 to the locked `K = 9` expansion protocol (`../PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`, SHA-256 `089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1`), filed on 30 December 2026 at fold 113/277 while `K = 9` training was in progress and before any `S_new` outer-test predictions were computed or viewed.

## Contents

- [`AMENDMENT_1_2026-12-30.md`](AMENDMENT_1_2026-12-30.md) — Amendment 1 text specifying the additional confirmation condition (`LightGBM -max(raw_logits)` minus `LightGBM MSP-B` strictly greater than `+3.0 pp` on `S_new` matched-90% unknown rejection; margin selected knowing the `K = 4` difference of `+6.69 pp`).
- [`amendment1_check.py`](amendment1_check.py) — Frozen read-only rational-arithmetic evaluator (SHA-256 `2ecacd4223ce6bd963df110bf946404b4aaf16c9189f4306b599a25dceec8cd7`).
- [`amendment1_bundle.zip`](amendment1_bundle.zip) — Timestamped pre-unblinding bundle (SHA-256 `0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`) locking `AMENDMENT_1_2026-12-30.md`, `amendment1_check.py`, the v1.0 protocol files, and the run `identity.json` (which records the SHA-256 digests of the single-process concurrent CPU/GPU engineering note and `sparse64.cu`).
- [`amendment1_bundle.tsq`](amendment1_bundle.tsq) & [`amendment1_bundle.tsr`](amendment1_bundle.tsr) — RFC 3161 timestamp query and DigiCert timestamp response (`2026-12-30T12:28:55Z`, i.e., `2026-12-30 20:28:55 UTC+8`).
- [`amendment1_check.json`](amendment1_check.json) — Machine-readable Amendment 1 output on `../../results/k9/` (`+4.875102 pp > 3.0 pp`, Amendment 1 condition met; overall amended verdict remains unconfirmed because v1.0 Criterion 3 exceeded `+2.0 pp` at `+2.017 pp`).
- [`SHA256SUMS`](SHA256SUMS) — Integrity manifest for all files in this subdirectory.

## Verification

1. Verify file checksums:
   ```sh
   sha256sum -c SHA256SUMS
   ```
2. Verify the RFC 3161 timestamp (requires OpenSSL and the DigiCert TSA certificate chain):
   ```sh
   openssl ts -reply -in amendment1_bundle.tsr -text
   ```
3. Run the frozen checker by extracting `amendment1_bundle.zip` into a temporary directory (so its bundled `decision.py` is alongside `amendment1_check.py`) and pointing it at `results/k9/`:
   ```sh
   python -B amendment1_check.py /path/to/results/k9
   ```
