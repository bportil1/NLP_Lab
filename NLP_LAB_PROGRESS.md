# NLP_Lab — Progress Ledger

## December 16, 2026 — NLP-00A

**Status:** Foundation implementation delivered; local source smoke validation passed. Application to the user's repository and installed-environment acceptance remain unverified.

- Baseline: user-confirmed empty repository; no existing checkout content inferred or reconstructed.
- Added root README, approved repository roadmap, this ledger, Python package skeleton, local build metadata, runtime/build exclusions and foundation tests.
- Initial version: `0.0.1`; Python >=3.10; no runtime third-party dependencies. No license assigned by this patch.
- Local tests: source import, clean working-directory import, and development records. Clean Git patch replay and whitespace check required for delivery.
- No NLP algorithms, provider backends, graphical interface, PAH registration, cross-module compatibility, or scientific validation claimed. No changes to other repositories. No network acquisition or installation of dependencies.
- Next: **NLP-00B** — audit actual PAH_Shared and ML_Lab capabilities and establish ownership/reuse boundaries. Obtain or reuse current source evidence when necessary; do not invent existing contracts. All remaining 126 patch IDs are pending.

## December 16, 2026 — NLP-00B (revised replacement)

**Status:** Actual standalone source audit and ownership design delivered; targeted source matrix interoperability tests passed. NLP adapters, installed compatibility and live interoperability remain open.

- Baseline: clean replay of NLP-00A against an empty Git repository; revised NLP-00B replaces the earlier provisional audit, not a new sprint. User's actual NLP_Lab checkout not inspected.
- Audited supplied ML_Lab 0.32.0 (`ML_Lab-main(13).zip`), PAH_Shared 0.4.1 (`PAH_Shared-main(7).zip`) and earlier PAH source for the existing sidebar. Exact source archive hashes, verified API inventory and boundaries recorded in `NLP_LAB_CAPABILITY_AUDIT.md`.
- Confirmed explicit Shared matrix exchange, ML_Lab owner finalization and portable table+sidecar reopening. Owner finalization currently requires all source rows. External NLP feature joining/publication is not established by native registration; preserve revision binding, row IDs, metadata and missingness. No general sparse support or fold-local text pipeline compatibility assumed.
- Verified shared graph/table/matrix assets and runtime policy API. Generalized Lab Workflow Rail remains an existing LCF migration, not an NLP implementation responsibility. No PAH setup work, Code Analyzer/ATLAS work or other repository changes.
- Existing targeted source tests: 34 passed, 1 browser test deselected. No dependency installation or external communication. No NLP runtime interoperability, model or provider validation claimed. Documentation consistency tests accompany this design-only patch; package version remains 0.0.1.
- Next: **NLP-00C** — define NLP-specific data/artifact/provider contracts against verified Shared boundaries. 125 patch IDs remain pending; installed compatibility and actual user checkout acceptance remain open.

## December 16, 2026 — NLP-00C

**Status:** Initial NLP-specific boundary contracts delivered and locally source-tested. User checkout application and live acceptance remain unverified.

- Reconstructed baseline: empty repository plus NLP-00A and revised replacement NLP-00B; original provisional NLP-00B excluded. Reused actual supplied ML_Lab 0.32.0 and PAH_Shared 0.4.1 source archives.
- Added versioned source/selection pins, stable text-cell references, Unicode source spans, result states, provider capability descriptors, method provenance and NLP result descriptors. Existing Shared validation and schema APIs are reused lazily. No generic matrix engine, alternate exchange format, installation, network operation or external provider implementation.
- Shared export binding validates metadata and checksum only, not complete CSV/TSV content or source authority. Full decoding, corpus construction, scientific payload validation, runtime policy enforcement and reverse feature joining remain pending at their existing gates. `NLP_LAB_CONTRACTS.md` records contracts and limits.
- Standalone tests: 12 passed, 4 optional source tests skipped. Both supplied sources on `PYTHONPATH`: 15 passed, 1 intentionally skipped (missing-Shared branch covered separately). Actual owner export test explicitly selects `header_mode='present'` for its small all-text fixture; no changes to ML_Lab header handling. No dependency installation. Package version remains 0.0.1.
- Next: **NLP-00D** — native interface foundation using PAH_Shared objects. 124 patch IDs remain pending. No PAH setup work, Code Analysis Lab or ATLAS work, and no other repository changes.
