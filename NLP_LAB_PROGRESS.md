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

## December 16, 2026 — NLP-00D

**Status:** Native read-only shell delivered; local HTTP/source regression validation passed. Live browser, installed environment and hosted acceptance remain pending.

- Baseline: clean replay of NLP-00A, revised NLP-00B and NLP-00C. Replayed LCF-01 Shared patch against `PAH_Shared-main(7).zip` to obtain actual 0.4.2 rail assets; reused `ML_Lab-main(13).zip` (0.32.0) for regression tests. No other repository modifications in the delivered patch.
- Added explicit loopback-only `python -m nlp_lab` entry point, read-only shell and health endpoints, packaged NLP domain configuration and content, and consumption of the actual Shared `mountLabWorkflowRail` and `mountTable` components. Eight planned workbenches can be selected; inventory is planning metadata, not scientific output. No duplicate rail/table implementation, no auto-installation or network acquisition, no data access or scientific execution. Missing Shared assets produce explicit diagnostics. UI optional dependency declared as `pah-shared>=0.4.2,<0.5`; core remains standard-library-only. Version 0.0.2.
- Local HTTP tests exercise shell metadata, readiness, exact Shared asset bytes, missing dependency, local host restriction, read-only methods and path allowlists. Standalone: 14 passed, 7 skipped. With actual patched Shared and ML_Lab sources: 18 passed, 3 skipped. Both live Chromium tests are present but skipped because local browser policy blocks loopback navigation (`ERR_BLOCKED_BY_ADMINISTRATOR`); no policy override attempted. JavaScript syntax check passed. No browser interaction acceptance claim. Packaging metadata added; wheel/install acceptance not performed. User checkout not inspected.
- Next: **NLP-00E** — local execution, dependency management and external communication restrictions. 123 patch IDs remain pending. Broader provider enforcement, PAH registration, shared Lab composition, corpus and analytical functionality remain at designated gates. No Code Analysis Lab, ATLAS or deferred PAH setup work.

## December 16, 2026 — NLP-00E

**Status:** Local runtime boundary and dependency diagnostics delivered; source regression tests passed. User checkout, installed-package and hosted/live acceptance remain pending.

- Reconstructed baseline: NLP-00A, revised NLP-00B, NLP-00C and NLP-00D; actual Shared 0.4.2 reconstructed by applying LCF-01 to the supplied 0.4.1 archive, with ML_Lab 0.32.0 source retained for tests. No changes to those repositories in this patch.
- Added `runtime.py`: explicit local-provider capability guard, separate external request and acquisition guards delegating to Shared `require_external`, live policy observation with fail-closed behavior when its contract is unavailable, and terminal-only dependency diagnostics. No duplicated host policy, no new network checkbox, no automatic installs or backend discovery. Shared 0.4.x stable version >=0.4.2 and assets checked; source version distinguished from distribution metadata. `--check` reports mismatch without starting server. Read-only shell/health policy status added; NLP_Lab version 0.0.3.
- Standalone: 20 passed, 9 skipped. Integrated source run: 26 passed, 3 skipped. Tested actual Shared policy default denial, explicit standalone permission, offline flags, live managed revocation, sticky launch denial and invalid bindings; no external requests attempted. Prior optional browser acceptance remains pending. Tests do not certify third-party provider compliance or OS-level network containment.
- Next: **NLP-01A** — canonical text and corpus objects. 122 patch IDs remain pending. Corpus, actual provider execution/acquisition and transfer implementation remain at designated gates. PAH setup/synchronization and separate Code Analyzer/ATLAS work unchanged.

## December 16, 2026 — NLP-01A

**Status:** Canonical text/corpus objects delivered; local standalone and source-integrated regression validation passed. User checkout and actual import/transfer acceptance remain open.

- Baseline: clean sequential replay of NLP-00A, revised NLP-00B, NLP-00C, NLP-00D and NLP-00E from delivered patches; original provisional 00B excluded. User's actual checkout not inspected. Reused actual local ML_Lab 0.32.0 and Shared 0.4.2 source (LCF-01 on the supplied 0.4.1 snapshot) for integrated regressions. No other repositories modified.
- Added immutable NLP-specific `TextRecord` and `TextCorpus`, native `NativeTextRef`, backward-compatible native/matrix `SourceSpan`, explicit original input statuses, stable revision-scoped IDs and independent content/order digests. Matrix corpora require complete ordered selected-cell coverage; reuse `TextSelection`/`TextCellRef`. Native source references are caller-supplied until verified ingestion. No text normalization, action splitting, generic matrix implementation, production decoder, provider, persistence or GUI changes. In-memory only, no arbitrary size ceilings. Package version 0.0.4.
- Standalone regression: 25 passed, 10 skipped. Source-integrated regression: 32 passed, 3 skipped (missing-Shared branch and two browser-policy-blocked tests). New tests exercise 10,002 records, long unmodified text, original states, Unicode spans, source mismatch, duplicate identities and selection order; actual Shared CSV/TSV decoding followed by manual test-only corpus construction. No full ingestion or transfer implementation claimed. No dependency installation, acquisition or external services.
- Next: **NLP-01B** — CSV, TSV, JSON, plain-text and compatible matrix ingestion. 121 patch IDs remain pending. PAH setup repairs, Code Analysis Lab and separate Code Analyzer/ATLAS work remain unchanged.

## December 18, 2026 — NLP-01B

**Status:** Headless native and compatible matrix ingestion delivered; targeted ingestion tests and non-browser source regressions passed. Actual user installation, UI, corpus persistence and interactive transfer remain pending.

- Baseline: sequential replay of NLP-00A, revised 00B, 00C, 00D, 00E and 01A. Integrated tests used actual PAH_Shared source (LCF-01 on the supplied 0.4.1 snapshot, resulting in 0.4.2) and actual ML_Lab 0.32.0 source. User checkout not inspected; no delivered changes to other repositories.
- Added explicit read-only ingestion of CSV/TSV with named header selections, JSON arrays of text/null or selected object keys, and whole-document plain text. Native source provenance pins raw bytes, explicit parse mode and revision-scoped field/record identity. UTF-8 and explicitly BOM-consuming UTF-8-sig supported. No coercion, normalization, automatic format guessing, native CSV null-token reinterpretation or procedure segmentation. Added ingestion from explicit Shared export envelopes and local delimited/manifest pairs; use actual Shared decoder and verify all exported cells before materializing an ordered corpus. Source pins are not proof of authentication/authorization. Version 0.0.5.
- Standalone targeted ingestion: 6 passed, 3 skipped (Shared-dependent). Integrated targeted ingestion: 9 passed, including actual ML_Lab owner finalization, absent/null/empty/literal tokens, stale/invalid exports, exact text, malformed input, 10,002 records and a field beyond the default Python CSV field limit. Non-browser regressions: standalone 31 passed, 11 skipped; integrated 41 passed, 1 skipped. Existing browser acceptance could not run: the full suite hit Chromium launch errors because its installed wrapper references a missing executable (one standalone and two integrated tests). Explicitly excluded those two browser tests for the non-browser regression runs, without changing their behavior or claiming browser acceptance. No dependency installation or external services.
- In-memory only; process-global CSV field-size limit temporarily raised and restored under an NLP-local lock. Other process-local CSV callers require independent coordination. Native ordinary delimited formats cannot represent distinct null/absent values without an explicit richer encoding. No UI/file-backed/chunked/registered corpus or bidirectional transfer.
- Next: **NLP-01C** — PAH_Shared matrix integration and text-column selection. 120 patch IDs remain pending. PAH setup repairs and separate Code Analyzer/ATLAS work unchanged.

## December 18, 2026 — NLP-01C

**Status:** Shared matrix text selection workspace and native selection panel delivered; headless/HTTP/Shared JavaScript proposal regressions passed. Live browser, actual installation, hosted integration and application transfer remain open.

- Baseline: reconstructed through NLP-01B (replayed delivered patches including revised 00B); actual Shared 0.4.2 reconstructed from supplied 0.4.1 + LCF-01, and ML_Lab 0.32.0 source used for regressions. No other repository changes. User checkout not inspected.
- Added `MatrixTextWorkspace`, explicit local export/file opening, immutable revision-bound text selection, reuse of the actual Shared decoder and full-export column profile. Visible text-storage columns only; unknown/duplicate/stale or numeric selections reject. Preserve the original binding and selection order, default all exported rows, allow explicit ordered row subsets in the Python API. Refactored the 01B decoder helpers without a second generic matrix. Version 0.0.6.
- Standalone launch supports explicit `--matrix` and `--manifest` pair. Data & Corpus consumes Shared's actual `mountMatrixColumnInspector`; no default selection; apply validates through a local same-origin stateless POST and returns corpus counts and digest without persistence/registration or raw text. Other workbenches unchanged. One validated export per local process; no local-user authentication. No path input via the web route. User may restart with different files; real application transfer, full corpus UI and analytical engines remain pending.
- Clean-replay regressions: standalone 33 passed, 19 skipped; integrated 50 passed, 2 skipped, excluding two earlier browser acceptance tests whose Chromium executable is unavailable. New optional browser selection test also skips for the missing Chromium executable. Actual Shared Node model proposal, full-export diagnostics, stale/numeric rejection, local read-only file pair, actual ML_Lab owner export, HTTP same-origin rejection, no implicit open and repeated nonmutating selection tested. JavaScript syntax check passed. No dependency installs or external communications.
- Next: **NLP-01D** — ML_Lab data import and explicit artifact transfer. 119 patch IDs remain pending. PAH setup repairs and separate Code Analyzer/ATLAS work unchanged.

## December 18, 2026 — NLP-01D

**Status:** Explicit local forward ML_Lab transfer and optional owner publication delivered. Actual local source tests passed; hosted/live GUI and user installation, durable NLP corpus registration, and reverse feature joining remain open.

- Baseline: sequential replay through NLP-01C including revised 00B, using the actual previous patch bytes. Integrated sources: supplied ML_Lab 0.32.0 and PAH_Shared 0.4.2 (supplied 0.4.1 + LCF-01). User checkout not inspected. No other repository patches.
- Added `ml_transfer.py`: lazy actual ML_Lab preview/finalization, explicit revision-bound all-row ordered recipe, validated full Shared envelope and immutable NLP workspace, portable ML_Lab-labelled pair reopening without ML installed. Preserve original manifest and owner metadata; no new exchange format, no source writes, no implicit conversion or provider acquisition. Version 0.0.7.
- Optional explicit owner publication calls actual ML_Lab `register_owned_matrix` after intended export verification; validate returned pair and recorded lineage using ML's existing reader. Distinguish canonical binding from raw manifest/provenance digests. Retain owner files/receipt if downstream verification fails. No activation or direct store changes. CLI `--ml-source`, explicit header and column choice (or all), optional `--ml-publish-project`, explicit associated collection manifest when needed. Launch holds the complete final envelope; existing Shared UI remains a text selection panel.
- Targeted integrated ML transfer tests: 10 passed. Actual complete owner replay over 103 rows (beyond preview page), null/empty/literal text and multiline procedures, source changes, tampered requests, no writes by default, explicit owner-published artifact+lineage, portable reopening without ML, repeated nonoverwriting publication, registered source identity, post-publication error retention and actual CLI loopback profile tested. Clean-replay regressions: standalone 35 passed, 27 skipped; integrated 60 passed, 2 skipped; two previous browser tests excluded owing to missing Chromium and the optional new selection browser test remains skipped. No external communication, acquisition, hosted/browser acceptance or installed-package claim.
- Next: **NLP-01E** — document grouping, record identities and associated metadata. 118 patch IDs remain pending. PAH setup repairs and separate Code Analyzer/ATLAS development unchanged.

## December 18, 2026 — NLP-01E

**Status:** Headless document grouping, original record identity and typed associated metadata implemented. Actual source-integrated regressions passed; UI grouping, persistent corpus management and scientific analysis remain open.

- Baseline: reconstructed through NLP-01D by applying delivered patches including revised 00B. Integrated sources: actual local PAH_Shared 0.4.2 (supplied 0.4.1 + LCF-01) and ML_Lab 0.32.0. No other repository patches; user checkout not inspected. Version 0.0.8.
- Added `CorpusMetadata` and immutable typed field/unit/value objects. Matrix workspace retains original visible full-export values and column descriptors; explicit projection verifies original text/status and stable selection binding before associating one observation per selected matrix row. Preserve numeric/boolean, null/absent/empty, literal tokens, units and statistical declarations; no matrix re-decoding or generic matrix duplication. Native associated values explicitly caller-declared by record ID, not automatically read from file.
- Added immutable document groups and exact ordered grouping by record, matrix row, native source ID/revision, explicit label+membership or selected typed metadata key(s). Original text records and spans unchanged; no concatenation, deduplication, text splitting or assumed action chronology. Group identities pin logical key and member set, and grouping digest pins exact corpus, metadata, settings and order. Default reject missing grouping keys; optional separate-source-unit handling. Validate unique exact partition and source/metadata key semantics; no position-based cross-module join.
- Nine targeted tests passed against actual integrated sources: native/source groups, exact partitions/order, typed scalar/missing states, 10,002 records and long Unicode text, stale/forged association rejection, Shared row metadata and declared units/types, and actual ML_Lab finalized transfer grouped by batch. Clean-replay regressions: standalone 40 passed, 31 skipped; integrated 69 passed, 2 skipped. Two older browser tests excluded due to the unavailable Chromium executable; optional selection browser test remains skipped. No installation, external communication, new HTTP data exposure or live GUI acceptance.
- Next: **NLP-01F** — corpus inspection, text profiling and missing-value analysis. 117 patch IDs remain pending. PAH setup repairs and Code Analyzer/ATLAS work unchanged.

## December 18, 2026 — NLP-01F

**Status:** Headless corpus inspection and exact text/missingness profiles delivered. Interactive inspection and preprocessing remain pending.

- Baseline: reconstructed through NLP-01E from delivered patches including revised 00B. Integrated sources: local PAH_Shared 0.4.2 (0.4.1 plus LCF-01), ML_Lab 0.32.0. User checkout not inspected. NLP_Lab only; version 0.0.9.
- Added exact original-state counts and rates, blank vs missing distinction, observed exact text distinctness/duplicates, code point/UTF-8/CRLF-CR-LF length distributions. Scope whole corpus, selected matrix text column, native source/revision or document. Matrix-row and document coverage, associated metadata coverage counted per source unit. No duplicate generic matrix engine, trimming, normalization, segmentation, imputation or source modification.
- Detached revision-pinned reports and explicit filtered paged inspection with stable record IDs and source refs, original status, hashes, optional exact text and metadata. No implicit content exposure through HTTP, no arbitrary corpus/page ceiling; in-memory synchronous execution.
- Targeted tests: eight passed with actual integrated sources including empty/all missing, exact Unicode, literal null/empty tokens, explicit document order, typed metadata, large corpus, actual Shared CSV/TSV and ML_Lab file transfer. Clean-replay regressions: standalone 46 passed, 33 skipped; integrated 77 passed, 2 skipped. Two earlier browser tests excluded because the Chromium executable is unavailable; the optional selection browser test remains skipped. No live UI acceptance, dependency installation or external communication.
- Next: **NLP-01G** — non-destructive corpus manipulation and export. 116 patch IDs remain pending. PAH setup repairs and separate Code Analyzer/ATLAS work unchanged.

## December 18, 2026 — NLP-01G

**Status:** Non-destructive corpus projection and explicit local extraction delivered; UI and reverse feature integration remain pending.

- Baseline: reconstructed through NLP-01F by applying delivered patches including revised 00B. Integrated actual local PAH_Shared 0.4.2 (0.4.1 plus LCF-01) and ML_Lab 0.32.0. User checkout not inspected. NLP_Lab only; version 0.0.10.
- Added immutable original corpus workspace and exact revision-bound recipes. Explicit ordered native records or complete matrix row/column projections, literal original-state/substring/blank filtering and exact typed associated metadata filtering. No mutation or inferred segmentation; retained original records/spans reused. Restore/replay exact final IDs and pins (not the UI click history). Metadata projects by stable source unit, and grouping preserves independent member/document order, removes empty groups and recomputes changed membership IDs. Existing profiler/inspection reused.
- Explicit JSON/CSV/TSV NLP long-record extraction bundles include data/manifest checksums, exact final order, statuses, source refs, original text and hash, group lineage and selected typed metadata. Create new local directory only and manifest last; source-relative file verification; no owner writes, implicit export, overwrite, generic matrix duplication or feature transfer. No arbitrary count/length caps; in-memory. Incomplete failed bundles may remain for diagnosis.
- Nine targeted integrated tests passed, including actual Shared CSV/TSV and ML_Lab owner transfer, stale/out-of-view rejection, exact metadata, group order, export integrity and nonoverwrite, 10,002 records and long Unicode text. Clean-replay regressions: standalone 53 passed, 35 skipped; integrated 86 passed, 2 skipped. Two older browser acceptance tests excluded due to unavailable Chromium; optional selection browser test remains skipped. No actual-user installation, live UI acceptance, dependency acquisition or external communication.
- Next: **NLP-01H** — initial standalone data and corpus workbench. 115 patch IDs remain pending. PAH setup repairs and separate Code Analyzer/ATLAS work unchanged.

## December 18, 2026 — NLP-01H

**Status:** Initial standalone Data & Corpus workbench delivered, pending live browser acceptance. NLP_Lab v0.0.11.

- Native CLI input (`--native-file`, `--native-format`, explicit columns), existing Shared matrix text selection, server-side corpus profile and paginated original-text inspection.
- Non-destructive exact substring filter from immutable source, explicit JSON export bundle via browser; no disk writes or external communication.
- Uses PAH_Shared rail and table primitives. No new generic matrix or workflow component.
- Live browser and user installation acceptance pending. Grouping UI and advanced corpus filters deferred.

## December 18, 2026 — NLP-01H / NLP-02A

- NLP-01H: native Data & Corpus workbench delivered in previous patch, v0.0.11; live browser acceptance remains pending.
- NLP-02A: configurable pure, deterministic Unicode normalization, case conversion, newline and whitespace handling, optional control removal and trimming. Default is lossless. Derived views preserve original record IDs, original missingness, source content SHA-256, revision-pinned corpus digest, configuration and result digest. No source writes, offset mapping, segmentation, dependency acquisition or automatic processing. v0.0.12.
- Next NLP-02B: word, sentence and paragraph tokenization.

## December 18, 2026 — NLP-02B

- Implemented opt-in Unicode-aware word, heuristic sentence and blank-line paragraph tokenization with original codepoint offsets, exact text slices, and stable record IDs. Optional punctuation and sentence newline splitting. No action segmentation or normalized-offset alignment.
- Non-destructive revision/configuration-pinned corpus views, original missingness preserved. Version 0.0.13; NLP_Lab only.
- Next: NLP-02C configurable delimiter and regular-expression segmentation. Live browser acceptance remains pending.


## December 18, 2026 — NLP-02C

- Added explicit literal/regex delimiter segmentation with exact original
  source spans, optional delimiter retention, empty-segment inclusion and
  trimming. Reject invalid/zero-width regex matches; no inferred action
  segmentation, source mutation, arbitrary record ceilings or new dependencies.
- NLP_Lab only, version 0.0.14. Live browser acceptance remains pending.
- Next NLP-02D linguistic clause and action-boundary segmentation (per canonical roadmap).

## December 18, 2026 — NLP-02D

- Added deterministic, opt-in heuristic clause/action boundary candidates over original text, explicit semicolon/newline separators, and optional conjunction candidates gated by caller-declared action verbs. No claim of verified linguistic parses or actions.
- Original Unicode codepoint spans, record/source identities, missingness and revision/configuration/result hashes retained. No source writes, external dependencies or arbitrary count limits.
- NLP_Lab v0.0.15. Next NLP-02E context-sensitive irregular-description segmentation. Native UI/live browser acceptance pending.

## December 18, 2026 — NLP-02E

- Added context-sensitive segmentation with protected quoted, nested bracketed and escaped regions; explicit semicolon/newline boundaries, optional verb-led conjunctions, unbalanced-context diagnostics and strict refusal mode. Candidate-only heuristics; no automatic executable-action interpretation.
- Preserves original Unicode spans, missingness, record IDs, corpus and configuration digests; no source writes or external dependencies. NLP_Lab v0.0.16.
- Next NLP-02F stemming, lemmatization and stop-word management. Live browser acceptance pending.

## December 18, 2026 — NLP-02F

- Added opt-in morphology/stop-word views: identity default, explicitly labeled conservative English suffix heuristic, and user-supplied lemma dictionary. Caller-owned stop words support marking or exclusion from derived tokens, with source spans retained. No language inference, downloaded models or corpus mutation. NLP_Lab v0.0.17.
- Next NLP-02G custom terminology, abbreviations and domain dictionaries (canonical roadmap). Live browser acceptance remains pending.

## December 18, 2026 — NLP-02G

- Added explicit caller-owned terminology, abbreviation and domain dictionaries with longest-match nonoverlapping source annotations, exact original offsets, corpus provenance, and no source mutation. No automatic domain inference, ontology lookup, or remote model downloads. NLP_Lab v0.0.18.
- Next NLP-02H segmentation inspection, manual correction and batch review. Browser acceptance pending.

## December 18, 2026 — NLP-02H

- Added read-only paginated candidate inspection and explicit per-record accept, reject and manually corrected source-span review. Batch review uses caller-selected stable record IDs; conflicting/stale identities and invalid spans are rejected. Derived artifacts retain source digests, candidate digests, missing states and diagnostics; original corpora are immutable.
- NLP_Lab v0.0.19. Headless Python API only; interactive manual review UI and live browser acceptance pending. Next NLP-02I.

## December 18, 2026 — NLP-02I

- Added explicit ordered, reusable preprocessing pipeline recipes combining normalization, tokenization, literal/regex segmentation and morphology, with per-stage configuration, input/output hashes and deterministic result provenance. Annotations are computed on the current derived text; source offsets are claimed only until a text-changing transformation. No original corpus mutation, remote calls or model downloads. NLP_Lab v0.0.20.
- Phase 2 patch implementation complete; native UI pipeline editing and live browser acceptance remain pending. Next NLP-03A.

## December 18, 2026 — NLP-03A

- Added deterministic original-text lexical profiling: per-record and corpus word/token counts, type-token ratio, hapax types, Unicode codepoint and UTF-8 lengths, whitespace and line breaks. Missing/null/empty/whitespace-only states remain distinct; optional casefold and punctuation inclusion. Token boundaries reuse NLP-02B and are heuristic, not a linguistic parse.
- Immutable corpus/source identities, revision pins and result checksums; no source mutation, fitted vocabulary, vectorization, or external dependencies. NLP_Lab v0.0.21. Next NLP-03B vocabulary construction and frequency analysis.

## December 18, 2026 — NLP-03B

- Added immutable, deterministic corpus vocabulary with term and observed-record document frequencies, configurable casefold/punctuation, explicit minimum frequency filters, stable lexical/frequency ordering and provenance digests. Null/absent records excluded from observed-document denominator; empty/blank records included. No fitted vectorizer or remote dependencies.
- NLP_Lab v0.0.22. Next NLP-03C word and character n-gram extraction. Native UI acceptance pending.

## December 18, 2026 — NLP-03C

- Added deterministic overlapping word and Unicode-codepoint character n-gram extraction with caller-selected inclusive n ranges, configurable case folding, punctuation and character whitespace policies. Every n-gram retains exact original-text spans, even when casefold changes the derived key length. Character n-grams with whitespace excluded do not bridge removed whitespace.
- Added corpus-level term/document frequencies, explicit null-vs-empty coverage, stable ordering and SHA-256 provenance. No fitted feature matrix, external dependencies or source mutation. NLP_Lab v0.0.23. Next NLP-03D bag-of-words/count vectorization.

## December 18, 2026 — NLP-03D

- Added fitted deterministic bag-of-words/count vectorizer with explicit training vocabulary, lexical term IDs, sparse record-aligned counts, optional binary mode, unknown-token diagnostics and model/result digests. Missing/null rows remain distinct from observed empty rows; source data unchanged. NLP_Lab v0.0.24.
- Headless API; UI, reverse ML_Lab feature transfer and live checkout acceptance remain pending. Next NLP-03E.

## December 18, 2026 — NLP-03E

- Added fitted sparse TF-IDF on NLP-03D count vectors: smoothed or unsmoothed
  training-only IDF, optional sublinear TF, and none/L1/L2 normalization.
  Fixed vocabulary, source identities, null/empty states, checksum verification
  and immutable inputs retained. v0.0.25. Headless API; browser acceptance pending.
- Next NLP-03F.

## December 18, 2026 — NLP-03F

- Added canonical sparse/dense numerical representation contracts, structural and checksum validation, explicit dense conversion with optional caller budget, and zero-preserving sparse conversion. No automatic dense allocation, data mutation, or external dependencies. v0.0.26.
- Next NLP-03G: fitted vocabulary persistence and reusable transformations.

## December 18, 2026 — NLP-03G

- Added explicit local JSON persistence for fitted count and TF-IDF models with bundle and model integrity validation, atomic writes and overwrite protection. Loaded models can transform new corpora using frozen training vocabulary and IDF weights; no refitting, pickle execution, remote services or source mutation. v0.0.27.
- Next NLP-03H local word, sentence and document embedding providers.

## December 18, 2026 — NLP-03H

- Added a deterministic, local word-vector provider that accepts explicitly supplied finite vectors. Word, sentence and document projections preserve source offsets and record identities, report out-of-vocabulary coverage, and support mean pooling and optional L2 normalization. Missing records remain missing; no pretrained model is included or downloaded. NLP_Lab v0.0.28.
- Embeddings are derived representations rather than verified semantic or contextual models. Native UI acceptance remains pending.

## December 18, 2026 — NLP-03I

- Added read-only representation inspection and comparative chart-data summaries for sparse count/TF-IDF, canonical dense, and offline embedding artifacts. The inspector validates source checksums, preserves corpus revisions and record identities, distinguishes missing from zero-valued rows, and pages detailed results without densifying sparse input. NLP_Lab v0.0.29.
- Headless chart-ready API; graphical UI and live-browser acceptance remain pending. Next NLP-03J export and reintegration of derived features into ML_Lab.

## December 18, 2026 — NLP-03J

- Added explicit row-ID-bound feature transfer for count, TF-IDF, canonical sparse/dense and document-level local embeddings, retaining all original ML_Lab columns, values and matrix row ordering. Only one caller-chosen source text column contributes features per row; no row-position joins or silent merging across multiple selected text columns.
- Derived numeric columns retain zero versus missing versus not-selected distinction (zero, explicit null, absent) through PAH_Shared's verified typed CSV/TSV exchange. Stale/mismatched source revisions, representation IDs, text checksums, unsafe numeric cells, column collisions and caller-defined memory budgets fail closed. Optional fitted lexical labels retain the feature meaning.
- Added explicit local three-file transfer bundles with source/representation provenance and integrity validation. Actual ML_Lab decoder interoperability is tested as a **read-only** operation; automatic owner registration, project activation, UI transfer controls and live-checkout acceptance remain outstanding. Never present an NLP-produced export as an ML_Lab-registered artifact. No network access or source mutation.
- NLP_Lab v0.0.30; Phase 3 patch implementations complete, subject to native UI acceptance and owner publication follow-up. Next NLP-04A replaceable linguistic analysis provider contracts.

## December 18, 2026 — NLP-04A

- Added versioned, offline-only linguistic provider request, response and artifact contracts in `nlp_lab.linguistic_providers` (v0.0.31). Explicit local registry selects a named provider with no global fallback, auto-import, discovery, installation, or silent replacement. Provider descriptors and optional model hashes pin the declared implementation/revision.
- Contract supports future POS tagging, dependencies, phrase structure, named entities, domain entities, and contextual expressions. Caller supplies an implementation; this patch **does not** add a linguistic model or claim the outputs are correct language parses. Arbitrary provider code is not an OS/network sandbox; provider implementations must separately obey local-only requirements.
- Source-bound requests pass only observed text, preserving null and absent records as unprocessed in the output. Results validate exact original Unicode spans, annotation IDs, within-record relations, confidence ranges, statuses, row coverage and revision/selection checksums. Fitted or experimental providers cannot silently change their description during execution. Detached results are checked against the original `TextCorpus`.
- Added targeted contract/regression tests; Phase 4 continues with NLP-04B part-of-speech tagging. No changes to PAH, PAH_Shared or ML_Lab and no external dependency additions. Native UI and actual local POS/dependency/NER providers are not yet implemented.


## December 18, 2026 — NLP-04B

- Added `nlp_lab.pos_tagging.LocalRulePOSTagger`, a concrete, deterministic and entirely local **English heuristic POS provider** implementing NLP-04A's versioned `nlp-lab.pos-tag@1` contract. Labels use the 17 Universal POS categories, with Unicode source spans and rule provenance on each token. It distinguishes function words, a limited imperative-verb lexicon, numerals, punctuation and symbols; unknown words remain `X` rather than receiving fabricated grammatical predictions or confidence scores.
- Explicit caller-supplied single-token lexicon overrides and action-verb lists support domain vocabulary. Rule configuration and model identity are pinned by a deterministic SHA-256 descriptor; registry replacement or changed provider configuration is not silent. Unsupported languages return `unsupported`; there is no hidden language, tagger or model fallback.
- Added `tag_pos_corpus` and `validate_pos_result`, including source revision checks, tagset/ordering checks and null/absent/empty preservation, plus focused regression tests (including >10,000 source tokens). No network access, external libraries, dependency installation, data overwrites, trained POS model or native UI changes. **This is a transparent heuristic baseline, not validated model-quality tagging**. NLP_Lab v0.0.32. Next NLP-04C grammatical dependency parsing.


## December 18, 2026 — NLP-04C

- Added `nlp_lab.dependency_parsing.LocalRuleDependencyParser` implementing the NLP-04A `nlp-lab.dependency-parse@1` provider capability, reusing NLP-04B's conservative local UPOS rules. English-only deterministic **candidate** dependency structures use source-aligned token annotations and explicit dependent-to-head edges (with one root per sentence). Unsupported language, missing/empty inputs and unresolved words retain explicit states; model identity pins POS lexicon and rule versions. NLP_Lab v0.0.33.
- `parse_dependency_corpus` and `validate_dependency_result` enforce source-revision checksums, nonoverlapping source-order tokens, sentence partitioning, one head/root per sentence, Basic UD edge names, within-sentence references and acyclic trees. Includes invalid-graph rejection and a 10,017-token linear stress test. No arbitrary size ceiling, no pretrained grammar or network calls, and no additions to external dependencies.
- This is **not an accurate/validated statistical dependency parser**: unknown words and ambiguous relations use `X`/`dep` and heuristic fallbacks. Native graph UI and human correction are pending. Next NLP-04D phrase and syntactic structure extraction. Only NLP_Lab is modified.

## December 18, 2026 — NLP-04D

- Added `nlp_lab.phrase_structures.LocalRulePhraseExtractor` implementing NLP-04A's explicitly registered, offline `nlp-lab.phrase-extract@1` provider capability on top of the pinned NLP-04C dependency baseline. Its English-only deterministic **candidate** chunks distinguish sentence (`S`), nominal (`NP`), prepositional (`PP`) and verbal (`VP`) phrases; the provider retains each source-token POS label and dependency relation. No trained constituency parser, external model, remote service, or automatic language fallback is implied.
- `extract_phrase_corpus` and `validate_phrase_result` preserve record IDs, exact original Unicode source slices, missing/null/empty states, source and model SHA-256 provenance. The validator rejects crossing phrase spans, tokens outside sentence/phrase bounds, incorrect parent links, missing phrase roots, malformed dependency heads and dependency cycles. Hierarchy edges are explicit nearest-parent `member_of` relationships. No corpus or record-size ceilings; long multi-action stress fixture exercises >10,000 action repetitions without recursive graph processing.
- NLP_Lab v0.0.34, repository-only change with headless Python API; graphical phrase-tree viewing, model-quality evaluation, trained-model integrations and user correction remain pending. Next NLP-04E named entity recognition.


## December 21, 2026 — NLP-04E

- Added `nlp_lab.named_entities.LocalRuleNERProvider` as an explicitly selected, local `nlp-lab.ner@1` provider for **candidate** general named entity recognition. Caller-supplied literal gazetteer entries cover standard PERSON, ORG, GPE, LOC, FAC and other general labels; no proper-name guessing occurs without a listed surface form. A conservative built-in recognizer identifies validated ISO dates, 24h/12h clock times, USD amounts and percentages. Configurable pattern types, case matching and a leftmost/longest non-overlap rule are deterministic. No pretrained NER model, corpus write, network call or new dependency is introduced.
- `recognize_entities` and `validate_ner_result` reuse the NLP-04A source/selection/model checksums, preserve exact Unicode spans and record identities, and reject overlaps, invalid labels, forged text slices and unexpected entity relations. Missing/null/absent records are not collapsed into observed empty text; unsupported languages do not silently fall back to English. Configurations and model revisions remain pinned. Includes a >10,000-entity stress fixture.
- NLP_Lab v0.0.35; only NLP_Lab modified. This **is not a learned or statistically validated general NER system**. Multi-language/trained NER adapters, native entity review UI and domain-specific NER are pending; NLP-04F follows.


## December 21, 2026 — NLP-04F

- Added `nlp_lab.domain_entities.LocalDomainEntityProvider`, a deterministic, explicitly selected and entirely offline `nlp-lab.domain-ner@1` provider. Caller-defined domain types map literal aliases to canonical entity IDs; optional literal-prefix ASCII-digit rules identify structured equipment/fault codes with caller-declared length bounds. No general NER taxonomy, pretrained model, external data, caller-supplied regex execution or automatic category inference is required.
- `recognize_domain_entities` and `validate_domain_entity_result` enforce source-bound original Unicode spans, selected type lists, nonoverlap, structured domain attributes, pinned provider/taxonomy checksums and null versus empty states. Ambiguous casefolded aliases or code prefixes are rejected before analysis. All results remain deterministic candidates, not verified domain interpretations. Headless Python API only; no source mutation or additional dependencies.
- NLP_Lab v0.0.36, repository-only change. Domain annotation review, ML_Lab feature export and context-sensitive interpretation remain later work. Next NLP-04G negation, modality, conditional and contextual expression detection.


## December 21, 2026 — NLP-04G

- Added `nlp_lab.context_expressions.LocalContextExpressionProvider` for explicit offline `nlp-lab.context-expression@1` lexical cue detection: NEGATION, MODALITY, CONDITIONAL and CONTEXT (temporal, sequence, exception) categories. Longest-leftmost matching handles multiword markers and contractions; optional caller-defined cue literals and subtypes are model-version pinned. Configurable filtering and paired quotation shielding are opt-in, with unsupported languages explicitly marked.
- `detect_context_expressions` and `validate_context_result` preserve Unicode original-source spans, IDs, missing/null/empty states, source/model digests, and reject malformed or overlapping candidate annotations. No semantic scope, implication, actual condition, factual negation or intent is inferred from lexical cues. No network access, automatic model loading, corpus writes, or extra dependencies.
- NLP_Lab v0.0.37; this is a headless Python API only. Interactive linguistic visualization and source-span review are pending in NLP-04H/I. Other repositories unchanged.

## December 21, 2026 — NLP-04H

- Implemented read-only source-bound graph projections for version-pinned local linguistic results. Annotation IDs and relations map to graph nodes/edges without changing evidence or original text; overlays remain unavailable rather than implying confidence.
- Native linguistic workbench now offers explicit single-record POS/dependency/phrase/general NER/context candidate analysis, using PAH_Shared's existing interactive graph workbench, pagination, export and candidate inspector. No automatic corpus-wide job or network provider is started.
- Each selected native or matrix cell receives an isolated, provenance-preserving single-record corpus for on-demand analysis. Original source row/column identities are retained. Domain-specific dictionaries require caller configuration and are not silently inferred from this UI.
- Scoped NLP-04H delivery only: source-span round-trip editing, arbitrary provider/model selection, and batch review remain NLP-04I/future scope. Version 0.0.38; no Shared or PAH repository changes.

## December 21, 2026 — NLP-04I

- Added bidirectional source-to-graph and graph-to-source navigation in the native Linguistic Analysis pane. Selecting an annotation highlights its span in immutable original text. Clicking source text locates the corresponding PAH_Shared graph node, with an explicit choice when annotations overlap. Unicode codepoint offsets are converted to browser UTF-16 coordinates, including emoji and other supplementary characters.
- Added an explicit non-destructive human-review draft: accept, reject, or needs-review for nodes and edges, plus proposed span/label corrections for nodes. Draft decisions are not written to original sources, provider results or Shared graphs. Only explicit review export produces a downloadable artifact; changing the record, corpus selection or analysis discards the local draft. No batch review, relation corrections or persistent server-side review ledger yet.
- Added stateless `/api/linguistic/review`: the server regenerates the selected local provider projection, validates exact corpus/record/projection revisions, graph identities and Unicode spans, rejects duplicate or malformed decisions, then returns a deterministic SHA-256-pinned `nlp-lab.linguistic-annotation-review@1` JSON artifact. No external communication, model acquisition, server writes or PAH_Shared changes.
- NLP_Lab v0.0.39. Targeted Python and JavaScript Unicode tests added; browser visual acceptance remains pending. NLP-04A–I are completed at their planned patch scope; NLP-07A begins procedural analysis.


## December 21, 2026 — NLP-07A

- Introduced `nlp_lab.procedures` and `nlp-lab.procedures@1` for source/revision-pinned one-to-many action bundles. All selected source rows are represented in original order, including absent, null, observed empty, not processed, unsupported, failed, and no-match cases; matrix text selections preserve their original row/column identity binding. Action/argument/relation IDs are distinct and deterministic using caller-provided occurrence keys, not array position. Repeated and overlapping candidate spans are allowed without interpreting mention order as execution order.
- Added explicit optional typed arguments (actor, object, target, parameter, quantity, condition, outcome, etc.) and explicitly supplied relations. Polarity, activity (planned/attempted/performed/not-performed), outcome and conditionality are *independent*, default to unknown and remain unverified until supplied evidence/review. Model/producer metadata and artifact SHA-256 provenance are validated; altered source spans, stale source revisions, invalid enumerations, duplicate IDs, unrelated relation endpoints and mismatched checksums fail closed. No extraction or semantic inference occurs in this patch.
- NLP_Lab v0.0.40. Headless-only source-bound contract; no new dependencies, network operations, filesystem writes or changes to other repositories. Tests cover Unicode, matrix bindings, missingness, ambiguous/multiple actions, explicit relations, tampering and >10,000 actions in one source record. Native procedural UI and real extraction remain for NLP-07B–Q.

## December 21, 2026 — NLP-07B

- Added `nlp_lab.action_extraction.ActionExtractionConfig`, `extract_action_candidates` and `inspect_action_candidates`, composing NLP-02E quote/bracket-aware source segmentation with an explicitly supplied Unicode action-verb vocabulary. Mixed semicolon/newline/verb-led conjunction/optional verb-led comma boundaries and leading numbered/bulleted items create *candidate* actions. Missing vocabulary is an error; there is no hidden training corpus, network service or action inference for unmatched spans.
- Extracted actions use the NLP-07A `nlp-lab.procedures@1` contract with deterministic, revision-pinned IDs, original Unicode text spans, candidate review state, and independent polarity/activity/outcome/conditionality left `unknown`. No argument, temporal order or action relation is inferred from mention order. A separate checksum-bound read-only inspection artifact records matched and unmatched clauses, explicit boundary reasons, and unbalanced-context diagnostics; `strict_context` rejects unbalanced context. Improved apostrophe handling in NLP-02E to avoid treating word-internal contractions as unclosed single quotes.
- NLP_Lab v0.0.41; headless offline Python APIs only, no dependencies, filesystem writes or other repository changes. Integration with typed action/object/target and execution-state inference remains NLP-07C–E. Tests cover mixed delimiters, quote/bracket/escape protection, unicode, repeated actions, missingness, matrix source pinning and more than 10,000 candidate actions. Native procedural UI and live acceptance remain pending.

## December 21, 2026 — NLP-07C

- Added `nlp_lab.action_arguments` to enrich NLP-07A procedural artifacts, including NLP-07B candidates, with source-linked object and target argument candidates. Callers explicitly declare verbs and their target markers. The rule recognizes a leading verb after the same introductory words as NLP-07B and shields quoted and nested text.
- Multiple target markers, coordinated phrases, incomplete targets, unbalanced context and unrecognized verbs produce review statuses without invented arguments. The separate checksum-bound inspection records per-action statuses and argument IDs. Existing action IDs, source spans, relations and interpretation facets are preserved. Preannotated or reviewed actions are rejected to protect existing work.
- NLP_Lab v0.0.42. Headless, deterministic, offline API only. Rules do not establish semantic truth, execution state, temporal order or outcomes. Native procedural UI and live acceptance remain pending. Next NLP-07D parameter, quantity, condition and outcome extraction.

## December 21, 2026 — NLP-07D

- Added `nlp_lab.procedure_details` to extract source-linked parameter, quantity, condition and outcome candidates from unreviewed procedural actions using caller-declared literal cues. Multiword cues use longest-match precedence. Quoted and bracketed text is shielded, and top-level commas delimit values except between digits.
- Quantities require a complete numeric value and an optional explicitly listed, case-sensitive unit. Numeric spelling is retained as a string to avoid precision loss. Unknown units, empty values and leading cues are reported for review. Existing object/target candidates are preserved, with overlapping spans explicitly reported.
- Separate checksum-bound inspection records cue spans, argument IDs and overlap diagnostics. Corpus/selection revisions and upstream artifacts are validated. Outcome candidates do not establish success or failure, and execution and conditionality facets remain unchanged.
- NLP_Lab v0.0.43. Headless offline API, no new dependencies or writes. Native procedural UI and live acceptance remain pending. Next NLP-07E distinguishes performed, attempted, planned, negated and unsuccessful actions.

## December 21, 2026 — NLP-07E

- Added `nlp_lab.execution_states` for source-linked candidate execution facets. Explicit prefix rules distinguish planned, attempted, performed, negated, not-performed and unsuccessful mentions. Bare action verbs leave all facets unknown. An opt-in English rule set requires caller-declared action verbs and inflections.
- Prefix rules match the entire non-neutral prefix before a declared verb. Unknown prefixes and conflicting outcome cues remain reviewable. Exact NLP-07D outcome values can supply candidate outcome facets. Polarity, activity, outcome and conditionality remain independent; condition scope and execution order are not inferred.
- Added checksum-bound inspection with verb and cue spans, outcome argument references and conflicts. Original action IDs, arguments and source bindings are retained. Reviewed or previously classified actions are rejected. NLP_Lab v0.0.44, headless offline API only. Textual claims remain unverified. Next patch follows the NLP-07 roadmap.

## December 21, 2026 — NLP-07F

- Added `nlp_lab.action_terminology` for caller-declared action terminology. Explicit aliases map to stable caller-owned canonical IDs and display labels. Multiword aliases use longest-match precedence after an explicitly allowed prefix, with quoted and nested context shielded.
- Ambiguous aliases retain all alternatives for review and receive no canonical ID. Unknown wording remains unmapped. The source text, action IDs, arguments and execution facets are preserved. Previously normalized or reviewed actions are rejected.
- Added a separate checksum-bound inspection with original alias spans and alternatives, plus vocabulary and upstream revision pins in provenance. NLP_Lab v0.0.45. No automatic synonym discovery, semantic equivalence or native UI is claimed. Next NLP-07G semantic candidate grouping.

## December 21, 2026 — NLP-07G

- Added `nlp_lab.action_grouping` for candidate links between normalized actions using caller-declared weighted concept profiles and cosine similarity. Optional canonical-ID fallback links repeated terms without inventing concepts. Required argument roles and interpretation facets constrain comparisons.
- The separate grouping artifact retains source action references, shared feature contributions, similarity scores, singletons and exclusion reasons. Connected components explicitly report whether all member pairs are linked, so indirect connections remain visible.
- Source and configuration revisions are pinned and a validator recomputes the projection. Rejected and needs-review actions are excluded. No source actions are merged or reclassified. NLP_Lab v0.0.46. This is a deterministic candidate generator requiring domain review, with no learned semantic model. Dense groups can require quadratic link storage. Next NLP-07H action taxonomies.

## December 21, 2026 — NLP-07H

- Added `nlp_lab.action_taxonomy` for explicit flat categories over canonical action IDs. Categories can overlap, unassigned actions and unused terms remain visible, and rejected or needs-review actions are excluded.
- Empirical proposals use exact member sets from validated NLP-07G candidate groups. Support counts distinct source records per term, preventing repeated mentions in one record from inflating support. Indirect groups are excluded by default. Proposals retain group and record evidence and receive no automatic labels.
- Explicit approvals supply category IDs and labels before proposals become a taxonomy. Discovery and manual taxonomy validators recompute against pinned inputs. Promotion retains the discovery digest and approval list. No source actions are modified. NLP_Lab v0.0.47. Hierarchical vocabulary management follows in NLP-07I.

## December 21, 2026 — NLP-07I

- Added `nlp_lab.action_vocabulary` for reusable, versioned action category hierarchies. Nodes support multiple parents and explicit canonical action memberships. Validation rejects cycles, dangling parents and duplicate IDs. Topology and ancestor traversal are iterative.
- Validated NLP-07H flat taxonomies can be converted using explicit child/parent links. Revisions require explicit node updates when removing a referenced parent. Revision diffs and parent/source digests preserve history.
- Source-bound projections distinguish direct and inherited memberships. Counts deduplicate actions across multiple inheritance paths. Node selection supports direct or descendant-inclusive results. Rejected and needs-review actions remain unassigned.
- NLP_Lab v0.0.48. Headless offline API. No action text or execution state is modified. Next NLP-07J manual merging, splitting and correction of extracted actions.

## December 21, 2026 — NLP-07J

- Added `nlp_lab.action_review` for explicit manual merging, splitting and correction of extracted actions. Each replacement uses original Unicode source spans, optional canonical IDs and explicit interpretation facets. New argument annotations are source-bound.
- Existing arguments must be allocated once or explicitly dropped. Relations touching replaced actions require explicit removal acknowledgments. Split spans must be ordered, disjoint and inside the original action. Merged spans must cover all selected actions.
- Edits return a new procedural artifact and a checksum-bound review ledger with original and replacement actions, removed relations, reasons and optional caller-supplied reviewer ID. The input remains unchanged. The validator recomputes the transaction from the source and plan.
- NLP_Lab v0.0.49. Headless offline API. Replacements remain candidates; omitted canonical IDs and facets are not inherited. Native review UI remains pending. Next NLP-07K batch review and reusable correction rules.

## December 21, 2026 — NLP-07K

- Added `nlp_lab.batch_review` for batch accept/reject/needs-review decisions and reusable, declarative correction rules. Rules match exact case-folded, whitespace-normalized action text and/or canonical IDs. They may propose canonical IDs, interpretation facets or review decisions.
- Previews pin the source artifact and rules. Conflicting or unchanged proposals cannot be approved. Each changing suggestion requires explicit action/rule approval and a reason. Portable rulesets are versioned and checksum-validated.
- Batch output preserves action IDs, spans and relations. A separate review ledger records before/after annotations, reasons and optional reviewer ID. Relations involving rejected actions are flagged for review. Input artifacts remain unchanged.
- NLP_Lab v0.0.50. Headless offline API. Span changes and argument reallocations remain in NLP-07J. Next NLP-07L recorded action ordering and sequence reconstruction.

## December 21, 2026 — NLP-07L

- Added `nlp_lab.action_sequences` to reconstruct per-record partial orders from recorded `precedes` and `follows` relations. Accepted relations are used by default. Candidate relations require explicit opt-in.
- Topological layers preserve uncertainty. Source position only stabilizes display within a layer. A layer does not establish concurrency. Cyclic components and actions blocked downstream are reported separately.
- Ordering edges retain relation IDs and evidence. Ignored relations and excluded actions remain visible. A checksum-bound projection validator recomputes the result against the source and settings.
- NLP_Lab v0.0.51. Headless offline API. No temporal edges are inferred from mention order. Conditional, repeated and unordered structures remain NLP-07M.

## December 21, 2026 — NLP-07M

- Added `nlp_lab.procedural_structures` to project recorded conditional, repeat, unordered, concurrent and alternative relations. The projection retains source relation IDs and evidence. Review gates match NLP-07L, with explicit candidate opt-in.
- Diagnostics identify precedence cycles, conditional/repeat cycles, needs-review annotations and potential tension between recorded precedence paths and unordered/concurrent relations. Tensions include a source action path as evidence.
- A checksum-bound validator recomputes the projection from the source and sequence settings. No conditions are evaluated, repeat counts inferred or action order created from mention order.
- NLP_Lab v0.0.52. Headless offline API. Next NLP-07N action presence and frequency matrix generation.

## December 21, 2026 — NLP-07N

- Added `nlp_lab.action_matrix` for sparse per-record action presence and frequency features. Canonical IDs and measure order may be explicit. Otherwise, vocabulary is sorted from usable rows. Feature IDs are stable across matrix selections.
- Missing and unprocessed rows remain null. Observed empty and no-match rows produce zeros. Ambiguous rows and selected actions lacking canonical IDs default to null. Explicit inclusion/exclusion policies produce partial rows with coverage diagnostics.
- Review-status filtering and out-of-vocabulary counts are recorded. Counts describe selected annotations, not verified executions. Source corpus, selection, upstream artifact and settings are pinned. Validation recomputes the matrix.
- Dense materialization is explicit and supports a caller-supplied cell budget. NLP_Lab v0.0.53. Next NLP-07O action parameter and linked relational artifact generation. ML_Lab publication remains NLP-07P.

## December 21, 2026 — NLP-07O

- Added `nlp_lab.action_relations` for linked record, action, argument, parameter and relation tables. Original source references, Unicode spans, canonical IDs, review states and evidence remain available.
- Parameter rows reference argument and action IDs. Configurable parameter roles default to parameter, quantity and unit. Explicit normalized values and units are retained without conversion.
- Relation endpoints reference included actions in the same source record. Filtered actions and relations are reported separately. Each table and the bundle are checksum-pinned to the source and configuration.
- Validation recomputes the projection. NLP_Lab v0.0.54. Headless offline API. No external publication or relationship inference occurs. Next NLP-07P procedural feature integration into ML_Lab.

## December 21, 2026 — NLP-07P

- Added `nlp_lab.ml_action_transfer` for validated action presence/frequency features in the existing ML_Lab typed matrix exchange.
- Joins by original row and selected text-column IDs. Preserves original columns and rows, numeric zeros, null results, unselected cells and explicit partial states.
- Transfer audit pins the procedural artifact, matrix settings and stable feature IDs. The existing Shared exchange and optional ML_Lab read-only decoder validate the output.
- No dataset registration, activation or foreign repository writes occur. NLP_Lab v0.0.55. Next NLP-07Q complete procedural analysis workbench.

## December 21, 2026 — NLP-07Q

- Added a native Procedural Analysis workbench with explicit local rule configuration, source record inspection, action review and downloadable workbench and linked-table bundles.
- Composes candidate extraction, optional argument/detail and English execution cues, terminology normalization, recorded sequence and structure projections, action features and linked tables. Review decisions create new source-bound drafts with reviewer notes.
- Workbench validation replays the rules and review history. Local routes reject stale corpus/draft revisions and cross-origin requests. ML_Lab exchange export requires an explicitly opened ML_Lab source and selected text column.
- Native shell and Python APIs are implemented in v0.0.56. Review status is editable in the shell; span corrections, merge/split and reusable correction rules remain available through the existing Python APIs. No automatic relation inference or ML_Lab registration occurs. Browser acceptance remains pending.
- Next roadmap phase is modeling (NLP-05/06) or semantic analysis (NLP-08), according to current priority.

## December 22, 2026 — NLP-06A

- Added an optional local ML_Lab clustering bridge using the actual estimator registry and search API. No clustering algorithms are duplicated in NLP_Lab.
- Supports validated count, TF-IDF, numerical and document embedding artifacts. Joins by record ID and checks source text and selection revisions.
- Missing and zero vectors have explicit policies. ML_Lab's current metrics require dense arrays; callers supply a dense-cell budget before allocation. Search requires an explicit parameter grid.
- Results retain source-linked assignments, noise flags, excluded rows, settings, owner metrics and checksums. Validation checks alignment without refitting.
- Verified with the local ML_Lab K-Means implementation. No automatic installation, network access or dataset registration. NLP_Lab v0.0.57. Next NLP-06B document and description clustering.

## NLP-06B — Document and description clustering

- Added source-linked document cluster reports and paginated inspection, including noise and excluded records.
- Uses the NLP-06A ML_Lab bridge. Cluster IDs are run-local and do not imply semantic labels.
- Version 0.0.58. Next NLP-06C action and procedure clustering.

## NLP-06C — Action and procedure clustering

- Added action-occurrence text clustering and per-procedure canonical action frequency clustering through the ML_Lab bridge.
- Assignments retain original record IDs and action spans. Procedure vectors omit unknown or ambiguous rows.
- Version 0.0.59. Next NLP-06D hierarchical text and procedure clustering.

## NLP-06D — Hierarchical text and procedure clustering

- Added full agglomerative merge trees using the local ML_Lab estimator registry.
- Supports ward, complete, average and single linkage with explicit dense budgets.
- Tree cuts retain source record IDs; procedure trees retain action-feature provenance and source links.
- Version 0.0.60. Next NLP-06E conventional statistical topic modeling.

## NLP-06E — Conventional statistical topic modeling

- Added local LDA and NMF over source-bound sparse count matrices.
- Retains topic components, document weights, vocabulary and excluded records.
- Missing input requires an explicit policy. Empty documents remain unassigned.
- Version 0.0.61. Next NLP-06F embedding-based topic discovery.

## NLP-06F — Embedding-based topic discovery

- Added local document embedding clustering with mean vectors and cosine-ranked representative records.
- Reuses the ML_Lab clustering bridge and its explicit resource and missing-data policies.
- Candidate clusters retain run-local IDs and noise flags. No automatic semantic labels or model downloads.
- Version 0.0.62. Next NLP-06G topic interpretation and vocabulary inspection.

## NLP-06G — Topic interpretation and vocabulary inspection

- Added ranked statistical topic vocabulary and source-aligned lexical frequency reports for embedding clusters.
- Embedding reports retain document frequency, token counts and noise flags. Vocabulary inspection uses the fitted count model.
- Version 0.0.63. Next NLP-06H frequent action combinations and co-occurrence analysis.

## NLP-06H — Frequent action combinations

- Added unordered action itemsets, per-procedure support, pair confidence and lift.
- Repeated actions count once per procedure. Observed empty procedures contribute to the denominator.
- Unknown rows are excluded; partial rows require explicit inclusion. Results retain source IDs and validate against the action matrix.
- Version 0.0.64. Next NLP-06I frequent sequential pattern discovery.

## NLP-06I — Frequent sequential patterns

- Added bounded-length path discovery over recorded precedence relations.
- Counts each canonical sequence once per eligible procedure and retains action-ID witnesses.
- Excludes cyclic, ambiguous and unordered records. Mention position never establishes execution order.
- Version 0.0.65. Next NLP-06J action transition matrices and networks.

## NLP-06J — Action transition matrices and networks

- Added sparse canonical transition matrices and directed networks from recorded precedence edges.
- Counts can represent procedures or distinct action-edge occurrences. Network edges retain source relation IDs.
- Cyclic and unavailable ordering is excluded. Ambiguous analysis requires explicit inclusion.
- Version 0.0.66. Next NLP-06K conditional transition probabilities.

## NLP-06K — Conditional transition probabilities

- Added record-incidence and outgoing-edge probability views over recorded action transitions.
- Record incidence includes terminal source actions in the denominator. Branching probabilities can sum above one.
- Outgoing probabilities normalize edge occurrences per source. Both views retain source witnesses.
- Version 0.0.67. Next NLP-06L procedural variants and process discovery.

## NLP-06L — Procedural variants and process discovery

- Groups recorded precedence graphs by canonical action labels and directed edges, preserving repeated occurrences.
- Reports variant support, source record IDs and aggregate process edges.
- Explicit per-record permutation budget excludes expensive canonicalization cases with a diagnostic.
- Cyclic, ambiguous and unordered records are excluded. Version 0.0.68.
- Next NLP-06M unusual text and procedure identification.

## NLP-06M — Unusual text and procedure identification

- Added cosine distance to the corpus mean for count-vector text inspection.
- Added rare recorded procedure variant flags using the process discovery report.
- Explicit thresholds produce review candidates. Missing, empty and unsupported records are reported separately.
- Version 0.0.69. Next NLP-06N unsupervised visualization and export.

## NLP-06N — Unsupervised visualization and export

- Added source-validated transition graph projections for the Shared graph viewer and sparse matrix inspection.
- Added JSON and CSV exports for transition views and tabular projections for combinations, sequences, variants, unusual records and statistical topic weights.
- Exports return local text without writing files. Graph source mappings preserve action and relation evidence.
- Version 0.0.70. This concludes the NLP-06 patch series. Next NLP-05A annotation and classification-target management.

## NLP-05A — Annotation and classification-target management

- Added single-label and multilabel target specifications with validated parent hierarchies.
- Explicit reviewer decisions retain source IDs, text hashes, notes and unresolved/unreviewed states.
- Annotation artifacts are checksum-pinned and validated against source decisions. No implicit parent labels or training splits are generated.
- Version 0.0.71. Next NLP-05B ML_Lab supervised-learning interoperability.

## NLP-05B — ML_Lab supervised-learning interoperability

- Added explicit train/test record selection and single-label ML_Lab classification search.
- Validates annotation revisions, feature identities, disjoint splits and caller-selected dense budgets.
- Local owner search performs cross-validation on training data and reports held-out metrics.
- Multilabel targets remain available for annotation; this owner bridge currently supports single-label classification.
- Version 0.0.72. Next NLP-05C conventional text classification.

## NLP-05C — Conventional text classification

- Added count and TF-IDF classification using the local ML_Lab supervised bridge.
- Vocabulary and IDF fit only on explicitly selected training records. Held-out text is transformed with the fitted vocabulary.
- Retains fitted text model, source revisions and classification metrics. Inner cross-validation shares the training vocabulary.
- Version 0.0.73. Next NLP-05D multiclass, multilabel and hierarchical classification.

## NLP-05D — Structured classification

- Added single-label multiclass delegation and multilabel binary relevance using ML_Lab.
- Optional ancestor expansion applies to reviewed targets. Independent predictions report hierarchy violations.
- Constant training labels use explicit constant predictors. Reports include per-label F1 and micro F1.
- Source alignment, split membership and dense budgets are checked. Version 0.0.74.
- Next NLP-05E sentiment and contextual classification.

## NLP-05E — Sentiment and contextual classification

- Added configurable local phrase cues with source offsets and per-cue scores.
- Sentiment rules support explicit inverse labels, bounded negation and modifiers.
- Context cues retain their labels. Ties, insufficient evidence and missing text remain unclassified.
- Rule scores are uncalibrated. Validation checks the corpus and rule revision by recomputation.
- Version 0.0.75. Next NLP-05F action and procedure classification.

## NLP-05F — Action and procedure classification

- Added source-linked projections for action occurrences and whole procedure text.
- Added explicit unit annotations and train/test splits with ML_Lab classification.
- Count and TF-IDF models fit training units only. Units from the same source record cannot cross the split.
- Accepted actions are the default. Candidate and ambiguous inclusion require explicit settings.
- Version 0.0.76. Next NLP-05G combined textual and non-textual predictor matrices.

## NLP-05G — Combined textual and non-textual predictors

- Added explicit numeric and categorical predictor selection from a pinned ML_Lab matrix.
- Joins text cells to structured values by original row ID and verifies source text.
- Fits text vocabulary, numeric means and categorical levels on training rows only.
- Optional missing indicators and unseen-category indicators retain distinct states.
- Uses the existing ML_Lab classification bridge and structured target support.
- Version 0.0.77. Next NLP-05H relationships between extracted actions, procedures and dataset variables.

## NLP-05H — Procedural associations with dataset variables

- Added source-bound action presence and frequency associations with selected matrix variables.
- Explicit procedure memberships support group-indicator associations.
- Numeric variables use Pearson correlation. Categorical variables use Cramér's V on presence indicators.
- Pairwise missing values are excluded and contributing record IDs are retained.
- Undefined statistics remain null. Results are descriptive and do not establish causality.
- Version 0.0.78. Next NLP-05I outcome and duration modeling using combined features.

## NLP-05I — Outcome and duration modeling

- Shared combined-feature preparation between classification and regression.
- Added local ML_Lab regression search for explicit numeric outcomes.
- Added elapsed-duration targets from explicit timezone-aware ISO timestamp pairs.
- Target columns cannot be predictors. Missing selected targets and negative durations are rejected.
- Reports held-out predictions, metrics and search results with source row IDs.
- Version 0.0.79. Next NLP-05J prediction interpretation and source-text attribution.

## NLP-05J — Prediction interpretation and source-text attribution

- Added held-out interpretation for combined single-label classifiers and numeric regressors.
- Masks individual text features while retaining structured predictors and the original predicted class.
- Links vocabulary terms to all matching original text spans and reports signed score changes.
- Classification uses class probabilities when available or supported decision scores. Regression uses prediction changes.
- Feature masking does not renormalize TF-IDF or establish causal effects. Optional caller budgets reject oversized explanations.
- Version 0.0.80. Next NLP-05K classification and predictive-modeling workbench.

## NLP-05K — Classification and predictive-modeling workbench

- Added native Modeling controls for paginated source records, explicit splits and class labels.
- Added local text classification, combined classification and numeric/duration regression runs.
- Combined runs require a matching ML_Lab transfer. Optional attribution supports single-label classification and regression.
- Results include a summary and a downloadable local JSON bundle. Corpus revision changes invalidate requests.
- Version 0.0.81. This concludes NLP-05. Next NLP-09A reproducible experiment configuration.
- Local catalog, request validation and training tests passed. Browser acceptance remains unverified because the Chromium executable was missing in the test environment.

## NLP-09A — Reproducible experiment configuration

- Added source-pinned experiment plans for explicit Modeling configurations.
- Plans retain splits, target decisions, feature settings, parameter grids and configuration checksums.
- Runtime snapshots record Python, platform, local distribution versions and NLP_Lab Python source hashes.
- Preflight validates configuration without fitting. Replay rejects changed inputs and runtime drift by default.
- Added native Experiments controls to pin, load, validate, run and download plans and results.
- Runtime metadata does not guarantee bitwise reproducibility. External dependency code and hardware are not fully fingerprinted.
- Version 0.0.82. Next NLP-09B reference annotations and ground-truth dataset management.

## NLP-09B — Reference annotations and ground-truth datasets

- Added source-bound reference datasets for spans, single/multilabel decisions and numeric targets.
- Added append-only reviewer histories, explicit supersession and evidence-linked adjudication.
- Exact agreement requires the configured reviewer count. Unreviewed, pending, unresolved and disagreement states remain distinct.
- Added validated reference projections and native Experiments review, import and download controls.
- Projections can require complete annotations. Source changes and altered review histories are rejected.
- Version 0.0.83. Next NLP-09C segmentation accuracy evaluation.

## NLP-09C — Segmentation accuracy evaluation

- Added exact source-span and segment-start boundary precision, recall and F1.
- Added one-to-one boundary matching with explicit code-point tolerance.
- Supports delimiter and context-aware segmentation configurations.
- Validates candidates and reviewed reference revisions. Incomplete records can be rejected or explicitly excluded.
- Reports per-record matches, micro counts and undefined metrics as null.
- Added local Experiments controls for evaluation and JSON download.
- Version 0.0.84. Next NLP-09D entity and action extraction evaluation.

## NLP-09D — Entity and action extraction evaluation

- Added source-bound exact and intersection-over-union span matching for entities and actions.
- Added typed and span-only scoring, per-label and micro metrics, and match witnesses.
- Added explicit policies for incomplete references, unsuccessful predictions and ambiguous actions.
- Added local Experiments controls and evaluation JSON download.
- Version 0.0.85. Next NLP-09E normalization and semantic equivalence evaluation.

## NLP-09E — Normalization and semantic equivalence evaluation

- Added exact canonical-text evaluation against reviewed single-label references.
- Added source-bound explicit pair judgments and normalized exact, token Jaccard and local embedding cosine scoring.
- Added threshold-based confusion counts, accuracy, precision, recall and F1, with explicit unscorable-pair handling.
- Added local Experiments controls and JSON report downloads.
- Version 0.0.86. Next NLP-09F procedure reconstruction and sequence evaluation.

## NLP-09F — Procedure reconstruction and sequence evaluation

- Added source-bound comparison of action spans, direct precedence, implied precedence and structural relations.
- Added reversed-order counts, graph accuracy and per-record discrepancy witnesses.
- Added explicit unavailable, ambiguous and cycle policies.
- Added local evaluation controls and procedural artifact export.
- Version 0.0.87. Next NLP-09G classification and clustering evaluation through ML_Lab.

## NLP-09G — Classification and clustering evaluation through ML_Lab

- Added source-bound prediction artifacts and adapters for supervised, structured and clustering results.
- Added ML_Lab classification and external clustering metrics, per-label diagnostics and confusion counts.
- Added multilabel micro and subset metrics with explicit missing and noise policies.
- Added local Experiments evaluation and JSON downloads.
- Version 0.0.88. Next NLP-09H comparative preprocessing and representation experiments.

## NLP-09H — Comparative preprocessing and representation experiments

- Added controlled text-only classification comparisons using fixed splits, estimator settings and parameter grids.
- Added explicit normalization, morphology, count and TF-IDF variants.
- Fitted each vocabulary and IDF on training records only.
- Added baseline metric differences, source links, runtime metadata and local JSON export.
- Documented the internal cross-validation preprocessing limitation and avoided automatic holdout winner selection.
- Version 0.0.89. Next NLP-09I conventional NLP versus neural and LLM-based method comparisons.

## NLP-09I — Conventional, neural and local LLM comparisons

- Added fixed-holdout comparison of conventional and ML_Lab MLP classifiers.
- Added explicit local LLM classification request/response contracts with optional training examples.
- Added common-cohort metrics and explicit abstention handling.
- Added local Experiments controls and JSON downloads.
- Version 0.0.90. Next NLP-09J training/test separation and data leakage prevention.

## NLP-09J — Training/test separation and data leakage prevention

- Added source-bound split audits for duplicate text, group overlap, missing records and optional chronology.
- Added deterministic group-preserving split proposals and guarded modeling runs.
- Added explicit outer-fold evaluation with fold-local text vectorizers and a fixed parameter combination.
- Added local Experiments controls and JSON exports.
- Version 0.0.91. Next NLP-09K computational performance and resource benchmarking.

## NLP-09K — Computational performance and resource benchmarking

- Added isolated local benchmarks for normalization, tokenization, count, TF-IDF and text classification.
- Added warmups, repetitions, case timeouts, optional numerical thread limits and Python allocation tracing.
- Added wall/CPU timing, throughput, process peak memory and output stability reports.
- Added Experiments controls and JSON downloads. GPU probing remains disabled.
- Version 0.0.92. Next NLP-09L experiment comparison, persistence and reproducible exports.

## NLP-09L — Experiment comparison, persistence and reproducible exports

- Added local JSON and deterministic ZIP experiment bundles with canonical manifests and checksum validation.
- Added explicit atomic file persistence, no-clobber by default, and bounded archive reading with configurable byte limits.
- Added descriptive metric comparisons with explicit baselines, direction overrides and matching-context safeguards.
- Added local Experiments controls for loading JSON artifacts, comparing results and downloading JSON bundles and reports.
- Integrity checks verify content pins; scientific validity and replay require the original source and appropriate execution checks. ZIP support is available through the Python API.
- Version 0.0.93. Installed UI acceptance remains open.

## NLP-11A — Native application registration and capability descriptors

- Added PAH module and runtime package entry points with local capability descriptors.
- Added independent native loopback UI adapters and a supervisor process launch specification.
- Added `--module-manifest` and the local `/api/manifest` endpoint.
- Preserved the existing `--manifest` matrix argument. No automatic data opening, project scanning or output creation.
- Validated manifest declarations, CLI, context binding and independent local server lifecycle. PAH host registration and installed entry-point discovery remain unverified.
- Version 0.0.94. Next NLP-11B PAH_Shared Lab Workflow Rail compatibility.

## NLP-11C — Computation Lab configuration integration

- Added a versioned NLP composition configuration for workbench order, visibility and initial selection.
- Passed explicit configuration through native adapters, supervised processes and the standalone CLI.
- Added a local read-only configuration endpoint and stable configuration checksum.
- Validated configuration before server binding; separate adapter contexts retain their own configuration.
- Configuration controls navigation only. It grants no provider permissions and opens no data.
- Host-side Computation Lab wiring remains unverified. Version 0.0.96.
- Next NLP-11D — Bidirectional ML_Lab artifact interoperability.

## NLP-11D — Bidirectional ML_Lab artifact interoperability

- Added typed Shared matrix exports from native or matrix-bound NLP corpora, with optional numeric features.
- Preserved record identity, input states, feature lineage and source checksums. Original text is opt-in.
- Added local bundle persistence, source replay validation and optional real ML_Lab decoder verification.
- Added source-bound ML prediction import for supported classification and clustering results and workbench wrappers.
- Added Modeling controls for explicit matrix download and prediction import.
- ML_Lab project registration remains a separate owner operation. Raw unbound ML outputs are rejected.
- Version 0.0.97. Next NLP-11E — Shared project, dataset and scientific context integration.

## NLP-11E — Shared project, dataset and scientific context integration

- Added an immutable, versioned project/dataset/study context declaration.
- Validated corpus, selection and matrix revision pins against the active projection.
- Added explicit context receipts for supported experiment, reference, prediction and ML exchange artifacts.
- Passed context through the native adapter, supervised process and standalone CLI.
- Added local context status and artifact binding controls. No context is inferred from directory names.
- The context envelope is an NLP adapter contract. Cross-host adoption and scientific acceptance remain unverified.
- Version 0.0.98. Next NLP-11F — Standalone and hosted application parity.

## NLP-11F — Standalone and hosted application parity

- Centralized explicit native, Shared matrix and ML_Lab source opening.
- Routed CLI, native adapter and supervised process through the same server construction path.
- Added versioned host source declarations and process propagation without implicit source discovery.
- Preserved explicit CLI-only owner publication. Hosted launches do not publish data.
- Tested local standalone, adapter and supervised HTTP parity, plus Shared and ML_Lab source opening.
- Missing Shared UI dependencies now block all launch paths with a diagnostic; use --check for diagnostics.
- Version 0.0.99. Live PAH acceptance remains pending.
- Next NLP-11G — Independent instances and workspace isolation.

## NLP-11G — Independent instances and workspace isolation

- Added per-server instance and workspace identities with unique request tokens.
- Propagated explicit host identities through adapters, CLI and supervised processes.
- Rejected mismatched supervisor identities, cross-instance writes and cross-site API reads.
- Scoped adapter shutdown to the bound context when a context is supplied.
- Verified independent corpus selections and request tokens across two local instances.
- Tokens provide browser request scoping. They do not isolate hostile local processes or OS resources.
- Version 0.0.100. Live PAH workspace acceptance remains pending.
- Next NLP-11H — Large-corpus processing, chunking and resource optimization.

## NLP-11H — Large-corpus processing and chunking

- Added ordered chunk processing with plan pins for corpus revision, operation ID, configuration and chunk size.
- Added validated resumable cursors, cancellation between chunks and per-chunk elapsed time.
- A failed chunk is not yielded. Callers must persist outputs before advancing their checkpoint.
- Source corpora remain materialized in memory. No streaming ingestion, parallel workers or GPU scheduling are included.
- Integrated nonbrowser regression: 624 tests run, 2 skipped; two browser tests excluded because Chromium is unavailable. Clean baseline patch application verified.
- Version 0.0.101. Next NLP-11I — Offline execution and optional dependency isolation acceptance.

## NLP-11I — Offline execution and optional dependency isolation

- Added `python -m nlp_lab --check-offline` to run representative native checks in a fresh interpreter.
- The probe records blocked optional imports, network connection/name-resolution events and process launches. Violations remain visible if caught by the tested code.
- Checked corpus creation, tokenization, local embeddings, chunk processing and manifest discovery without Shared, ML_Lab or scientific packages.
- The diagnostic does not install packages or change the host process. Python audit hooks are not an OS sandbox and do not certify every workflow or third-party provider.
- Version 0.0.102. Next NLP-11J — Complete end-to-end procedural analysis acceptance.

## NLP-11J — End-to-end procedural acceptance

- Added a repeatable synthetic native acceptance runner covering ingestion, corpus export, irregular clause extraction, source spans, review replay, linked tables, feature missingness and reference evaluation.
- Reference clauses are explicitly declared in the fixture. The evaluation excludes missing records and includes ambiguous candidate records. The fixture supplies no precedence relations.
- Added CLI execution via `python -m nlp_lab.procedural_acceptance` with a checksummed JSON report and failure exit status.
- Optional local Shared transfer is covered by an integrated regression test. No owner publication occurs.
- Synthetic acceptance does not establish real-data accuracy, full UI acceptance or hosted installation readiness.
- Integrated nonbrowser regression: 632 tests run, 2 skipped; two browser tests excluded due to unavailable Chromium.
- Version 0.0.103. Next NLP-11K — Root-level README, USER_MANUAL and INSTALL documentation.

## NLP-11K — Root-level documentation

- Added INSTALL.md with local source/editable setup, Shared and ML_Lab requirements, diagnostics and host checks.
- Added USER_MANUAL.md with native and matrix launch examples, procedural review, export guidance and a headless example.
- Updated README.md entry points and current status while retaining historical API examples.
- Verified the native example and local diagnostic commands against the reconstructed source baseline. Live hosted acceptance remains pending.
- Version 0.0.104. Next NLP-11L — Release readiness and final regression validation.

## NLP-11L — Release readiness and regression validation

- Added a local release checker for root documentation, source/project versions, PAH entry points, packaged UI asset patterns and native assets.
- Added offline and synthetic procedural smoke checks to the report. Optional `--run-tests` runs nonbrowser regression in a child process and reports skips and exclusions.
- Reports include a checksum and return a failure exit status when a check fails. No publishing or installation is performed.
- Hosted UI, Chromium browser acceptance and scientific validation on real data remain open.
- Local release validation passed 17 checks. Integrated nonbrowser regression ran 634 tests with 2 skipped; two Chromium tests were excluded by name.
- Built the wheel locally with dependency resolution and index access disabled. Verified native assets, release checker and PAH entry points in the wheel.
- Version 0.0.105. The planned NLP-11 patch sequence is complete. Hosted and browser acceptance remain pending.
