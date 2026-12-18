# NLP_Lab — Boundary Contracts (NLP-00C / NLP-01A–E)

**Status:** Initial Python boundary contracts, source-tested against PAH_Shared 0.4.1/0.4.2 and ML_Lab 0.32.0. NLP-01A adds canonical text and corpus objects; NLP-01B adds local ingestion; NLP-01C adds an export-bound text-column selection workspace; NLP-01D adds explicit forward transfer and optional publication through ML_Lab itself; NLP-01E adds grouped documents and corpus-bound context; NLP-01F adds exact descriptive inspection of those inputs; NLP-01G adds source-bound corpus projections and explicit extraction. No NLP execution, reverse feature publication, provider discovery or runtime enforcement is implemented here. These contracts are NLP-specific and may evolve explicitly through the remaining sprints; they do not introduce a parallel generic matrix or artifact format.

## Ownership and import boundary

`nlp_lab.contracts` is standard-library-only at import. `bind_matrix_text_selection` lazily requires the actual PAH_Shared export/schema, null-encoding and snapshot-validation APIs. A missing or incompatible Shared API raises `SharedContractUnavailable`; no fallback decoder, installation or acquisition occurs. ML_Lab is not required by the NLP runtime contract. Generic matrix data, validation, exchange and reusable UI remain Shared-owned. The owner of a matrix controls resolution, authorization and publication. Neither PAH nor NLP_Lab acquires ownership of another application's state through this boundary.

## Source selection and spans

- `MatrixTextBinding` identifies the original plan owner, artifact and revision, the exported UTF-8 text SHA-256 and the manifest's **canonical JSON** SHA-256. The latter is calculated from sorted keys, compact separators, ASCII escaping and finite JSON numbers; it is not the hash of the original sidecar file bytes. Retain the complete original manifest, including transformation history, metadata, XML provenance and missing positions, alongside any downstream binding. A digest detects changes; it neither authenticates a producer nor grants access.
- `bind_matrix_text_selection(payload, column_ids=..., row_ids=..., expected_binding=...)` accepts explicit Shared `pah-shared.matrix-delimited-export@1` CSV/TSV exports with `pah-shared.matrix-null-delimited@1`. It checks the text checksum, transformation-plan identity, available text column IDs and ordered row/column selection. `row_ids=None` selects every row in the export; an explicit empty list selects none. Selection order is preserved. Unknown/duplicate IDs and changed expected bindings fail. Owner finalization in the audited ML_Lab version requires all rows; the NLP-side selection can narrow them without pretending the owner supports row subsets.
- **This is envelope/selection metadata validation, not full matrix validation.** It does not parse CSV/TSV or verify row content against missing positions. Use NLP-01B ingestion for actual Shared decoding, with UTF-8 text checksum and full exported-cell validation before scientific use. Do not treat a `TextSelection` as evidence that its cells have been decoded, authorized, or loaded. Direct construction of boundary objects is not an authorization or source validation mechanism.
- `TextSelection` pins ordered selections through a versioned selection digest. `TextCellRef` separates stable row and column IDs under the binding. The same row can contain independent text in several columns. No title or display index is a join key. IDs need not remain stable across a different source revision. The NLP-01B adapter verifies the cell actually belongs to the decoded artifact; no independent raw-file rebinding is implied.
- `SourceSpan` holds a nonempty half-open `[start,end)` interval in Python Unicode code points, with SHA-256 of the exact original text (native or matrix). `extract` detects changed text and out-of-range offsets. Never reinterpret UTF-8 byte positions or JavaScript UTF-16 indices as code-point offsets. UI conversion belongs at the interface boundary. A span does not imply segmentation accuracy, chronological action order or semantic interpretation.

## Result state and method provenance

`ResultStatus` distinguishes successful results, absent cells, nulls, empty input, valid no-match, no tokens after preprocessing, ambiguous interpretations, failed operations, unsupported inputs and records not processed. Only a scientifically valid successful no-match may later be represented as a zero feature count under an explicitly defined method. Missing/failed/unprocessed states are not zero. Original input records are implemented in NLP-01A; analytical result records and their validation remain NLP-02/07 work.

`ProviderDescriptor` declares provider ID/version, versioned NLP capability IDs (for example `nlp-lab.segment@1`), evidence kind, local or external execution mode, and optional model identity/revision/digest. `NLPProvider` is a description protocol only. `MethodProvenance` pins the exact declared capability and immutable canonical JSON settings. Provider execution, availability discovery, fitted models, split provenance, backend/device/runtime metadata and model acquisition are later work; no backend is selected here. Capability metadata cannot authorize execution. An external provider declaration is not permission, and the future execution adapter must consult PAH_Shared runtime policy immediately before external operations. No automatic fallback or provider installation.

`EvidenceKind` separates deterministic rules, statistical predictions, model interpretations and human annotations. It does not assert correctness or calibrated confidence. Later pipelines must preserve method-specific evidence and review status, including alternatives, negation and conditional/attempted/unsuccessful actions.

## NLP output descriptors

`NLPArtifactDescriptor` identifies an NLP result revision, kind, source selection digest, method provenance and payload bytes digest. Supported initial kinds distinguish scalar features, dense and sparse representations, linked annotations, procedures and analysis reports. `verify_binding` detects mismatched selection and payload bytes. It does not validate the internal scientific payload, register a dataset, publish files, write a database or prove external compatibility. The corresponding selection and original export manifest must be retained. Use Shared-compatible scalar matrices and separate linked one-to-many structures; do not flatten procedure actions into duplicated observations or silently densify sparse features. Later reverse-transfer adapters must verify row coverage, feature identities, collision policies, source revision, result statuses, scientific metadata, provenance and explicit owner-approved publication. ML_Lab external-feature joining remains pending. No new generic exchange serialization or persistence format is created here.

## Validation and limits

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH="src:$PAH_SHARED_SRC:$ML_LAB_SRC" python -m unittest discover -s tests -v
```

Use explicitly selected local source directories (`src` inside the supplied snapshots); no installation is necessary where dependencies are already available. The standalone run verifies failure with absent Shared, and the source-integrated run verifies real Shared CSV/TSV exports plus actual ML_Lab owner preview/finalization and decoding. The ML_Lab fixture explicitly declares a header (`header_mode='present'`), because automatic detection of small all-text tables is ambiguous. The test verifies source text with commas, newlines and Unicode, selected identities, spans and unchanged source bytes. The NLP-01B adapter now performs full local ingestion; the tests do not establish bidirectional interoperability acceptance. The API consumes in-memory envelopes or explicit local file pairs; scalable/file-backed parsing, corpus iteration and representations remain future sprints. No arbitrary NLP dataset or text-length ceiling is introduced, and existing Shared identity rules are retained.

Next: NLP-01H initial standalone data and corpus workbench. NLP-00D/E have delivered the native shell and runtime guards; actual provider execution and UI acceptance remain pending. No modifications to the other repositories, no network activity, no downloads.

## Original text and corpus boundary (NLP-01A)

- `NativeTextRef(source_id, revision, unit_id)` identifies a native text unit without a filesystem operation. The caller must supply an unambiguous source identity and revision; ingestion must verify these against the actual source. `SourceSpan` now supports both native references and existing `TextCellRef` objects, retaining the `cell` field for compatibility. `TextRecord.extract` checks the reference as well as the original-text digest and bounds, even if two records contain identical text.
- `TextRecord(reference, status, original_text)` preserves exact UTF-8-encodable Python strings (including whitespace, newline style, punctuation and NUL characters) with no cleaning, segmentation or coercion. `from_text` accepts only strings. `OK` requires nonempty text, `EMPTY` requires the empty string; `ABSENT` and `NULL` require no text. Whitespace-only text is not empty and analysis-result statuses are not original input states. Future ingestion must report unsupported inputs or decode failures explicitly rather than masquerading as absent/null. `record_id` is a versioned SHA-256 of the full source reference and its kind, not the text or row position; `text_sha256` is separate (including a real digest for empty strings, None for missing text).
- `TextCorpus(corpus_id, records, selection=None)` freezes ordered records and rejects duplicate revision-scoped source references. A native corpus accepts native records only; a matrix corpus requires an explicit original selection and exactly one original record per selected row/column pair in row-major selection order, including missing records. Empty row selections are valid. No implicit combining of unrelated selections, reinterpretation of row IDs across exports, grouping or coercion occurs. Separate corpora can have the same revision-scoped record IDs with different content if constructed from unverified caller input; compare content pins and require source verification in adapters. A corpus pin includes its ID, ordered record IDs, original input statuses, text hashes and optional selection digest. It is not a generic artifact format, source authentication, or permission to read data.
- These objects are immutable in-memory Python inputs. `TextCorpus.create` explicitly materializes an iterable; no streaming/file-backed persistence is claimed. No arbitrary record or text-length cap, but memory/runtime resource limits remain. NLP-01E adds grouping and associated metadata; native derived artifact binding, serialization, selection/transfer UI, sparse features and reverse joining remain future work. Existing `NLPArtifactDescriptor` is still matrix-selection scoped; it does not yet verify a native corpus. Keep the original decoded payload and manifest under the appropriate owner's control. No alternate matrix decoder or Shared-owned object introduced.
- Actual Shared CSV and TSV fixtures were decoded with Shared's own decoder and manually assembled in the new test (not a production ingestion adapter) to confirm stable identity and absent/null/empty/literal-token distinctions. NLP-01B implements this in the adapter described below. No action segmentation, semantic interpretation, chronology inference, provider execution, file I/O or network activity is performed by the corpus objects.

## Explicit ingestion boundary (NLP-01B)

- `ingest_native_bytes` and `ingest_native_file` return `NativeIngestion` with an immutable corpus, user-chosen source ID, raw-byte SHA-256 and size, revision and explicit import recipe. Revision hashes the versioned ingestion schema, raw bytes, format, encoding and layout; it is independent of the selected subset and ordering within a given layout. Native unit IDs are JSON tuples of logical record/field coordinates (zero-based row index and exact field name; whole document for text). These IDs are only meaningful under the pinned native source ID and revision. A raw-bytes hash is not source authentication. Retain the import recipe even for an empty native corpus: its corpus digest alone does not include a source reference when no records exist.
- CSV/TSV use the standard library reader, strict mode, header present, exact selected titles, equal row widths and newline preservation. No synthetic nulls or scalar conversion. Strict mode is the Python CSV dialect's validation, not a universal RFC syntax validator. JSON native inputs require an array; object mode retains missing keys versus explicit null, scalar mode permits strings/null only. Selected non-text values, duplicate JSON keys, ambiguous headers and other invalid inputs fail, rather than silently skipping records. Plain text remains one document. Only UTF-8 or explicitly BOM-consuming UTF-8-sig is supported at this stage.
- `ingest_matrix_export` and `ingest_matrix_files` verify the explicit export using the existing binding, pin a copy of its JSON manifest, decode every row/cell using Shared's actual `decode_matrix_delimited_records`, then materialize the exact ordered selection. Even invalid unselected cells cause failure. Shared checks header, layout, row count, scalar values, null token/missing position agreement; NLP retains stable `TextCellRef` identities. A sidecar file is explicitly selected, not inferred from a filename; JSON duplicate keys are rejected. Neither owner identity authenticity nor replay of transformation history is proven. No alternate matrix engine.
- Synchronous in-memory materialization; malformed input throws `ContractError` and no partial corpus is returned. Missing Shared decoder throws `SharedContractUnavailable`. Source data is never rewritten. Trusted callers choose files; this is not a web path-sandbox or access-control interface. Files must be regular files (explicit symlinks to regular files resolve normally); no discovery or acquisition. Raw native bytes and the matrix envelope are retained by the caller, rather than embedded as a second generic data artifact.
- Standard CSV field limits are elevated temporarily to a platform-supported maximum, restored on success or failure. The field limit is process-global; the adapter serializes its own readers only. File/stream chunking, general corpus GUI, durable corpus registry and scientific analysis remain pending.

## Shared matrix text selection (NLP-01C)

- `open_matrix_text_workspace(payload)` / `open_matrix_text_files(text_path, manifest_path)` consume one explicit, validated final export. They reuse the NLP-01B full Shared decoder, then project visible text-storage columns into a temporary complete Shared table snapshot and invoke `matrix_column_profile` for exact full-export statistics. Numeric and boolean storage are not coerced. A matrix without visible text has no NLP selection and fails explicitly. The profile has selection enabled but not extraction/export permission; no owner matrix is modified or re-registered.
- `MatrixTextWorkspace.available` is the original export-bound selection of all eligible cell IDs; its original owner/artifact/revision and both checksums remain authoritative for corpus references. The temporary profile has source owner `nlp_lab`, artifact ID `matrix-text-profile`, and revision equal to the canonical manifest hash (contains the export text checksum). This is a projection identifier for stale-layout detection, not an owner artifact identity. Returned profile copies and original caller dictionaries cannot mutate the opened export. Internal selected values are immutable mappings of strings or nulls; missing keys stay absent.
- `materialize(layout, corpus_id=..., row_ids=...)` accepts the Shared inspector's explicit exact shape `{source, column_ids}` and checks the projected source, eligible IDs and unique ordered row/column selections. Rows default to the entire opened export, never a displayed page. Explicit ordered subsets and empty row selections are valid in Python. No implicit selection on opening. Existing NLP-01B direct ingestion and this workspace produce identical corpora for the same selection and corpus ID.
- The native shell accepts an explicit matrix/manifest pair only through CLI startup. The actual Shared `mountMatrixColumnInspector` consumes the text-only profile and returns a proposal. The local stateless selection route revalidates against the pinned workspace and returns counts and digests; UI proposals do not persist a corpus or modify server state. No input filenames, arbitrary uploads, raw text or provider operation are accepted through the selection route. Host/origin checks limit the POST; this is not local-user authentication. It is not a hosted workspace or a bidirectional transfer mechanism.
- No parallel generic matrix/selector/profile schema is introduced. The source export remains the caller's responsibility. All imported data and text selection are synchronous and in-memory without arbitrary record-count ceilings. Chunking, corpus registration, application-to-application transfer, native text previews, richer inspection/evaluation and scientific execution are subsequent sprints.

## Explicit forward ML_Lab transfer (NLP-01D)

- `preview_ml_lab_transfer`, `ml_lab_transfer_request` and `finalize_ml_lab_transfer` reuse the real local ML_Lab owner and its Shared export request. Owner source identity, working revision, explicit recipe, ordered columns, format and all-row selection are checked. The preview is never a dataset. Exact header mode and optional collection manifest are passed to the existing owner. Runtime imports are lazy and missing/incompatible APIs or dependencies fail explicitly. No owner publication on ordinary import.
- `MLMatrixTransfer` retains an immutable captured Shared envelope and `MatrixTextWorkspace`. `payload()` returns a detached copy of the existing Shared format; no new generic exchange schema. The original manifest includes owner plan, original identities, metadata exclusions and any population-origin metadata, retained without reinterpretation. `open_ml_lab_transfer` / `open_ml_lab_transfer_files` validate a finalized ML_Lab-labelled all-row export with Shared and optionally an independent expected binding; ML itself is not imported for this portable route. It does not authenticate labels or independently replay ML-specific lineage or XML population metadata.
- `publish_ml_lab_transfer` is a distinct explicit mutation. It validates the intended transfer first, then invokes the real ML_Lab `register_owned_matrix` API, with caller-specified project/output directory and owner containment rules. It validates the published pair against the intended binding and verifies owner registration/lineage with `read_registered_matrix_binding`. `PublishedMLTransfer` retains the owner receipt and raw manifest/lineage checksums; these differ from the canonical NLP manifest hash. Post-publication validation failure retains the owner receipt and files. No foreign-feature acceptance, source mutation, direct registry access, experiment activation or NLP-created lineage. Re-finalizing a registered file establishes that artifact's distinct owner identity; never pretend the original and derived revisions are identical.
- CLI `--ml-source` requires explicit header mode and exact column names (resolved by owner preview) or explicit all-columns choice. No browser path input. Default read-only; `--ml-publish-project` is the separate opt-in owner write. The shell retains a full final export and profiles only text-eligible columns. Portable table+sidecar can also be supplied via existing `--matrix/--manifest`. No automatic transfer between active application sessions, no reverse join. Existing owner limits and semantics remain authoritative; NLP adds no arbitrary dataset limits. Current implementation is synchronous and in memory.

## Non-destructive grouping and associated metadata (NLP-01E)

- `MatrixTextWorkspace` now keeps the already Shared-decoded visible exported scalar values and actual column descriptors in immutable in-memory mappings. The text-only profile and text materialization behavior are unchanged. `associate_metadata(corpus, column_ids=...)` explicitly selects associated values (including numeric/boolean) over original selected row IDs. Verify exact selection binding, eligibility, ordered coverage through `TextCorpus`, and exact text/status against the captured workspace. Invalid or stale source refs, fabricated text with valid-looking IDs, unavailable/duplicate column IDs and unrelated corpora fail. Metadata is not sent through the existing web profile or selection route.
- `CorpusMetadata` binds an exact corpus digest, ordered declared fields, unit kind and ordered units. Matrix units are original stable row IDs, one observation per row regardless of the number of selected text columns. Native units are original record IDs; `associate_native_metadata` requires a caller-declared mapping for every record. Actual Shared column descriptors (including declared type/unit metadata) are preserved in a detached canonical JSON representation; manifest-level lineage remains with the original export. `MetadataValue` preserves original absent/null/empty/ok state and exact finite scalar without coercion. Empty is text only; 0 and False are observed values. Native fields are not inferred or verified against source file bytes. Direct constructors validate structure, not provenance authority.
- `GroupedCorpus` is an immutable ordered exact partition of existing original records with optional pinned metadata. `DocumentGroup` identity hashes grouping mode, logical key and sorted member record IDs; it is stable under permutations of the same membership but not a cross-revision/selection row key. Grouping digest binds exact corpus digest, metadata digest, canonical grouping settings, document order and member order. Logical keys must agree with original source or metadata, and a key may not be split into multiple groups. Explicit labels must be unique; every record is represented once regardless of missingness. No new source text object, concatenation or duplicate observation.
- Factories group by original record, matrix row, native source ID+revision, explicit labels and member IDs, or declared associated scalar field IDs. Metadata grouping compares exact typed canonical JSON values. Missing keys reject by default, or the explicitly chosen separate-unit policy prevents pooling unknown observations. Empty strings are legitimate distinct keys. Settings are pinned even for empty corpora. The result preserves source text and makes no claims about actual action order, segmentation, causality or scientific similarity. Grouped records and associated values can be resolved by their stable IDs; no position-based join.
- Python APIs only; no arbitrary count/length ceiling, but the entire decoded visible matrix and grouped objects reside in memory. Durable storage/serialization, native source-file metadata extraction, overlapping groups, cross-revision association, UI grouping, feature generation and reverse transfer remain distinct future work. Shared is still the sole matrix decoder and owner of generic matrix descriptors.

## Exact corpus profiling and inspection (NLP-01F)

- `profile_corpus(TextCorpus | GroupedCorpus, metadata=...)` returns a detached
  JSON-compatible `nlp-lab.corpus-profile@1` result plus SHA-256 over its
  canonical payload excluding the digest field. Corpus, selection, grouping,
  and associated metadata digests identify the exact source state; explicit
  metadata must match the corpus and any attached grouping metadata. The digest
  describes the profile, not an authority certificate or new owned artifact.
- Scope is the original observed units, not transformed text. Missing means
  absent/null; empty and Python `str.isspace()` whitespace-only are blank but
  observed. All-input denominator for both missing and blank. String length and
  distinctness include both kinds of blank, and exclude missing. No implicit
  stringification of metadata. Length units are Unicode code points, UTF-8
  bytes, and CRLF/CR/LF break counts (not semantic lines or token lengths).
  Distinctness is exact string equality; duplicates are extra observations,
  not a deduplication operation. Empty distributions return count/sum zero and
  null min/max/mean/median. These diagnostics are noninferential.
- Profiles scoped by selected column ID or native source ID+revision, and
  optional exact document ID. Matrix row and document coverage summarize
  separate units with no/partial/all missing, plus units without nonblank text.
  Metadata field state coverage counts original units once, preserving numeric
  and boolean values as observed. Shared remains authoritative for the general
  matrix profile, statistical types and decoding.
- `inspect_records` emits `nlp-lab.corpus-inspection@1` rows and exact total
  matches, explicit offset/positive page size, next offset or null, and source
  pins. Optional original-state, stable column and document filters intersect.
  Corpus order unless a document is selected, then explicit member order.
  Source references, statuses and content digests are always returned; raw
  text and associated scalar values require explicit flags. Missing text
  lengths are null. No text/metadata mutation, silent data truncation, hidden
  sampling, tokenization, action-boundary inference, durable storage or web
  exposure. Exact in-memory accumulation is bounded by available resources,
  not application-imposed count or length ceilings.

## Source-bound projection and explicit extraction (NLP-01G)

- `CorpusWorkspace` binds the original immutable `TextCorpus`, optional
  exact grouping and associated sidecar. `CorpusView` is computed from a
  canonical `nlp-lab.corpus-projection@1` recipe pinned to source corpus,
  selection, grouping and metadata. It produces a canonical `TextCorpus`
  (same logical corpus ID, selection-dependent digest) reusing original
  immutable text records. Native recipe has ordered unique record IDs;
  matrix recipe requires ordered unique original row and text column IDs,
  at least one column. All selected matrix cells are retained including
  missing. No arbitrary partial matrix, row-position association or new
  generic matrix engine. Empty record/row projections are valid.
- Selection/refinement is immutable and scoped to the current view; root
  workspace replay/restore is explicit. State, literal substring, observed
  blank/nonblank text and typed metadata predicates produce stable ID
  subsets, maintaining current order; matrix predicates select whole rows.
  No text normalization or implicit duplicate elimination. Final recipe
  stores exact ordered identities, not the interactive command history.
  Replaying on stale corpus/grouping/metadata pins rejects.
- The derived metadata sidecar uses the exact projected corpus digest and
  original fields/units in derived source order. Existing grouping retains
  relative document and member order separate from extraction order; empty
  groups are discarded and document IDs are recomputed for changed member
  sets. Metadata grouping settings and keys continue to be validated against
  the selected typed metadata. Profile and inspection consume the established
  NLP-01F interfaces on the projected corpus/grouping/sidecar.
- `build_corpus_export` explicitly materializes a detached
  `nlp-lab.corpus-extraction@1` manifest and original-record bytes in JSON or
  long-record CSV/TSV. Output order is exact corpus order; explicit status
  distinguishes absent, null and empty. JSON represents native missing as
  null plus status, delimited text uses empty field plus status. References
  include original binding/revision; manifest binds exact recipe, result
  corpus/selection pins, group identities/keys/member order, metadata types,
  selected unit values and SHA-256 of data bytes. Manifest digest is canonical
  JSON excluding its own digest field. This is an NLP extraction contract,
  not an alternate Shared matrix or a scientific feature publication.
- `write_corpus_export` only creates a new caller-chosen local directory,
  under an existing parent, with exclusively created data and manifest files.
  Manifest is written last; incomplete failures may remain for diagnosis.
  No implicit writing, registration, overwrite or source mutation.
  `verify_written_corpus_export` compares both expected files in full with
  the exact bound view (not an importer, authenticity proof or durable
  transaction). Raw values are exact, not sanitized for spreadsheet formula
  evaluation. No HTTP exposure or implicit export of unselected source
  records. In-memory execution and actual-user UI/installation remain open.
