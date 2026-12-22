# NLP_Lab

**Prepared & authored by Bryan Portillo**

Local-first scientific natural-language and procedural analysis. NLP_Lab is an independent application intended to participate in the PAH Computation Lab alongside ML_Lab and Hierarchical Modeling Lab.

**Version 0.0.105.** Native text, procedural analysis, modeling and experiment APIs are available alongside the local workbench. Synthetic procedural acceptance and local release checks are available. Hosted installation and real-data scientific validation remain open.

## Getting started

- [INSTALL.md](INSTALL.md) covers local installation, Shared and ML_Lab integration, and diagnostics.
- [USER_MANUAL.md](USER_MANUAL.md) covers the workbench, text-column selection, procedural review and exports.
- [NLP_LAB_ROADMAP.md](NLP_LAB_ROADMAP.md) tracks the remaining work.
- [NLP_LAB_PROGRESS.md](NLP_LAB_PROGRESS.md) records patch validation.

From the repository root, with Python 3.10 or newer:

```bash
PYTHONPATH=src python -m nlp_lab --check-offline
PYTHONPATH=src python -m nlp_lab.procedural_acceptance
```

Both commands print JSON and return a nonzero exit status on failure. The UI requires a compatible local PAH_Shared installation. See INSTALL.md for launch instructions.

For release validation run `PYTHONPATH=src python -m nlp_lab.release_check --root . --run-tests`.

The sections below retain the detailed API examples and patch history. Some early status notes describe the state at the time of that patch. Use the roadmap and progress ledger for current status.

## Development direction

- Analyze text columns, corpora, descriptions and irregularly recorded procedures.
- Preserve source text, record identity, ordering evidence and provenance; support review of ambiguous extracted actions.
- Exchange compatible derived artifacts with ML_Lab without requiring either GUI or PAH to run.
- Use PAH_Shared for canonical reusable objects, including the shared Lab Workflow Rail when available. PAH manages applications; it does not own reusable objects or NLP algorithms.
- Keep external communication, model acquisition and dependency installation explicit and authorized. Importing this package initiates no network operations, system discovery or analysis.

See [NLP_LAB_ROADMAP.md](NLP_LAB_ROADMAP.md) for the approved patch progression and [NLP_LAB_PROGRESS.md](NLP_LAB_PROGRESS.md) for delivery and acceptance status.

See [NLP_LAB_CAPABILITY_AUDIT.md](NLP_LAB_CAPABILITY_AUDIT.md) for verified reuse candidates, source limitations and integration gates.

See [NLP_LAB_CONTRACTS.md](NLP_LAB_CONTRACTS.md) for the source selection, provenance and provider boundaries and their validation limits.

## Foundation validation

Python 3.10 or newer. No runtime third-party dependencies are required by the core foundation. The native UI uses the local PAH_Shared assets described below.

From the repository root on Linux:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Optional local editable installation, **only if** the active environment already contains a compatible setuptools build backend and required build tooling:

```bash
PIP_NO_INDEX=1 python -m pip install --no-build-isolation --no-deps -e .
python -c 'import nlp_lab; print(nlp_lab.__version__)'
```

## Native shell (NLP-00D)

The shell requires the actual local PAH_Shared LCF-01 assets (0.4.2 or compatible successor). Apply LCF-01 to the supplied Shared checkout first. Use the already-installed Shared distribution in the active environment or explicitly select its local source, e.g.:

```bash
PYTHONPATH="src:/path/to/PAH_Shared/src" python -m nlp_lab --port 0
```

Open the printed loopback URL. The shell binds only to `127.0.0.1`; port 0 selects an available port. Ctrl+C stops it. `/health` reports shell asset readiness separately from analytical readiness, which is false at this stage. The optional `ui` extra declares the Shared dependency for packaging; no automatic installation or download is performed by the application. Without the required assets, the page reports a diagnostic rather than rendering an independent replacement rail. Without explicit matrix arguments, workbench selections are navigation only, not completed stages or executable operations. No dataset is opened by default or modified. Hosted PAH registration, scientific workflows and actual provider-specific enforcement remain pending.

## Local runtime and dependency diagnostics (NLP-00E)

Inspect the actual executing package paths, source versions, installed distribution metadata, Shared asset compatibility and inherited communication policy without starting a server:

```bash
PYTHONPATH=src python -m nlp_lab --check
```

The command exits nonzero when the required stable Shared 0.4.2–0.4.x UI or policy contract is unavailable, or when loaded and installed package versions disagree. Source-only operation with no distribution metadata is supported. A successful check is not scientific readiness, permission to communicate, or proof that two equal-version source trees are identical. Prerelease/nonstandard Shared versions need compatibility review. No automatic dependency resolution, installation or acquisition is attempted. Use the explicit local editable installation command above if needed; install Shared from its patched local checkout in the same environment.

The read-only `/health` and `/api/shell` responses expose current external-policy status; the shell displays it on startup. Reopening/reloading the page refreshes the displayed status. There is no module-specific network toggle. In managed mode, PAH's existing policy binding and inherited offline flags govern; standalone defaults to deny. Missing or incompatible Shared policy fails closed for external operations. Local provider paths do not require network permission.

Future provider adapters must use `require_local_provider` before local-only operations, `require_external_provider` immediately before every external service request, and `require_external_acquisition` separately before model/dependency downloads. Standalone external permission must be explicitly supplied by the owner to an operation (no CLI or web switch added here); it cannot override managed restrictions. These checks reuse Shared's live policy and are not reusable authorization tokens. No external backend or downloader exists yet. Third-party code is not sandboxed by this API: future adapters must enforce offline options and prohibit implicit model acquisition, remote fallback and unsolicited transfers, including retries and redirects. No OS isolation or hardware discovery is performed.

## Canonical text and corpus objects (NLP-01A)

```python
from nlp_lab.contracts import NativeTextRef, ResultStatus
from nlp_lab.corpus import TextRecord, TextCorpus

record = TextRecord.from_text(NativeTextRef("example", "r1", "001"),
                              "Check pins 1, 2, 3; then reset")
missing = TextRecord(NativeTextRef("example", "r1", "002"), ResultStatus.NULL)
corpus = TextCorpus("example-corpus", [record, missing])
assert record.extract(record.span(0, 5)) == "Check"
```

This is an in-memory example, not a file import or analysis operation. Native source IDs and revisions must be supplied by the source owner; the NLP-01B ingestion adapter below establishes source fingerprints and record identities. Matrix records instead reuse `TextCellRef` and `TextSelection` from NLP-00C. A matrix corpus requires every selected cell, including absent, null and empty cells, in explicit row-major selection order. Record identity is independent of display position or text equality but is scoped to the original source revision/export. Corpus pins also include input states, original text hashes and order. Never use a record hash alone as proof of content equality or as a cross-revision join key. Preserve the original matrix manifest alongside the corpus. See the contracts document for validation boundaries. Local import is available below; grouping, feature joining, persistence, chunked processing and text analysis remain pending.

## Local corpus ingestion (NLP-01B)

Explicitly import native data into the canonical corpus, with no Shared dependency:

```python
from nlp_lab.ingestion import ingest_native_file, ingest_native_bytes

loaded = ingest_native_file(
    "procedures.csv", format="csv", columns=["Procedure", "Notes"],
    source_id="experiment-1", corpus_id="procedures",
)
corpus = loaded.corpus
print(loaded.raw_sha256, loaded.revision, len(corpus.records))

single_document = ingest_native_bytes(
    b"check pins 1, 2; reset, then inspect",
    format="text", source_id="procedure-note", corpus_id="example",
).corpus
```

- CSV/TSV: explicitly declare format and exact ordered header titles; headers must be present and unique. Rows must match the header width. Quoted fields preserve embedded delimiters and newlines. Empty fields are empty strings; ordinary CSV/TSV cannot distinguish absent/null from empty, and literal backslash-N and backslash-E remain text. No automatic header, delimiter, missing-token or type inference.
- JSON: a top-level array of objects with explicit ordered selected keys (missing keys are absent, JSON null is null), or an array of strings/null with `columns=None`. JSON duplicate keys and nonstandard NaN/Infinity literals are rejected. Selected numbers, booleans, objects and arrays are rejected rather than stringified. Unselected fields are not included in the corpus.
- Plain text: one entire document, including original whitespace and punctuation. No splitting on commas, semicolons or newlines. UTF-8 is strict and preserves a BOM as a character; choose `encoding="utf-8-sig"` explicitly to consume a leading BOM.
- Native source IDs are caller-chosen; the adapter fingerprints the original bytes and import format, encoding and layout. Record identity uses zero-based row position and exact field key within that pinned revision; reselecting columns preserves the same record identity. Never join across file revisions by position. Retain the original file and returned import recipe. Malformed input fails atomically, with no partially returned corpus.

For a compatible, explicit PAH_Shared null-aware matrix export, use the actual installed/local Shared API:

```python
from nlp_lab.ingestion import ingest_matrix_export, ingest_matrix_files

# payload is an existing owner-finalized Shared export, not a preview.
corpus = ingest_matrix_export(
    payload, corpus_id="procedures-from-matrix",
    column_ids=["procedure-column-id"], row_ids=None,
)
# An explicitly paired local CSV/TSV and manifest can be imported instead.
corpus = ingest_matrix_files(
    "matrix.tsv", "matrix.manifest.json", corpus_id="procedures-from-matrix",
    column_ids=["procedure-column-id"],
)
```

The matrix decoder validates every exported row and column, including unselected cells, with Shared's own decoder before forming the ordered NLP corpus. Stable Shared IDs and absent/null/empty states survive; ordinary CSV never triggers this decoder implicitly. Pass `expected_binding=previous_corpus.selection.binding` to reject a changed manifest or export. Keep the original manifest/export; checksum and binding validation detect mismatches, not source authenticity or authorization. No ML_Lab import dependency is required. The tested owner export path is not yet an interactive transfer or a reverse join.

These are synchronous, in-memory APIs, not GUI or persistent corpus management. The Python standard CSV reader uses strict mode and a temporary platform field-size limit rather than its small default. That limit is process-wide: NLP serializes its own parsing and restores the previous value, but independent CSV callers are not synchronized. No artificial row/field ceiling, automatic dependency acquisition, source mutation, or external communication. NLP-01C adds the Shared matrix selection integration below; subsequent phases handle transfer, general corpus inspection, segmentation and scientific features.

## Select text columns from a Shared matrix (NLP-01C)

Open a **finalized, null-aware** Shared export and its explicit JSON manifest when launching the local shell:

```bash
PYTHONPATH="src:/path/to/PAH_Shared/src" python -m nlp_lab \
  --matrix /path/to/matrix.tsv --manifest /path/to/matrix.tsv.matrix.json
```

Open the printed loopback URL and select **Data & Corpus**. The panel uses PAH_Shared's actual column inspector, not a second matrix editor. It shows exact full-export profiles for visible columns with text storage. Search, filter, select and order columns, then click **Use proposed column layout**. Nothing is selected by default. The displayed last-validated corpus digest and count refer only to that explicitly applied proposal, not subsequent unsubmitted edits. The browser request materializes a temporary corpus over all exported rows and returns a summary, not raw text, an active registered dataset, or a persisted artifact. Returning to the workbench retains the current client-side proposal while that page is open; reloading the page resets it.

Headless operation also supports an explicitly ordered row subset:

```python
from nlp_lab.matrix_selection import open_matrix_text_files

workspace = open_matrix_text_files("matrix.tsv", "matrix.tsv.matrix.json")
profile = workspace.profile()
print([(c["column_id"], c["title"]) for c in profile["columns"]])
proposal = {"source": profile["source"], "column_ids": ["procedure-column-id"]}
corpus = workspace.materialize(proposal, corpus_id="procedures")
# Or pass row_ids=[...] explicitly to select/reorder known stable row IDs.
```

A workspace holds one validated export in memory; opening another revision requires a new workspace. The actual original matrix binding is preserved in the corpus, and the inspector's derived source revision is the manifest hash. Changed exports reject old proposals. Numeric and boolean storage columns cannot be selected or coerced to text. All columns, including unselected ones, are validated by Shared before profiling. Missing input states and source character offsets are preserved. Text storage is not evidence of a scientific free-text role: choose relevant fields explicitly.

The optional HTTP panel is a local, read-only validation interface for the explicitly opened matrix; its selection POST checks Host and same Origin and takes only the Shared layout, never dataset paths, raw rows or commands. The shell holds aggregate metadata in memory and has no local-user authentication, so use it only on a trusted local machine. Files are never changed. This panel itself does not invoke ML_Lab, discover files, persist a corpus or run NLP analysis. NLP-01D adds explicit owner transfer at startup below. CLI pair opening and headless materialization work independently of PAH's orchestration.

## Transfer a matrix from ML_Lab (NLP-01D)

There are two local forward-transfer paths. Neither requires PAH or ML_Lab's GUI to run.

**Open a source through the actual ML_Lab owner** (local ML_Lab and its existing dependencies are required). From the NLP_Lab repository root:

```bash
PYTHONPATH="src:/path/to/PAH_Shared/src:/path/to/ML_Lab/src" \
  python -m nlp_lab --ml-source /path/to/collected.csv \
  --ml-header-mode present --ml-column Procedure --ml-column Notes
```

Repeat `--ml-column` for exact case-sensitive column titles in the desired transfer order, or explicitly choose `--ml-all-columns`. Names are resolved to stable IDs in the actual owner preview; the owner replays against its current pinned revision. `--ml-header-mode` is required: choose present, absent or explicit auto. For a previously registered matrix choose present. For an XML collection use the owner-supported collection manifest (`--ml-collection-manifest /path/to/collection.json`) where needed; ML_Lab owns companion resolution and verification. The audited owner finalizer includes all source rows; NLP-side row subsets are selected after finalization, never by mistaking the owner's preview page for a complete matrix. Select text fields in Data & Corpus after the local URL opens. This route is read-only by default and retains the complete final Shared envelope in memory while the shell runs.

**Optionally publish an explicit portable artifact** via the existing ML_Lab owner register API: append `--ml-publish-project /path/to/project` to the same command. This publishes a new owner-managed dataset, Shared matrix manifest and ML_Lab provenance companion under the existing project owner output location (`analysis/data/derived/matrix-…/`). It does not activate an ML_Lab experiment or write to its internal store. The CLI prints the actual owner receipt including the dataset and manifest paths. No owner publication is called without this option. `--ml-format csv` or `tsv` selects the transfer format (default tsv). The adapter verifies the intended binding before publication, then verifies the resulting pair and owner lineage. A downstream verification failure preserves the published owner artifact and reports its receipt rather than deleting it.

If you already finalized/downloaded a null-aware matrix or published one in ML_Lab, you can instead open its existing table and matching manifest with `--matrix` and `--manifest` as in NLP-01C. This requires only local PAH_Shared, not ML_Lab. Retain the original manifest and any provenance companion. Portable reopening checks the Shared text/manifest binding, not authenticity or the live owner lineage.

The Python API allows an explicitly transformed owner preview, exact finalization plan and selected row IDs for the NLP corpus:

```python
from nlp_lab.ml_transfer import (
    preview_ml_lab_transfer, ml_lab_transfer_request, finalize_ml_lab_transfer,
    open_ml_lab_transfer_files,
)

preview = preview_ml_lab_transfer("collected.csv", header_mode="present")
procedure_id = next(c["id"] for c in preview["columns"] if c["title"] == "Procedure")
request = ml_lab_transfer_request(preview, column_ids=[procedure_id], format="tsv")
transfer = finalize_ml_lab_transfer("collected.csv", request, header_mode="present")
workspace = transfer.workspace
corpus = workspace.materialize(
    {"source": workspace.profile()["source"], "column_ids": [procedure_id]},
    corpus_id="procedures",
)
# transfer.payload() is an independent copy of the existing Shared envelope.
# To pin an explicitly reopened portable pair:
# reopened = open_ml_lab_transfer_files(table_path, manifest_path,
#                                       expected_binding=transfer.binding)
```

The optional live owner APIs were source-tested against ML_Lab 0.32.0 / PAH_Shared 0.4.2. No ML_Lab dependency is added to NLP's core package. There is no automatic installation or remote request. Captured source labels and checksums are not authentication, and an original raw export's binding is not the distinct identity of a newly registered matrix file. If you want the registered file's current owner identity, reopen that file through the live owner and explicitly finalize it again.

This is forward-only transfer. NLP feature joining, reverse transfer, automatic PAH/GUI handoff, durable corpus registration, scientific analysis and file-backed chunking remain later sprints.

## Document grouping and associated metadata (NLP-01E)

A document is an ordered group of references to original text records, never a concatenated string or a new observational row. Grouping does not split procedures on commas or other punctuation, infer chronological action order, remove repeated text, or relabel missing text as zero. Original records, spans and source IDs remain unchanged. All grouping modes require an exact partition of the original corpus, including absent/null/empty records.

For an opened Shared export or ML_Lab transfer, include the desired metadata columns in the explicit original matrix export. The text inspector still lists only text-storage columns; `workspace.metadata_columns()` separately exposes the actual visible column descriptors, including numeric and boolean fields. Select metadata by their stable column IDs, not by title matching or position:

```python
from nlp_lab.documents import group_by_matrix_row, group_by_metadata

# workspace is the MatrixTextWorkspace from NLP-01C or transfer.workspace from NLP-01D.
profile = workspace.profile()
corpus = workspace.materialize(
    {"source": profile["source"], "column_ids": ["procedure-id", "notes-id"]},
    corpus_id="procedures",
)
print(workspace.metadata_columns())
metadata = workspace.associate_metadata(corpus, column_ids=["batch-id", "result-id"])
documents = group_by_matrix_row(corpus, metadata=metadata)
batches = group_by_metadata(corpus, metadata, field_ids=["batch-id"], missing="separate")
for document in batches.documents:
    records = batches.records_for(document.document_id)
    for record in records:
        context = batches.metadata_for_record(record.record_id)
        # context is a mapping of field IDs to immutable MetadataValue objects.
        print(record.reference.row_id, record.original_text, context["result-id"])
```

Metadata is captured once per selected original matrix row (not a duplicated observation per text column). The association verifies the exact export binding, original text, input state and selected stable identities. It preserves the exported column descriptors (e.g. storage kind, declared statistical type, unit), scalar values and absent/null/empty distinctions. Manifest-level lineage and population metadata remain with the original export. No fields are implicitly included. No numeric or boolean coercion, row-position join, source mutation or second matrix engine.

Other grouping APIs:

- `group_by_record(corpus)`: one document per original source text record.
- `group_by_matrix_row(corpus)`: one document per source row, including its selected text columns.
- `group_by_native_source(corpus)`: group native units by the original source ID **and revision**.
- `group_explicit(corpus, groups=[("label", [record_id, ...]), ...])`: exact user-specified partition and order. No duplicate labels, unknown/missing records or overlapping membership.
- `group_by_metadata(corpus, metadata, field_ids=[...], missing="error")`: group by exact typed scalar key(s), in first-observed corpus order. By default reject an absent/null key; `missing="separate"` keeps each such source unit separate, retaining its missing state. Empty text is a distinct valid grouping key. Integer and floating representations are deliberately distinct; no inferred numerical bins or semantic clustering.

Native records support explicitly caller-declared context keyed by record ID (not automatic source-file metadata extraction):

```python
from nlp_lab.metadata import MetadataField, associate_native_metadata
from nlp_lab.documents import group_by_metadata

# native_corpus is a TextCorpus from native ingestion.
context = associate_native_metadata(
    native_corpus,
    fields=[MetadataField("batch", "Batch", "text")],
    by_record={r.record_id: {"batch": "A"} for r in native_corpus.records},
)
documents = group_by_metadata(native_corpus, context, field_ids=["batch"])
```

Provide one explicit mapping per native record. Omitted field means absent; None means explicit null. Caller-supplied native values are not verified against original file bytes. In both paths the metadata sidecar binds to the exact corpus digest and ordered units. Document IDs bind grouping mode, logical key and member record identity set (invariant to member reordering, changed if membership changes); grouping digest binds the entire ordered layout, original corpus digest, associated metadata digest and grouping settings. Use the original row/cell IDs and revision for cross-module joins, not a document ID.

This is a headless, in-memory layer. The native shell does not expose these new associated values or grouping operations yet. No automated segmentation, persistent corpus registry, automatic native metadata extraction, overlapping grouping, or cross-revision join. NLP-01F adds the headless corpus inspection API described below; NLP-01G adds the projection/export API below; NLP-01H handles the fuller workbench.

## Corpus inspection and text profiling (NLP-01F)

Use the original corpus from native ingestion or a Shared matrix selection, with
optional associated metadata and/or the document groups from NLP-01E:

```python
from nlp_lab.profiling import profile_corpus, inspect_records
from nlp_lab.contracts import ResultStatus

# A TextCorpus or GroupedCorpus, not a pandas frame or a new matrix.
report = profile_corpus(corpus)
print(report['overall'])
print(report['by_matrix_column'])
print(report['matrix_row_coverage'])

# Missing original cells, in stable source order. Page size is not a data limit.
page = inspect_records(corpus, statuses=[ResultStatus.NULL, ResultStatus.ABSENT],
                       offset=0, page_size=100)
# Explicitly request original source content when needed.
detail = inspect_records(corpus, offset=0, page_size=10, include_text=True)

# With a GroupedCorpus that already carries associated metadata:
group_report = profile_corpus(grouped)
if grouped.documents:
    document = inspect_records(grouped, document_id=grouped.documents[0].document_id,
                               include_text=True, include_metadata=grouped.metadata is not None)
```

- Counts preserve original `ok`, `absent`, `null` and `empty`. Whitespace-only
  strings are observed (not null); blank combines empty and whitespace-only.
  Missing and blank rates use all inputs in the reported scope, and an empty
  denominator returns null.
- Exact distinct/duplicate string counts include empty and whitespace strings;
  absent/null do not contribute. Unicode code-point lengths, UTF-8 bytes, and
  CR/LF line-break counts (CRLF once) report count, sum, min, max, mean and
  median. No trimming, case folding, Unicode normalization, tokenization or
  guessed splitting of inconsistent procedure delimiters. No implying that
  text equality or length is semantic similarity.
- Full corpus and per selected matrix column or native source/revision;
  optionally per explicit document. Matrix-row and document coverage count
  units with no, partial, or complete missingness and separately units with
  no nonblank text. Associated field state counts use one observation per
  metadata unit (matrix row or native record), not one per selected text cell.
  Numeric zero and boolean false stay observed.
- Report and page retain exact corpus, selection, grouping and metadata pins.
  A profile has a canonical content digest; returned dictionaries are detached,
  not mutable source data. Pages preserve original record IDs, source refs,
  cell state and content hashes; a document filter uses its member order.
  `next_offset` is null at the end. Raw values are opt-in; no new HTTP route.

These are synchronous, in-memory exact statistics; large corpora and many groups
consume memory. No arbitrary record or text ceiling is imposed. Shared remains
the generic matrix profiler; NLP-01F only describes selected text inputs and
associated-state coverage. Interactive inspection and actual preprocessing,
including procedure action segmentation and review, remain later patches.

## Non-destructive corpus manipulation and export (NLP-01G)

The same original native or matrix corpus (optionally grouped and associated
with typed metadata) can be explored and extracted without editing source text.

```python
from nlp_lab.corpus_workspace import open_corpus_workspace
from nlp_lab.corpus_export import write_corpus_export, verify_written_corpus_export
from nlp_lab.contracts import ResultStatus

workspace = open_corpus_workspace(corpus)
full = workspace.full_view()

# Native corpus only: explicitly choose an ordered subset of original IDs.
if full.corpus.selection is None:
    subset = full.filter_records(statuses=[ResultStatus.OK], blank=False)
    ordered = subset.select_records([r.record_id for r in reversed(subset.corpus.records)])
else:
    # Matrix corpus only: explicitly choose rows and columns by stable ID.
    selection = full.corpus.selection
    subset = full.filter_matrix_rows(selection.column_ids[0], statuses=[ResultStatus.OK])
    ordered = subset.select_matrix(column_ids=list(reversed(selection.column_ids)))

# Inspect the current projection; restore from workspace.full_view() anytime.
print(ordered.profile()['overall'])
print(ordered.inspect(page_size=10))
replayed = workspace.replay(ordered.recipe())

# Explicitly choose a NEW output directory under an existing local parent.
artifact = write_corpus_export(replayed, 'exports/my-corpus', format='json')
verify_written_corpus_export(replayed, 'exports/my-corpus', format='json')
```

- `select_records` and `select_matrix` take unique stable identities in the
  desired output order. Native selections may be arbitrary; matrix selections
  must retain a complete rectangle and at least one selected text column.
  Empty row/record selections are valid. The original corpus and source
  bindings never change. Omitted matrix axes preserve current order. To restore
  excluded records, reopen the original view or replay its exact recipe.
- `filter_records` and `filter_matrix_rows` intersect caller-specified original
  input states, case-sensitive literal substring and observed blank/nonblank
  criteria. Matrix filters keep entire rows using one explicitly selected text
  column. Missing text is never treated as a blank or nonblank string.
  `filter_metadata(field_id, statuses=..., equals=...)` uses exact typed scalar
  equality and/or original states, preserving current unit order. For associated
  null/absent use explicit states; 0, False, empty and 1 versus 1.0 are not coerced.
- The recipe records exact final ordered source IDs and original corpus,
  selection, grouping and metadata digests. It is a reproducible projection,
  not a history of every exploration click or an inferred filter recipe.
  Retained records keep their original identities, text, hashes and spans.
  Metadata is subset/reordered by source unit, never by row position. Existing
  groups retain independent relative document/member order; empty groups
  disappear and groups with changed membership acquire new document IDs.
  No regrouping, text editing, deduplication, normalization or action splitting.
- Choose `json`, `csv` or `tsv`. Each **bundle** has `records.<format>` and
  `manifest.json` (written last). Records are in final corpus order and include
  source references, record/document IDs, exact status, original text and hash.
  The manifest carries original and projected pins, recipe, data checksum,
  original/projected group identities, typed metadata field descriptors and
  selected unit values. These are NLP long-record extracts, **not** Shared
  DataMatrix exports or ML feature artifacts. Keep both files. Delimited
  missing/empty text is physically empty, disambiguated by the status column;
  literal escape-looking strings are preserved. Because raw text is not
  altered or escaped for spreadsheet formulas, use JSON or text-only import
  rather than opening untrusted CSV/TSV text as executable spreadsheet formulas.
- Export contains selected original text and any associated metadata/group
  keys in full. No implicit export or owner publication. Build in memory with
  `build_corpus_export(view, format=...)`; explicitly write only to a new
  directory (create the parent yourself). Existing output paths reject; a
  failed write may leave incomplete files for diagnosis. Source-relative
  verification requires the exact view and compares both bundle files.
  This is not an artifact registry, portable bundle reimport or proof of
  authority; reverse feature transfer remains in later sprints.

Current APIs are synchronous and in-memory. No imposed corpus or text size
limit, hidden sampling, hosted UI or new web routes.

### Standalone Data & Corpus workbench (NLP-01H)

Start with an explicit local file (no directory discovery or uploads):

```bash
PYTHONPATH=src python -m nlp_lab --native-file /path/to/procedures.csv --native-format csv --native-column Procedure --port 8766
```

For a Shared matrix export, use `--matrix /path/to/export.tsv --manifest /path/to/export.matrix.json` and apply a text-column layout in the Shared inspector. The native workbench then provides a paginated original-text inspection, exact corpus profile, literal substring filter (non-destructive), and explicit JSON export-bundle download. The browser never writes back to ML_Lab. This is an initial workbench: grouping controls, advanced filters, disk export and NLP algorithms remain future work.

### Configurable text normalization (NLP-02A)

```python
from nlp_lab.normalization import NormalizationConfig, normalize_corpus
view = normalize_corpus(corpus, NormalizationConfig(unicode_form='NFC', case='casefold', newline='lf'))
```

The default configuration is an identity transform. The result is a detached, provenance-pinned view; original source records, missing-value states and matrix bindings are unchanged. Unicode normalization and case folding can change character offsets, so source-span alignment is not inferred. No segmentation or persistent export is performed.

### NLP-02B: opt-in source-aligned tokenization

`nlp_lab.tokenization` provides `TokenizationConfig`, `tokenize_text`, and
`tokenize_corpus`. Choose `level="word"`, `"sentence"`, or `"paragraph"`.
Each token contains the exact original text and Python Unicode codepoint
`start`/`end` offsets (end exclusive). Word punctuation retention and newline
sentence splitting are optional. Missing, null, and empty inputs return no tokens
without losing their original states. Results pin corpus and configuration
digests. This is heuristic tokenization, **not** action segmentation, language
identification, or a promise of normalized-to-original offset alignment.
No external model, network access, or file mutation is involved.


### NLP-02C: explicit literal and regex segmentation

`nlp_lab.segmentation` exposes `SegmentationConfig`, `segment_text`, and
`segment_corpus`. The default is a literal newline delimiter; regex matching
requires `mode="regex"`. Optional delimiter retention, empty segments,
trimming and limited regex flags are explicit. Each result has original
Unicode codepoint offsets and a segment/delimiter kind. Missing values retain
their original states. Zero-width matches are rejected, including those that
only occur in the input. Corpus results include source and configuration
checksums. These are user-defined boundaries, **not** inferred procedural
actions or normalized-text source offsets. No source writes or network access.

### NLP-02D: heuristic clause/action boundary candidates

`nlp_lab.action_boundaries` exposes `ActionBoundaryConfig`, `identify_action_boundaries`,
and `identify_corpus_action_boundaries`. Semicolon/newline boundaries are explicit.
Conjunction candidates (`and`, `then`, `next`, etc.) require a following word
from an **explicit caller-provided** action vocabulary by default. No dictionary
is silently inferred, and all outputs are *candidates*, not verified actions.
The original text and Unicode character spans are preserved; results are detached
and revision-pinned. No automatic pipeline, ML model, file rewrite or network access.

```python
from nlp_lab.action_boundaries import ActionBoundaryConfig, identify_action_boundaries
config = ActionBoundaryConfig(action_verbs=('close', 'verify'))
clauses = identify_action_boundaries('open valve and close valve; verify pressure', config)
```

### NLP-02E: context-sensitive irregular-description segmentation

`nlp_lab.context_segmentation` provides `ContextSegmentationConfig`,
`segment_irregular_text` and `segment_irregular_corpus`. Explicit semicolons
and newlines are recognized outside quoted, bracketed and escaped regions.
Optional conjunction splitting requires an explicit verb vocabulary; unbalanced
contexts produce diagnostics and may be rejected with `strict_context=True`.
All segments are **heuristic candidates** with exact original-text codepoint
spans; no actions are verified or executed. Input corpora are never modified.

```python
from nlp_lab.context_segmentation import ContextSegmentationConfig, segment_irregular_text
config = ContextSegmentationConfig(action_verbs=('inspect',), split_conjunctions=True)
result = segment_irregular_text('open "valve; A"; inspect lens', config)
```

### NLP-02F: morphology and stop words

`nlp_lab.morphology` exposes `MorphologyConfig`, `transform_tokens`, and `transform_corpus`. Defaults preserve every word token. `mode="english_suffix"` is a conservative English suffix heuristic, **not** Porter stemming or linguistic lemmatization. `mode="dictionary"` uses explicit `lemmas=(("mice", "mouse"),)` entries. `stop_words=("and",)` marks matches by default; `stop_word_policy="exclude"` removes them only from the detached derived view. Original codepoint offsets and source records are retained. No automatic language detection or downloads.

### NLP-02G terminology dictionaries

Use `nlp_lab.terminology.TermEntry`, `TerminologyConfig`, `annotate_terms` and `annotate_corpus` for explicit, opt-in terminology and abbreviation annotations. Each entry supplies a surface, canonical label, `term` or `abbreviation` category, and optional domain. Matching preserves exact original codepoint spans and text; canonical labels are derived annotations only. Overlapping matches resolve deterministically by earliest start and longest match; ambiguous duplicate surfaces are rejected. No automatic language/domain inference or source rewriting.

### NLP-02H segmentation inspection and manual batch review

Use `nlp_lab.segmentation_review.inspect_segments(corpus, offset=0, limit=50)` for paginated read-only candidate inspection. Use `review_segments(corpus, accept_record_ids=(...), reject_record_ids=(...), corrections=(SpanCorrection(record_id, ((start, end), ...), note),))` to produce an immutable-source review artifact. Corrected spans are original Unicode codepoint offsets, ordered and nonoverlapping. Omitted records remain pending. No text rewriting, inferred action approval, UI review panel or external communication.

### NLP-02I reusable preprocessing pipelines

`nlp_lab.pipeline.PipelineStep`, `PipelineConfig` and `run_pipeline` compose explicit, named normalization, tokenization, segmentation and morphology stages. Steps execute in order. Only normalization modifies the detached derived text; other stages annotate the current text. Each stage records input/output SHA-256, annotation offsets relative to its input, and a provenance digest. After any text-changing normalization, annotations are explicitly marked `derived_text` rather than falsely claiming original source offsets. Source records and missingness are unchanged. No I/O, model downloads or implicit external dependencies.

```python
from nlp_lab.pipeline import PipelineStep, PipelineConfig, run_pipeline
from nlp_lab.normalization import NormalizationConfig
from nlp_lab.tokenization import TokenizationConfig
recipe = PipelineConfig((
    PipelineStep('lowercase', 'normalize', NormalizationConfig(case='lower')),
    PipelineStep('words', 'tokenize', TokenizationConfig(level='word')),
))
result = run_pipeline(corpus, recipe)
```

### NLP-03A lexical profiling (Python API)

`from nlp_lab.lexical_profile import LexicalProfileConfig, profile_lexical_corpus`

Call `profile_lexical_corpus(corpus, LexicalProfileConfig(casefold=True))` with a canonical `TextCorpus`. The result is a detached dictionary containing `summary`, `records`, revision identifiers, and `result_sha256`. Missing records have `metrics=None`; empty and whitespace-only observed records remain counted. Tokens use deterministic Unicode-aware word heuristics; lexical counts are descriptive, not a fitted vocabulary or vector representation. No UI controls are added by this patch.

### NLP-03B vocabulary and frequency analysis (Python API)

```python
from nlp_lab.vocabulary import VocabularyConfig, build_vocabulary
result = build_vocabulary(corpus, VocabularyConfig(casefold=True, min_term_frequency=1))
for entry in result['terms']:
    print(entry['term'], entry['term_frequency'], entry['document_frequency'])
```

This is an immutable, revision-pinned descriptive vocabulary, not a fitted vectorizer. Document frequency counts observed records (including empty records in the denominator), not inferred document groups. Filtering never modifies source records.

### Word and character n-grams (NLP-03C)

Use `nlp_lab.ngrams.extract_ngrams(text, NgramConfig(...))` for exact original-text spans, or `extract_corpus_ngrams(corpus, config)` for record-aligned n-grams and frequency summaries. `mode="word"` reuses the existing heuristic tokenizer; `mode="character"` operates on Unicode codepoints rather than grapheme clusters. Configurable `min_n` and `max_n` are inclusive. These are descriptive features, not a fitted vectorizer. Original corpus text is never modified.

### NLP-03D sparse count vectorization (Python API)

```python
from nlp_lab.count_vectorization import CountVectorizerConfig, fit_count_vectorizer, transform_count_corpus
model = fit_count_vectorizer(training_corpus, CountVectorizerConfig())
counts = transform_count_corpus(other_corpus, model)
```

Vocabulary is fitted on the explicit training corpus only, sorted lexically and revision-pinned. Sparse `rows[].entries` contain `[term_id, count]` pairs, sorted by term ID. Missing rows have `entries=None`; observed empty rows have `entries=[]`. Unknown terms are counted but never added during transform. No dense allocation, external dependencies, implicit ML_Lab write-back or source mutation.

### NLP-03E sparse TF-IDF (Python API)

`nlp_lab.tfidf` provides `TfidfConfig`, `fit_tfidf`, `transform_tfidf` and
`fit_transform_tfidf`. Fit on training records only; transform reuses frozen
lexical term IDs and IDF weights. `smooth_idf` defaults to true, `norm` to
`l2`; optional sublinear term frequencies and `none`/`l1` normalization are
available. Missing/null rows remain `None`, observed empty rows remain `[]`.
Weights are sparse floats and are not ML_Lab DataMatrix exports.

### NLP-03F numerical representation contracts

Use `nlp_lab.representations.validate_representation`, `as_sparse` and `as_dense` to validate and explicitly convert count/TF-IDF outputs. Missing rows remain `None`, while observed empty rows become zero vectors. Dense conversion is opt-in; pass `max_cells` to enforce a caller-selected allocation budget. Result checksums are recalculated and original matrices are unchanged.

### NLP-03G: reusable fitted models

Use `nlp_lab.fitted_models.save_fitted_model(path, model)` to persist a fitted count or TF-IDF model as local JSON. It refuses to overwrite by default; pass `overwrite=True` explicitly to replace. Use `load_fitted_model(path)` to verify and reload, then `transform_with_fitted_model(corpus, model)` on a new corpus. Training vocabulary and IDF remain fixed. Paths are local; no model download or network communication occurs.

### NLP-03H — Offline embedding providers

`nlp_lab.embeddings.LocalWordEmbeddingProvider` accepts explicitly supplied word-to-vector mappings. `embed_text` and `embed_corpus` produce word-level, sentence-level or document-level results; sentence and document vectors use mean pooling of matching vectors, with token coverage, original text spans and SHA-256 integrity metadata. Missing data and unknown words remain distinguishable from observed zero vectors. This provider does **not** bundle a pretrained semantic model or download one.

### NLP-03I — Representation inspection and comparison

Use `nlp_lab.representation_inspection.inspect_representation(artifact, offset=0, limit=100)` for read-only per-row metrics and chart-ready series. `compare_representations({"counts": count_artifact, "tfidf": tfidf_artifact})` compares artifacts from the same corpus revision and record-ID set. Both verify source checksums, preserve missing-versus-zero distinctions, and avoid densification of sparse inputs. These are descriptive diagnostics, **not** embedding-quality evaluations. An interactive graphing interface remains pending.

### NLP-03J — Explicit ML_Lab feature transfer (Python API)

`nlp_lab.feature_transfer.build_ml_feature_transfer` takes an **original, verified**
`MLMatrixTransfer` from `ml_transfer`, its selected `TextCorpus`, and a fitted
count/TF-IDF, canonical sparse/dense, or **document-level** embedding artifact.
The caller must specify `text_column_id` to select exactly one source text
column. Feature rows are joined by immutable source row IDs, not by list order;
source revision, selection, original text states, and model results are rechecked.
A different corpus revision or a mismatched/forged text cell fails closed.

```python
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.feature_transfer import (
    build_ml_feature_transfer, feature_labels_from_fitted_model,
    write_ml_feature_transfer, open_ml_feature_transfer,
    verify_ml_lab_feature_decode,
)
# transfer = an explicitly opened or finalized original ML_Lab transfer
# corpus = transfer.workspace.materialize(..., corpus_id=..., row_ids=...)
model, counts = fit_transform_count_corpus(corpus)
result = build_ml_feature_transfer(
    transfer, corpus, counts, text_column_id='selected-source-column-id',
    feature_prefix='nlp_count',
    feature_labels=feature_labels_from_fitted_model(model, counts),
)
decoded = result.verify()             # Real PAH_Shared typed decoder
owner_data = verify_ml_lab_feature_decode(result)  # Optional local ML_Lab decoder
write_ml_feature_transfer(result, '/explicit/new/output-directory')
reopened = open_ml_feature_transfer('/explicit/new/output-directory')
```

The three-file bundle contains `matrix.tsv` (or `.csv`),
`shared_manifest.json`, and `nlp_feature_provenance.json`. The Shared manifest
MUST be kept with the text to correctly reconstruct **absent**, **null** and
**observed zero** cells. An ordinary CSV/TSV reader cannot infer that meaning.
Unselected source rows retain absent feature cells, missing text produces null
feature cells, and an observed document with no matching embedding vectors is
explicitly marked unavailable in the provenance. Sparse zeros become actual
zeros when the caller explicitly requests a wide output.

`verify_ml_lab_feature_decode` uses ML_Lab's existing local, read-only Shared
exchange decoder. It **does not** register the result as an owned ML_Lab matrix,
install or fetch dependencies, change the active dataset, or silently overwrite
original data. Adoption through a verified, authorized owner publication path
and native UI still require separate work. `max_materialized_cells` is an
optional caller-defined resource budget; there is no baked-in size ceiling.

### NLP-04A — Explicit linguistic provider contracts (Python API)

`nlp_lab.linguistic_providers` defines versioned request, response and analysis
artifacts for POS tagging, dependency parsing, phrase extraction, general or
domain NER, and contextual expression detection. It does **not** implement any
of these linguistic algorithms or supply/download pretrained models. These
capabilities can be implemented independently starting in NLP-04B.

Callers must explicitly provide an offline provider object supporting
`describe() -> ProviderDescriptor` and `analyze(request) -> response`.
A per-caller `LinguisticProviderRegistry` registers and resolves a named provider
by its exact declared capability; it refuses duplicate IDs, changed descriptors,
external providers, missing capabilities and implicit fallback. A typical flow:

```python
from nlp_lab.linguistic_providers import (
    LinguisticProviderRegistry, analyze_linguistic_corpus,
    validate_linguistic_result,
)

# local_provider: caller-supplied, vetted local implementation
# corpus: existing, validated nlp_lab.corpus.TextCorpus
capability = 'nlp-lab.pos-tag@1'
registry = LinguisticProviderRegistry()
registry.register(local_provider)
selected = registry.resolve(local_provider.describe().provider_id, capability)
artifact = analyze_linguistic_corpus(
    corpus, selected, capability=capability, settings={'language': 'en'},
)
validate_linguistic_result(artifact, corpus, expected_provider=selected.describe())
```

A provider receives a detached `nlp-lab.linguistic-request@1` JSON object
with original UTF-8 text, stable record IDs, text checksums and user-supplied
settings. It must return `nlp-lab.linguistic-provider-response@1` with the same
`request_sha256` and exactly one row per observed source record. Each row has
`record_id`, `text_sha256`, `status` (`ok`, `no_match`, `unsupported` or `failed`),
`annotations` and `relations` lists. Annotation objects contain unique `id`,
zero-based Unicode half-open `start`/`end` into **original**, unnormalized text,
`label`, and optionally original `text`, finite 0–1 `score` and JSON `attributes`.
Relations link annotations in the same source record using `source_id`,
`target_id` (null for ROOT where appropriate), and `label`; optional score and
JSON attributes are supported. Overlapping annotations are permitted.

NLP_Lab retains absent/null corpus rows as unprocessed and never substitutes
empty strings for them. Observed empty text remains a real input. The resulting
`nlp-lab.linguistic-analysis@1` artifact preserves original corpus/selection
revisions, provider/model declaration, settings, request and result digests.
`validate_linguistic_result` detects altered results and stale sources, but it
**does not establish scientific accuracy** or verify that untrusted provider
code is genuinely offline. Providers are trusted code invoked explicitly, not
network-isolated plugins. No native UI, model discovery or automatic downloads
are provided at this stage.


### NLP-04B — Offline English rule/lexicon part-of-speech tagging

`nlp_lab.pos_tagging` adds a concrete, **conservative deterministic POS**
provider using the 17 Universal POS (UPOS) categories. It runs without any
pretrained model, imports, downloads or network activity. It reuses original
NLP-02B word-token offsets and the explicit NLP-04A linguistic provider
contracts. Lexical ambiguities are not resolved by statistical inference:
unknown terms are tagged `X`, and the output carries rule provenance but **no
fabricated probability or accuracy estimate**. Caller-verified local trained
providers can later replace this baseline explicitly, without any automatic
provider substitution.

```python
from nlp_lab.pos_tagging import LocalRulePOSTagger, tag_pos_corpus, validate_pos_result

# corpus: existing validated nlp_lab.corpus.TextCorpus
provider = LocalRulePOSTagger(
    lexicon={'valve': 'NOUN', 'pressure': 'NOUN', 'calibrate': 'VERB'},
    action_verbs=['open', 'close', 'inspect', 'calibrate'],
)
result = tag_pos_corpus(corpus, provider, settings={
    'language': 'en', 'include_punctuation': True,
})
validate_pos_result(result, corpus, expected_provider=provider.describe())
# result['rows'][0]['annotations'] contains UPOS labels, source spans and rule details
```

The only supported language for this provider is explicit `en`; other languages
return a source-bound `unsupported` status (not an English fallback). Dictionary
keys are **single word tokens**; multiword terminology remains a separate NLP-02G
capability. An omitted `action_verbs` list selects a small built-in English
procedure-verb list; supplying a list replaces it. Domain lexicon entries
always override that list and the built-in closed-class labels. Optional
`include_punctuation=False` hides punctuation/symbol tokens in the output but
never changes original text. Missing/null rows remain `not_processed`, while
observed empty text remains `no_match`.

This is a headless Python interface. Linguistic tagging accuracy, POS review
UI, statistical model integration and trained dependency parsing remain pending.


### NLP-04C — Source-bound dependency structures (offline heuristic baseline)

`nlp_lab.dependency_parsing` introduces an explicit, replaceable local
`nlp-lab.dependency-parse@1` provider and a small English rule/lexicon
candidate parser. Its syntactic nodes are source-aligned UPOS token annotations;
relations point from **dependent to head**, with exactly one null-headed `root`
edge per sentence. The validator checks ordering, non-overlap, sentence
membership, one head per token, one root per sentence, and absence of cycles,
even when a different caller-supplied local provider generates the results.
A successful structural validation **does not certify linguistic accuracy**.

```python
from nlp_lab.dependency_parsing import (
    LocalRuleDependencyParser, parse_dependency_corpus, validate_dependency_result,
)

# corpus: already validated nlp_lab.corpus.TextCorpus
provider = LocalRuleDependencyParser(
    lexicon={'valve': 'NOUN', 'pressure': 'NOUN'},
    action_verbs=['open', 'inspect', 'measure'],
)
artifact = parse_dependency_corpus(corpus, provider, settings={
    'language': 'en', 'sentence_newlines': True, 'include_punctuation': True,
})
validate_dependency_result(artifact, corpus, expected_provider=provider.describe())
# artifact['rows'][0]['annotations'] -> source-spanned tokens + UPOS
# artifact['rows'][0]['relations']   -> proposed root/dep/det/obj/... edges
```

Defaults use the small offline POS baseline from NLP-04B. Supplying a custom
single-token POS lexicon or action-verb list changes the pinned model digest;
no provider is silently replaced. The parser selects recognized verbs as
candidate roots and uses explicitly marked fallback roots and `dep` edges for
unresolved syntax. It is **not** a trained parser, UD-certified treebank model,
or reliable procedure/action interpreter; sentence segmentation itself is the
previous NLP-02B heuristic and may be wrong for abbreviations or irregular
text. Unsupported languages return `unsupported`; null/absent text stays
unprocessed, and observed empty text returns `no_match`.

This patch offers a headless Python API. Graph visualization, manual review,
trained model adapters, precision/recall validation and context-aware phrase
structures remain future work. No external services, dependencies, file I/O
or modifications to PAH/PAH_Shared/ML_Lab were added.

### NLP-04D — Source-bound phrase and syntactic-structure candidates

`nlp_lab.phrase_structures` offers an **explicit local, replaceable provider**
under the NLP-04A `nlp-lab.phrase-extract@1` capability. Its bundled English
baseline uses the NLP-04C dependency parser and produces candidate sentence
(`S`), noun (`NP`), prepositional (`PP`) and verb (`VP`) phrases. The original
UPOS token annotations and proposed dependency edges are retained alongside
child-to-nearest-parent `member_of` relationships. The phrase span and its
`head_token_id` are tied to the original source, including Unicode offsets.

```python
from nlp_lab.phrase_structures import (
    LocalRulePhraseExtractor, extract_phrase_corpus, validate_phrase_result,
)

provider = LocalRulePhraseExtractor(
    lexicon={'valve': 'NOUN', 'pressure': 'NOUN'},
    action_verbs=['inspect', 'measure'],
)
artifact = extract_phrase_corpus(corpus, provider, settings={
    'language': 'en', 'sentence_newlines': True,
    'include_punctuation': True,
})
validate_phrase_result(artifact, corpus, expected_provider=provider.describe())
# artifact['rows'][0]['annotations'] -> source-spanned UPOS tokens + S/NP/PP/VP
# artifact['rows'][0]['relations']   -> dependency edges + member_of nesting
```

The validator requires exactly one sentence-root phrase, correctly nested
non-crossing phrases, token-aligned boundaries, one nearest parent for each
non-root phrase/token, one acyclic dependency head/root per source token, and
matching source/model integrity digests. The algorithm is iterative and imposes
no fixed corpus, phrase or sentence length limit. Caller-defined lexical and
verb overrides change the pinned model identity. Missing/null records remain
unprocessed; empty inputs return `no_match`. Unsupported languages are reported,
not silently replaced with English.

**Interpretation warning:** This is an offline *heuristic candidate chunker*,
not a trained constituency parser, and its S/NP/PP/VP labels are not verified
linguistic ground truth. Irregular procedural text may produce incomplete or
incorrect phrase boundaries. It does not execute procedures. Source/graph UI,
manual editing, trained providers and quantitative accuracy evaluation remain
future work. No new dependencies, network calls or writes to corpus data are
introduced; only NLP_Lab is modified.


### NLP-04E — Explicit offline named-entity candidates

`nlp_lab.named_entities` provides a local `nlp-lab.ner@1` implementation
with standard general-purpose entity labels. Its deterministic English-only
baseline recognizes validated ISO calendar dates, clock times, USD currency
amounts and percentages. **PERSON, ORG, GPE and other proper names are only
recognized when their exact surface forms are provided by the caller**; the
provider does not infer names from capitalization, pull external databases or
load a trained linguistic model. It is not intended as an accuracy benchmark.

```python
from nlp_lab.named_entities import (
    LocalRuleNERProvider, recognize_entities, validate_ner_result,
)

provider = LocalRuleNERProvider(gazetteer={
    'Ada Lovelace': 'PERSON', 'Example Org': 'ORG', 'Zürich': 'GPE',
})
artifact = recognize_entities(corpus, provider, settings={
    'language': 'en', 'pattern_labels': ['DATE', 'TIME', 'MONEY', 'PERCENT'],
})
validate_ner_result(artifact, corpus, expected_provider=provider.describe())
# artifact['rows'][0]['annotations'] -> sorted, nonoverlapping entity candidates
# Each source slice is text[start:end], with stable record ID and pinned model.
```

The optional `case_sensitive=True` constructor argument uses literal-case
matching; without it, gazetteer matching ignores case. Longest candidates at
the same source offset win; the resolver never emits overlapping entities.
Changing configured entries changes the provider model SHA-256 descriptor,
so cached results cannot silently migrate between models. Callers may disable
builtin recognizers with `pattern_labels=[]` or select only specific types.
Invalid calendar dates and impossible clock times are rejected, but even a
structurally valid pattern may be semantically ambiguous. Original Unicode
spans, source integrity, missing/null/empty status and no automatic provider
substitution follow NLP-04A. No confidence scores are invented.

This remains a **headless, heuristic candidate NER provider**. Quantitative
accuracy, trained model adapters, domain-specific labels (NLP-04F), native UI
annotation review and multilingual parsing remain separate work. Only NLP_Lab
changes; no external dependencies, downloads, or source-data writes are added.


### NLP-04F — Offline domain-specific entity recognition

`nlp_lab.domain_entities` provides the separate `nlp-lab.domain-ner@1`
capability. A caller explicitly declares uppercase domain entity types and
literal surface aliases with stable canonical identifiers. A type can also
use one declared prefix-plus-ASCII-digits code rule. This is a conservative
**candidate extraction** layer, not a statistical NER model or a replacement
for the general NER provider introduced in NLP-04E.

```python
from nlp_lab.domain_entities import (
    LocalDomainEntityProvider, recognize_domain_entities,
    validate_domain_entity_result,
)

provider = LocalDomainEntityProvider(
    entity_types={
        'COMPONENT': {'PSU': 'power-supply', 'power supply': 'power-supply'},
        'FAULT_CODE': {},
    },
    code_rules={'FAULT_CODE': {'prefix': 'ERR-', 'min_digits': 2, 'max_digits': 6}},
)
result = recognize_domain_entities(corpus, provider, settings={
    'language': 'en', 'entity_types': ['COMPONENT', 'FAULT_CODE'],
})
validate_domain_entity_result(result, corpus, expected_provider=provider.describe())
# annotations include label DOMAIN_COMPONENT / DOMAIN_FAULT_CODE,
# exact original source spans, and attributes.canonical_id.
```

Aliases and code prefixes match at token boundaries without modifying source
text. Longest-leftmost matching resolves partial overlap, preferring a
literal alias over a code rule for equal spans. Duplicate aliases or code
prefixes across domain types are rejected (case-folded) to avoid silent
ambiguity. Unsupported languages are explicitly marked `unsupported`;
null/absent rows remain `not_processed`, distinct from observed empty rows.
Model checksums pin the taxonomy and rules and records retain source revision
checksums. The implementation uses no network calls, downloaded models,
arbitrary record count ceiling or new dependencies. It is a headless Python
API; UI review and scientific accuracy assessment remain pending.


### NLP-04G — Offline negation, modality and contextual expression cues

`nlp_lab.context_expressions.LocalContextExpressionProvider` implements the
explicit local `nlp-lab.context-expression@1` linguistic-provider contract. It
recognizes lexical **candidates** from four categories: `NEGATION`, `MODALITY`,
`CONDITIONAL`, and `CONTEXT` (temporal/sequence/exception markers). A cue is
not a resolved grammatical scope, confirmed prohibition, observed action, or
validated conditional relationship. For example, recognizing `not` does not
prove that any particular action did not happen.

```python
from nlp_lab.context_expressions import (
    LocalContextExpressionProvider, detect_context_expressions,
    validate_context_result,
)

provider = LocalContextExpressionProvider(extra_cues={
    'CONDITIONAL': {'contingent on': 'condition'},
})
artifact = detect_context_expressions(corpus, provider, settings={
    'language': 'en',
    'cue_types': ['NEGATION', 'MODALITY', 'CONDITIONAL', 'CONTEXT'],
    'include_quoted': False,
})
validate_context_result(artifact, corpus, expected_provider=provider.describe())
# artifact['rows'][0]['annotations'] -> span-aligned lexical candidates
```

Longest-leftmost selection resolves overlapping multiword literals (e.g.,
`do not` over `not`, `only if` over `if`). Whole-word boundaries reduce
substring matches; case-insensitive comparison is default. Quoted text is
excluded by default only when paired ASCII quote/backtick delimiters are
found; unmatched quotes remain unprotected. Set `include_quoted=True` to
include such regions. Explicit extra cues cannot duplicate existing literals
or shadow another category. All observations retain exact original Unicode
spans and never silently convert missing inputs to empty text. The model
digest pins the vocabulary/rules, and the source checksums pin the corpus.
This is a deterministic, English-only, headless lexical baseline, not a
trained parser or inference engine. No source mutation, external provider,
network call, dependency download, or GUI changes are introduced.


### NLP-04H — Linguistic graph workbench

With a corpus explicitly loaded into the local NLP_Lab shell, choose **Linguistic Analysis** from the Shared workflow rail, select an original record from the current corpus inspection page, choose POS, dependency, phrase, general NER or context candidates, and click **Analyze selected record locally**. No analysis runs on page load. Graph navigation, page handling and export use `PAH_Shared`'s `interactive_graph_view.mjs`, not a duplicated NLP-specific graph viewer. The view contains validated source-aligned annotations and provider-directed relations only. Selection of a node displays its complete original source span, identity and evidence metadata; the source remains unchanged.

The graph is a **candidate visualization**, not a trained linguistic result or a verified interpretation. The general NER provider only recognizes its validated structural patterns unless names are supplied by another caller; domain NER taxonomy editing remains outside the first graphical workbench. A single record is analyzed on explicit user request rather than launching a potentially expensive corpus-wide job. Read-only graph controls and export are available; editable span review and correction are deferred to NLP-04I.

`PAH_Shared` must expose the existing `interactive_graph_view.mjs` and `.css` resources; if unavailable, the native shell reports missing local assets rather than installing anything or substituting a second renderer. The additional graph projection Python API `nlp_lab.linguistic_graph.project_linguistic_graph` validates NLP-04A provider result checksum, record/source identities, and source offsets before constructing a PAH_Shared `graph-view@1` payload.

### NLP-04I — Source synchronization and human review

In the native **Linguistic Analysis** panel, run an explicit analysis for a selected record. Selecting a graph node highlights its original source span and opens its inspector; clicking the original source locates matching annotations in the PAH_Shared graph. If multiple nodes overlap at one position, choose the intended annotation from the selector. Source coordinates are **Unicode codepoint offsets**; the browser converts them to/from UTF-16 positions for accurate supplementary-character highlighting. Graph edges can be inspected and reviewed, but have no invented text span.

Review one graph node or relation at a time by choosing **Accept**, **Reject**, or **Needs further review** and applying that decision to a local draft. Nodes also allow an explicit **Correct** proposal for their span and label, with non-empty labels and bounds checked against the **unchanged original text**. Duplicate or unknown targets, stale source/graph/model revisions and invalid corrections are rejected. Clicking **Validate and export review JSON** makes one same-origin, local-only POST to `/api/linguistic/review` which regenerates the original provider candidates before returning a checksum-bound `nlp-lab.linguistic-annotation-review@1` artifact. Only a user-triggered download writes the draft; there is **no server persistence, source mutation, automatic learning or implicit review acceptance**. Changing record, corpus selection or analysis discards the in-browser draft.

The candidate graph and the review artifact are intentionally distinct. A corrected human span or label is a proposed annotation, *not* a model prediction or semantic proof. Relation editing, review reconciliation across runs, source-file writing and batch review are not implemented in NLP-04I. The implementation uses PAH_Shared's preexisting interactive graph viewer and requires no additional dependencies.

### NLP-07A — Canonical actions and procedural representations

`nlp_lab.procedures` establishes `nlp-lab.procedures@1` as an **explicit,
source-bound representation contract** for one-to-many action records. It does
**not** detect, infer, normalize, classify, execute or order actions. A caller
must supply each action's original text span, explicit evidence kind and
stable instance key; source identity is revision-scoped. Multiple candidate
actions may overlap or share a span if they have different instance keys.

```python
from nlp_lab.contracts import EvidenceKind, NativeTextRef
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import (
    action_for_span, relation_between, empty_procedure_row,
    build_procedural_artifact, validate_procedural_artifact,
)

record = TextRecord.from_text(NativeTextRef('notes', 'revision-1', 'record-1'),
                              'Inspect valve; attempt restart')
corpus = TextCorpus.create('procedure-notes', [record])
first = action_for_span(record, 0, 13, occurrence_key='inspector-1',
                        evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
second = action_for_span(record, 15, 30, occurrence_key='inspector-2',
                         evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
# No sequence relation is created from mention order by default.
row = empty_procedure_row(record)
row.update(analysis_status='ok', actions=[first, second])
artifact = build_procedural_artifact(
    corpus, [row], producer_id='human-review', producer_revision='1',
    evidence_kind=EvidenceKind.HUMAN_ANNOTATION, settings={'scope': 'example'},
)
validate_procedural_artifact(artifact, corpus)
```

The action contract records independent interpretation facets: **polarity**
(affirmed/negated/unknown), **activity** (performed/attempted/planned/
not_performed/unknown), **outcome** (success/failure/partial/unknown) and
**conditionality** (conditional/unconditional/unknown). Every facet defaults
to `unknown`; neither a lexical match nor candidate order establishes any of
these claims. `review_status` is independent of interpreted activity or
outcome, and new candidates start as `candidate` (not automatically accepted).

Each action can carry source-linked typed `arguments` (e.g. object, target,
quantity, condition, outcome) with optional normalized scalar and unit. A
separate per-record `relations` list explicitly connects action IDs when a
caller has evidence for a relationship such as `precedes`, `conditional_on`,
`unordered`, `alternative` or `repeats`. No relation is inferred automatically,
and relation order is not execution order. These typed slots and relations are
contract scaffolding for NLP-07C–M, **not** completed extraction functions.

The validator requires every selected source record in its original corpus
order, including `absent`, `null`, `empty`, `no_match`, `failed`, and
`not_processed` states; it rejects inconsistent statuses, duplicate IDs,
invalid or forged source spans, unrelated relation endpoints, stale corpus or
matrix selections, unsupported labels and checksum changes. It preserves
Unicode codepoint offsets and source text bytes without conversion.
Artifacts are detached JSON-compatible dictionaries, not persistent files or
ML_Lab matrices; digest checks detect accidental mutation, not adversarial
forgery or scientific truth. There are no arbitrary action/record count
ceilings, provider/model downloads, external calls or additions to dependencies.
NLP-07B will add actual candidate extraction from irregularly delimited text.

### NLP-07B — Extract candidate actions from irregular procedure text

`nlp_lab.action_extraction` generates validated `nlp-lab.procedures@1` records
from original corpus text using a **caller-declared action-verb vocabulary** and
NLP-02E's protected-context segmentation. All execution is explicit, local
and headless. It does not connect to model services or write source files.

```python
from nlp_lab.action_extraction import (
    ActionExtractionConfig, extract_action_candidates, inspect_action_candidates,
)
from nlp_lab.contracts import NativeTextRef
from nlp_lab.corpus import TextCorpus, TextRecord

record = TextRecord.from_text(
    NativeTextRef('procedures', 'local-revision-1', 'row-1'),
    'Inspect "valve; A"; close lid and record the result',
)
corpus = TextCorpus.create('procedure-sample', [record])
config = ActionExtractionConfig(action_verbs=('inspect', 'close', 'record'))
actions = extract_action_candidates(corpus, config)
inspection = inspect_action_candidates(corpus, config)
print([item['text'] for item in actions['records'][0]['actions']])
# ['Inspect "valve; A"', 'close lid', 'record the result']
```

The caller must declare nonempty action verbs (single Unicode words). Default
segmentation recognizes semicolons, newlines, and conjunctions only when a
declared verb follows; optional comma splitting also requires a following
declared verb. Quotes, nested brackets and escaped delimiters are shielded.
Leading numbered and bullet labels are ignored for verb matching and
removed from the candidate's **source span**, without touching the original
record. Per-record outputs include every original source record, including
null, absent and observed empty text.

`extract_action_candidates` returns the canonical procedural bundle. The
separate `inspect_action_candidates` returns a revision- and checksum-bound
inspection artifact containing original matched/unmatched spans and context
diagnostics, so skipped text is not silently treated as a verified non-action.
With unmatched segments or unbalanced context, record analysis may be
`ambiguous`; `strict_context=True` instead rejects unbalanced context.
`match_policy='anywhere'` is opt-in and marks non-leading matches as ambiguous.

**These are deterministic lexical candidates, not confirmed actions.** No
claim is made about performed/attempted/negated/planned state, outcomes,
objects, conditions, execution order, temporal relations or semantic
equivalence. Those facets remain `unknown`; the relations and arguments lists
are empty. No automatic approval occurs. An explicit human review or a later
scientifically validated provider must supply additional interpretations.
NLP-07C will begin action/object/target extraction; live UI acceptance and
corpus-wide graphical review are pending.

### NLP-07C — Candidate action objects and targets

Use an explicit rule set to add source-linked argument candidates to an
unreviewed procedural artifact. For example, with `corpus` and `actions`
from the NLP-07B example above

```python
from nlp_lab.action_arguments import (
    ArgumentRule, ArgumentExtractionConfig,
    extract_action_arguments, inspect_action_arguments,
)

rules = ArgumentExtractionConfig((
    ArgumentRule('inspect'),
    ArgumentRule('move', ('to', 'into', 'onto')),
    ArgumentRule('close'),
    ArgumentRule('record'),
))
enriched = extract_action_arguments(corpus, actions, rules)
review = inspect_action_arguments(corpus, actions, rules)
```

A rule for `move` can produce an object and a target from `move valve to bay`.
A rule without target markers produces an object candidate from the text
after the verb. Quoted and bracketed content is shielded. Coordinated phrases,
multiple target markers, missing arguments and unbalanced context are flagged
in the inspection instead of being resolved automatically. Unrecognized verbs
remain available for review. A candidate can still be linguistically wrong.

The result retains the original action identities and unknown execution facets.
Existing arguments and reviewed actions are rejected. The upstream artifact
and corpus revisions are checked, and neither is modified. The inspection
is a separate checksum-bound object. These Python APIs do not write files,
run models or provide a native review interface.

### NLP-07D — Candidate procedural details

With a source-bound corpus and an unreviewed procedural artifact from
NLP-07B or NLP-07C, declare the detail cues and allowed units explicitly.

```python
from nlp_lab.procedure_details import (
    DetailCue, DetailConfig, extract_procedure_details, inspect_procedure_details,
)

config = DetailConfig((
    DetailCue('parameter', 'at'),
    DetailCue('quantity', 'for'),
    DetailCue('condition', 'only if'),
    DetailCue('condition', 'if'),
    DetailCue('outcome', 'result'),
), units=('bar', 'kg'))

details = extract_procedure_details(corpus, actions, config)
inspection = inspect_procedure_details(corpus, actions, config)
```

For example, `set pressure at 5 bar for 2 kg if ready result: partial`
produces candidate values for the four roles when the declared cues match.
Values retain original Unicode offsets. Quantities accept a complete number
with an optional declared unit. The numeric spelling is stored as a string.
Unit matching is case-sensitive. Unknown units, leading cues and empty values
are reported in the inspection. Top-level commas end values except between
digits. Quotes and nested brackets shield cues and commas.

Existing object and target arguments are preserved. Overlaps are reported for
review because an earlier lexical rule may have included the detail in its
span. An outcome mention does not establish the actual result. These rules do
not infer execution state or condition scope. Previously reviewed actions or
actions with existing detail arguments are rejected.

### NLP-07E — Candidate execution states

Classify explicit textual cues on a source-bound procedural artifact from
NLP-07B–D. Supply action verbs and desired inflections. The English rules are
opt-in and can be replaced with caller-defined `ExecutionCue` and
`OutcomeValue` mappings.

```python
from nlp_lab.execution_states import (
    english_execution_config, classify_execution_candidates, inspect_execution_candidates,
)

config = english_execution_config(('inspect', 'inspected', 'close', 'record'))
classified = classify_execution_candidates(corpus, actions, config)
inspection = inspect_execution_candidates(corpus, actions, config)
```

For example, `planned to inspect valve` proposes planned activity,
`attempted to inspect valve` proposes attempted activity, and
`did not inspect valve` proposes negated polarity and not-performed activity.
`failed to inspect valve` proposes a failure outcome without assuming an
attempt. A bare `inspect valve` remains unknown. Explicit outcome arguments
from NLP-07D can also be mapped by exact value. A conflicting outcome remains
unknown and is reported in the inspection.

The rules require a complete matching prefix after optional declared neutral
words. Unknown prefixes do not permit later outcome assignments. The output
preserves action IDs and arguments, and the inspection records source spans
and provenance. All interpretations remain candidates. No textual cue proves
that an action actually occurred. Condition scope and temporal order remain
unknown. Reviewed or already classified actions are rejected.

### NLP-07F — Action terminology normalization

Declare a vocabulary explicitly to assign canonical IDs to action candidates.
The caller owns the IDs and aliases. For example

```python
from nlp_lab.action_terminology import (
    ActionTerm, TerminologyConfig, normalize_action_terms, inspect_action_terms,
)

config = TerminologyConfig((
    ActionTerm('close', 'Close', ('close', 'shut', 'shut down')),
    ActionTerm('inspect', 'Inspect', ('inspect', 'examine')),
), prefixes=('', 'did not', 'planned to'))

normalized = normalize_action_terms(corpus, actions, config)
inspection = inspect_action_terms(corpus, actions, config)
```

The longest matching alias is used after an explicitly allowed prefix.
Aliases shared by multiple canonical terms are reported as ambiguous and
receive no ID. Unmatched wording remains unmapped. The inspection includes
the original Unicode span and alternatives. The source, action identities,
arguments and execution facets remain unchanged.

Mappings are explicit terminology decisions. Semantic similarity and
discovery of equivalent actions are future work. Reviewed or already
normalized actions are rejected. No external resources are used.

### NLP-07G — Semantic candidate groups

Group normalized procedural actions using explicit weighted concept profiles.
Run NLP-07C, NLP-07E and NLP-07F first when object and execution context
are needed for the default comparison gates.

```python
from nlp_lab.action_grouping import (
    ActionConcepts, GroupingConfig, group_action_candidates, validate_action_groups,
)

config = GroupingConfig((
    ActionConcepts('inspect', (('examination', 1.0),)),
    ActionConcepts('examine', (('examination', 1.0),)),
), min_similarity=0.8)

groups = group_action_candidates(corpus, normalized, config)
validate_action_groups(groups, corpus, normalized, config)
```

The default requires equal object text after case folding and whitespace
normalization, plus equal polarity, activity, outcome and conditionality.
Missing required roles exclude an action. Unknown facets can match other
unknown facets. Set `matching_roles` and `matching_facets` explicitly to
change these gates. Unprofiled canonical IDs use identity features by default.
Set `identity_fallback=False` to exclude them instead.

Links carry cosine scores and shared feature contributions. Groups are
connected components of qualifying links. Check `all_pairs_linked` and the
individual links before treating a group as a review candidate. A chain can
connect actions that do not directly meet the threshold. No semantic
equivalence is established, and no source actions are merged. Dense groups
can produce a quadratic number of links.

### NLP-07H — Action taxonomies

Define flat categories over canonical IDs. An action can belong to multiple
categories. Unused terms and unassigned actions remain visible.

```python
from nlp_lab.action_taxonomy import (
    TaxonomyCategory, build_action_taxonomy, DiscoveryConfig,
    discover_action_taxonomies, TaxonomyApproval, promote_taxonomy_candidates,
)

categories = (TaxonomyCategory('examination', 'Examination', ('inspect', 'examine')),)
taxonomy = build_action_taxonomy(corpus, normalized, categories)

# groups and grouping_config are from NLP-07G.
discovery_config = DiscoveryConfig(min_terms=2, min_records_per_term=2)
proposals = discover_action_taxonomies(
    corpus, normalized, groups, grouping_config, discovery_config,
)
# After reviewing a proposal, explicitly supply its ID and category label.
# approval = TaxonomyApproval(candidate_id, 'examination', 'Examination')
# promoted = promote_taxonomy_candidates(
#     corpus, normalized, groups, grouping_config, discovery_config,
#     proposals, (approval,),
# )
```

Discovery combines groups with identical canonical member sets. Each term
must occur in the configured number of distinct source records. By default,
groups with indirect links are excluded. Proposals retain supporting group
and record IDs and have no generated labels. Explicit approval creates a
flat taxonomy with a provenance record. The proposals depend on the
NLP-07G concept profiles and grouping settings. They do not establish
semantic equivalence.

### NLP-07I — Hierarchical action vocabulary

Build a reusable hierarchy with explicit canonical memberships. Nodes can
have multiple parents.

```python
from nlp_lab.action_vocabulary import (
    VocabularyNode, build_action_vocabulary, project_action_vocabulary,
    select_vocabulary_actions, revise_action_vocabulary, compare_action_vocabularies,
)

vocabulary = build_action_vocabulary((
    VocabularyNode('work', 'Work'),
    VocabularyNode('inspection', 'Inspection', ('work',), ('inspect', 'examine')),
))
projection = project_action_vocabulary(corpus, normalized, vocabulary)
inspection_actions = select_vocabulary_actions(corpus, normalized, vocabulary, 'inspection')
updated = revise_action_vocabulary(vocabulary, upsert=(
    VocabularyNode('inspection', 'Inspection', ('work',), ('inspect', 'examine', 'check')),
))
changes = compare_action_vocabularies(vocabulary, updated)
```

Use `vocabulary_from_taxonomy` to convert a validated NLP-07H taxonomy with
explicit `(child_id, parent_id)` links. Cycles and missing parents are rejected.
Removing a parent requires updating its children in the same revision.

Projections distinguish direct and inherited memberships and count each
action once per node. Descendant-inclusive selection is the default.
Vocabularies and projections retain checksums and source revision pins.

### NLP-07J — Manual action corrections

Apply an explicit review plan to a source-bound procedural artifact.
Offsets use original Unicode codepoints. For a selected action whose span is
`inspect valve`, for example

```python
from nlp_lab.action_review import (
    ActionEdit, ActionReplacement, NewArgument, apply_action_edits, validate_action_edits,
)

row = actions['records'][0]
action = row['actions'][0]
# This example assumes the source begins with "inspect valve" and has no arguments.
edit = ActionEdit(
    'correct', row['record_id'], (action['id'],),
    (ActionReplacement(0, 13, 'inspect', new_arguments=(NewArgument(8, 13, 'object'),)),),
    'Reviewer identified the object',
)
result = apply_action_edits(corpus, actions, (edit,), reviewer_id='reviewer-1')
validate_action_edits(result, corpus, actions, (edit,), reviewer_id='reviewer-1')
corrected = result['procedural']
ledger = result['review']
```

Use `merge` with multiple action IDs and one replacement covering all their
spans. Use `split` with one action ID and ordered, disjoint replacement spans.
Edits stay within one source record. Allocate every existing argument using
`argument_ids` or explicitly list it in `drop_argument_ids`. A replacement
can add source-bound annotations through `new_arguments`. Affected relations
must be explicitly listed in `drop_relation_ids` and are retained in the ledger.
This patch does not automatically remap relations.

Replacement canonical IDs and facets must be supplied when desired.
Unspecified values remain unknown. Replacement actions remain candidates.
The ledger records the supplied reviewer ID without authenticating identity.

### NLP-07K — Batch review and reusable rules

Build a portable ruleset and preview it against a procedural artifact.
Rules match whole action text, canonical IDs, or both.

```python
from nlp_lab.batch_review import (
    CorrectionRule, RuleApproval, ReviewDecision, build_correction_ruleset,
    rules_from_ruleset, preview_batch_review, apply_batch_review,
)

rules = (CorrectionRule('inspect', match_text='inspect valve',
                        set_canonical_id='inspect'),)
ruleset = build_correction_ruleset('local-review', '1', rules)
loaded = rules_from_ruleset(ruleset)
preview = preview_batch_review(corpus, actions, loaded)
# Inspect preview['entries'] before choosing action and rule IDs.
# approval = RuleApproval(action_id, 'inspect', 'Reviewed suggestion')
# result = apply_batch_review(corpus, actions, preview, rules=loaded,
#                            approvals=(approval,), reviewer_id='reviewer-1')
```

Manual `ReviewDecision` values can accept, reject or mark actions as
`needs_review`. Rule proposals require explicit approval. Multiple matching
rules or unchanged proposals cannot be approved. A preview must match the
current source and rules. Corrections preserve source spans and action IDs.
Use NLP-07J for span or argument changes.

The result contains a new `procedural` artifact and a `review` ledger.
Relations are preserved and flagged in the ledger when a reviewed action
has a rejected endpoint. Reviewer IDs are caller-supplied and unauthenticated.

### NLP-07L — Recorded action sequences

Reconstruct a partial order from recorded action relations.

```python
from nlp_lab.action_sequences import (
    SequenceConfig, reconstruct_action_sequences, validate_action_sequences,
)

config = SequenceConfig()
sequence = reconstruct_action_sequences(corpus, corrected, config)
validate_action_sequences(sequence, corpus, corrected, config)
for record in sequence['records']:
    print(record['layers'], record['cyclic_components'])
```

The default uses accepted `precedes` and `follows` relations between
candidate or accepted actions. To inspect candidate ordering relations,
set `relation_statuses=('accepted', 'candidate')` explicitly.
Rejected and needs-review annotations cannot establish order.

Layers are topological layers. Their display order uses source positions
for reproducibility. Actions in the same layer are not necessarily
concurrent. A record without ordering edges has
`has_ordering_evidence=False`. Cycles are reported in
`cyclic_components`, with downstream actions in `blocked_action_ids`.
Non-ordering relations remain listed as ignored. Source actions and
relations are unchanged.

### NLP-07M — Procedural structures

Inspect recorded conditional, repeat, unordered, concurrent and alternative
relations alongside potential ambiguities.

```python
from nlp_lab.action_sequences import SequenceConfig
from nlp_lab.procedural_structures import (
    StructureConfig, project_procedural_structures, validate_procedural_structures,
)

config = StructureConfig(SequenceConfig())
structures = project_procedural_structures(corpus, corrected, config)
validate_procedural_structures(structures, corpus, corrected, config)
for record in structures['records']:
    print(record['structures'], record['ambiguities'])
```

Accepted relations are used by default. To inspect candidates, explicitly
include `candidate` in `SequenceConfig.relation_statuses`. Rejected and
needs-review annotations cannot establish structure.

The projection reports recorded relations and potential ordering tensions
with precedence-path witnesses. It also reports conditional and repeat
cycles. A cycle or tension requires review. The API does not evaluate
conditions, infer repeat counts or establish actual execution order.

### NLP-07N — Action presence and frequency matrices

Build sparse numeric features from a source-bound procedural artifact.

```python
from nlp_lab.action_matrix import (
    ActionMatrixConfig, build_action_matrix, validate_action_matrix, dense_action_rows,
)

config = ActionMatrixConfig(
    canonical_ids=('inspect', 'close'),
    measures=('presence', 'frequency'),
)
matrix = build_action_matrix(corpus, corrected, config)
validate_action_matrix(matrix, corpus, corrected, config)
rows = dense_action_rows(matrix, corpus, corrected, config, max_cells=100000)
```

Features are ordered by canonical ID, then by the requested measure order.
When `canonical_ids=None`, IDs are sorted from usable rows. Sparse entries
are column-index/value pairs. A missing row has `entries=None`. An observed
zero row has an empty list.

By default, ambiguous rows and rows containing selected unmapped actions
remain null. `ambiguous_policy='include'` and `unmapped_policy='exclude'`
permit partial counts, marked as such. Review-status filters select which
annotations count. Actions outside an explicit vocabulary are reported in
coverage. Presence and frequency describe annotations, not confirmed execution.
This patch does not publish a dataset to ML_Lab.

### NLP-07O — Linked action tables

Create a source-bound relational projection from a procedural artifact.

```python
from nlp_lab.action_relations import (
    LinkedTableConfig, build_linked_action_tables, validate_linked_action_tables,
)

config = LinkedTableConfig(parameter_roles=('parameter', 'quantity', 'unit'))
bundle = build_linked_action_tables(corpus, corrected, config)
validate_linked_action_tables(bundle, corpus, corrected, config)
parameters = bundle['tables']['parameters']
relations = bundle['tables']['relations']
```

The tables include records, actions, arguments, parameters and relations.
Parameter rows reference their argument and action IDs. Relations retain
their recorded source and target action IDs. All argument roles remain in
the arguments table, including roles outside the parameter selection.
The excluded-action and excluded-relation tables explain review filtering.

Values and units are retained as recorded. No number parsing or relation
inference occurs. Missing source records remain in the records table.
The bundle includes table checksums and source revision pins. This patch
does not publish or activate an ML_Lab dataset.


### NLP-07P — Procedural features for ML_Lab

```python
from nlp_lab.action_matrix import build_action_matrix
from nlp_lab.ml_action_transfer import build_ml_action_feature_transfer
from nlp_lab.feature_transfer import write_ml_feature_transfer, verify_ml_lab_feature_decode

matrix = build_action_matrix(corpus, corrected)
transfer = build_ml_action_feature_transfer(
    source, corpus, matrix, corrected, text_column_id="procedure"
)
decoded = transfer.verify()
# Optional when ML_Lab is installed locally
verify_ml_lab_feature_decode(transfer)
# Explicit local output directory and filename
write_ml_feature_transfer(transfer, output_directory, "procedural_features")
```

`source` is the original opened ML_Lab transfer used to materialize the corpus.
Pass the same `ActionMatrixConfig` used to build the matrix when using
nondefault settings. One selected text column is joined by source row ID.
Observed zeros are numeric, unknown results are null, and unselected feature
cells are absent. Explicit partial results retain their state in the audit.
The manifest records feature IDs and upstream checksums. CSV and TSV are
supported. A caller may set `max_materialized_cells` for the wide export.

The transfer is a local, read-only exchange. ML_Lab publication and activation
remain separate owner operations.


### NLP-07Q — Procedural analysis workbench

Open a native corpus or select text columns from an explicit matrix export,
then choose **Procedural Analysis**. Edit the local rules and run analysis.
The example verbs are editable. Each term has a canonical ID, label and literal
aliases. Optional target markers map verbs to target introducers, such as
`{"move": ["to"]}`. Optional detail cues use objects such as
`{"role": "condition", "text": "if"}`. Units are literal strings.
English execution cues are opt-in and produce candidates requiring review.

Inspect a source record to see spans, canonical IDs, interpretation facets,
arguments and recorded sequence information. Apply a reviewer decision to
create a new draft. Changing rules or the corpus clears the displayed draft.
Review status is editable in the shell. The existing action review APIs support
span correction, merging, splitting and reusable batch rules.

Download the complete workbench or linked tables as JSON. For an explicitly
opened ML_Lab export, enter the selected text column ID to download a JSON
envelope containing the typed exchange and audit manifest. This does not
register or activate a dataset in ML_Lab. Browser downloads are local files.

The same workflow is available from Python.

```python
from nlp_lab.procedural_workbench import (
    run_procedural_workbench, validate_workbench, review_procedural_workbench,
    export_workbench_ml,
)

rules = {
    "verbs": ["inspect", "reset"],
    "terms": [
        {"canonical_id": "inspect", "label": "Inspect", "aliases": ["inspect"]},
        {"canonical_id": "reset", "label": "Reset", "aliases": ["reset"]},
    ],
    "target_markers": {}, "detail_cues": [], "units": [],
    "english_execution": False,
}
draft = run_procedural_workbench(corpus, rules)
bundle = draft.bundle()
validate_workbench(bundle, corpus)
# For a corpus bound to the original ML_Lab transfer:
# transfer = export_workbench_ml(draft, corpus, source, text_column_id="procedure")
```

Counts describe selected annotations. Mention order does not establish execution
order. Review and source checks establish consistency with the supplied corpus;
they do not authenticate reviewer identity or establish that an action occurred.


### NLP-06A — Local ML_Lab clustering

The optional bridge uses an explicitly installed local ML_Lab and its
clustering dependencies. Inspect the available registry before choosing an
estimator. No ML_Lab import occurs when importing the bridge.

```python
from nlp_lab.ml_clustering import (
    ClusteringOptions, clustering_capabilities, prepare_clustering_input,
    run_ml_clustering, validate_ml_clustering,
)

capabilities = clustering_capabilities()
options = ClusteringOptions("kmeans", max_dense_cells=1_000_000,
                            missing="drop", zero="drop", repeats=3)
preview = prepare_clustering_input(corpus, vectors, options)
result = run_ml_clustering(corpus, vectors, options,
                           parameter_grid={"n_clusters": [2, 3]})
validate_ml_clustering(result, corpus, vectors, options)
```

Choose a cell budget appropriate to local memory. The current ML_Lab
clustering evaluation requires dense input. The bridge checks the budget
before allocating the array; the budget excludes estimator working memory.
Select a valid cluster count for the retained records. Missing rows default
to rejection and zero vectors default to retention. Dropped rows are listed
in the result. Scaling defaults to none for text vectors; choose another mode
explicitly when appropriate. Cluster IDs are local to the run.


### NLP-06B — Document clustering

```python
from nlp_lab.document_clustering import cluster_documents, inspect_document_clusters

result = cluster_documents(corpus, vectors, options, parameter_grid={"n_clusters": [2]})
report = result["documents"]
page = inspect_document_clusters(report, cluster=report["groups"][0]["cluster"], limit=25)
```

Reports retain original text, record IDs, noise flags and excluded rows.
Cluster labels are run-local. The explicit dense budget and missing policies
from NLP-06A apply.


### NLP-06C — Action and procedure clustering

```python
from nlp_lab.procedure_clustering import cluster_procedures
from nlp_lab.ml_clustering import ClusteringOptions

result = cluster_procedures(
    corpus, procedural, ClusteringOptions("kmeans", max_dense_cells=1_000_000),
    unit="procedure", parameter_grid={"n_clusters": [2]}
)
```

Use `unit="action"` to cluster individual candidate text spans with count vectors.
Procedure clustering uses canonical action frequencies from observed rows.
Assignments link to the original source record and, for actions, source spans.
Review the retained links and ML_Lab exclusion list before interpreting clusters.


### NLP-06D — Hierarchical clustering

```python
from nlp_lab.hierarchical_clustering import build_cluster_tree, cut_cluster_tree
from nlp_lab.ml_clustering import ClusteringOptions

options = ClusteringOptions("agglomerative", max_dense_cells=1_000_000,
                            missing="drop", zero="drop")
tree = build_cluster_tree(corpus, vectors, options, linkage="ward")
cut = cut_cluster_tree(tree, clusters=2)
```

Use `build_procedure_cluster_tree(corpus, procedural, options)` for canonical
action-frequency trees. Its links identify retained original records.
Tree cuts reuse the fitted merges. Scaling must be set to none. Dense memory
budgets exclude estimator working memory.


### NLP-06E — Statistical topics

```python
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.statistical_topics import TopicOptions, fit_statistical_topics, inspect_topic

vocabulary, counts = fit_transform_count_corpus(corpus)
result = fit_statistical_topics(corpus, counts, vocabulary,
                                TopicOptions(2, method="lda", missing="drop"))
terms = inspect_topic(result, 0, top_terms=10)
```

Choose `lda` or `nmf`. Local scikit-learn and SciPy are required for fitting.
Weights are method-specific. Topic IDs are local to the fitted run.
This patch exports fitted components and document weights; it does not
provide inference on new documents.


### NLP-06F — Embedding topic discovery

```python
from nlp_lab.embedding_topics import discover_embedding_topics
from nlp_lab.ml_clustering import ClusteringOptions

result = discover_embedding_topics(
    corpus, document_embeddings,
    ClusteringOptions("kmeans", max_dense_cells=1_000_000, missing="drop"),
    parameter_grid={"n_clusters": [2]}, representatives=5
)
```

Topics are candidate clusters. Representatives are ranked by cosine similarity
to the unscaled cluster mean. Zero-norm comparisons have null scores.
Local document embeddings and ML_Lab are required.


### NLP-06G — Topic vocabulary inspection

```python
from nlp_lab.topic_inspection import inspect_statistical_vocabulary, inspect_embedding_vocabulary

statistical_terms = inspect_statistical_vocabulary(statistical_result, top_terms=10)
embedding_terms = inspect_embedding_vocabulary(
    embedding_result, corpus, counts, vocabulary, top_terms=10
)
```

Statistical weights come from the fitted topic model. Embedding cluster terms
are ranked by observed count, with document frequencies reported separately.
These terms support human interpretation; no topic names are inferred.


### NLP-06H — Action co-occurrence

```python
from nlp_lab.action_matrix import build_action_matrix
from nlp_lab.action_cooccurrence import CooccurrenceOptions, analyze_action_combinations

matrix = build_action_matrix(corpus, procedural)
report = analyze_action_combinations(
    corpus, procedural, matrix, options=CooccurrenceOptions(max_size=2, min_count=2)
)
```

Support uses eligible procedures, including observed empty ones. Pair confidence
is the fraction of procedures containing the antecedent that also contain the
consequent. Lift compares joint support to independent support. These are
unordered annotation associations. Larger itemsets can be expensive; choose
`max_size` deliberately. Pass the original matrix configuration when nondefault.


### NLP-06I — Sequential patterns

```python
from nlp_lab.sequential_patterns import PatternOptions, discover_sequential_patterns

report = discover_sequential_patterns(
    corpus, procedural, options=PatternOptions(max_length=3, min_records=2)
)
```

Patterns follow direct recorded precedence edges. Support is measured over
eligible acyclic records with canonical ordering evidence. The default
sequence configuration requires accepted relations. Each pattern includes
source action-ID witnesses. Longer paths may be expensive.


### NLP-06J — Action transitions

```python
from nlp_lab.action_transitions import TransitionOptions, build_action_transitions

transitions = build_action_transitions(
    corpus, procedural, options=TransitionOptions(measure="records")
)
edges = transitions["network"]["edges"]
```

Sparse entries use indices into the ordered labels list. The default counts
each canonical edge once per procedure. Choose `occurrences` to count distinct
action pairs. Multiple annotations of the same action pair are deduplicated.
Only recorded precedence edges contribute. No ordering is inferred from text.


### NLP-06K — Conditional transitions

```python
from nlp_lab.transition_probabilities import conditional_transitions

incidence = conditional_transitions(corpus, procedural, basis="records")
outgoing = conditional_transitions(corpus, procedural, basis="outgoing")
```

Record incidence measures the fraction of eligible records containing a source
action that also contain the directed edge. Branches can overlap. Outgoing
probabilities normalize observed edge occurrences per source. Missing edges
are absent from the sparse matrix; sources without outgoing edges have no
outgoing distribution. These estimates describe recorded annotations.


### NLP-06L — Process variants

```python
from nlp_lab.process_discovery import discover_process_variants

report = discover_process_variants(corpus, procedural, max_permutations=10000)
```

Variants compare labeled directed graphs up to renaming action occurrences.
Direct recorded edges are preserved, including redundant edges. The budget
limits permutations per record; excluded records are listed. Aggregate process
edges describe observed relations and do not establish execution truth.


### NLP-06M — Unusual records

```python
from nlp_lab.unusual_records import unusual_text, unusual_procedures

text_review = unusual_text(corpus, counts, min_distance=0.5)
procedure_review = unusual_procedures(corpus, procedural, max_permutations=10000,
                                       max_variant_count=1)
```

Text scores measure cosine distance to the mean of nonempty count vectors.
Procedure flags use recorded graph variant frequency. These are descriptive
review signals. Thresholds require judgment and do not establish errors.


### NLP-06N — Unsupervised visualization and export

```python
from nlp_lab.unsupervised_views import (
    transition_view, export_transition_view, unsupervised_table,
    export_unsupervised_table,
)

view = transition_view(corpus, procedural, transitions)
graph = view["graph"]  # PAH_Shared graph-view contract
csv_text = export_transition_view(view, format="csv")
table = unsupervised_table(cooccurrence_report)
json_text = export_unsupervised_table(cooccurrence_report, format="json")
```

Pass the original transition options and sequence configuration when
nondefault. The graph projection retains source mappings. CSV exports are
sparse tables; JSON retains structured values and provenance. Writing files
remains an explicit caller operation. The graph projection is available to
the Shared viewer through the Python API.


### NLP-05A — Classification targets

```python
from nlp_lab.classification_targets import (
    TargetLabel, TargetSpec, TargetDecision, build_target_annotations,
)

spec = TargetSpec("category", (TargetLabel("check", "Check"),
                              TargetLabel("repair", "Repair")))
decisions = (TargetDecision(corpus.records[0].record_id, ("check",), "reviewer"),)
annotations = build_target_annotations(corpus, spec, decisions)
```

Use `mode="multi"` for multiple labels and optional parent IDs for hierarchy.
Parents are descriptive and are not automatically assigned. A null decision
label set means unresolved; omitted decisions are unreviewed. An empty tuple
is a reviewed empty multilabel target. Training splits remain explicit.


### NLP-05B — Supervised ML_Lab interoperability

```python
from nlp_lab.ml_supervised import SupervisedOptions, run_ml_supervised

options = SupervisedOptions("ridge", train_ids=tuple(train_record_ids),
                            test_ids=tuple(test_record_ids), max_dense_cells=1_000_000)
result = run_ml_supervised(corpus, vectors, annotations, spec, decisions,
                           options, parameter_grid={"alpha": [1.0]})
```

Supply disjoint source IDs and a locally installed ML_Lab. This bridge
supports single-label targets. Fit vocabulary and other learned transformations
on training data only before transforming held-out records. The bridge checks
source alignment and split overlap; it cannot certify upstream leakage absence.


### NLP-05C — Conventional text classification

```python
from nlp_lab.text_classification import TextClassificationConfig, classify_text

result = classify_text(
    corpus, annotations, spec, decisions, options,
    parameter_grid={"alpha": [1.0]},
    text_config=TextClassificationConfig("tfidf")
)
```

Use the explicit split in `SupervisedOptions`. Count or TF-IDF fitting uses
training records only. Inner cross-validation shares this training vocabulary;
strict fold-specific preprocessing requires a separate pipeline per fold.


### NLP-05D — Structured classification

```python
from nlp_lab.structured_classification import classify_targets

result = classify_targets(corpus, vectors, annotations, spec, decisions,
                          options, parameter_grid={"alpha": [1.0]},
                          include_ancestors=True)
```

For single-label multiclass targets, leave ancestor expansion disabled.
For multilabel targets, each label receives a binary model. Constant
training targets use constant predictions. Ancestor expansion affects
truth labels; inspect `hierarchy_violations` for inconsistent predictions.
The training and held-out split remains explicit.

### NLP-05E — Sentiment and contextual classification

```python
from nlp_lab.contextual_classification import ContextCue, ContextConfig, classify_context

rules = ContextConfig(
    (ContextCue("good", "positive", kind="sentiment"),
     ContextCue("bad", "negative", kind="sentiment"),
     ContextCue("pressure fault", "equipment")),
    sentiment_inverses=(("positive", "negative"), ("negative", "positive")),
)
result = classify_context(corpus, rules)
```

Inspect each row's state, scores and source offsets. The longest matching cue
wins at each token. Sentiment negation and modifiers use a preceding-token
window bounded by punctuation. The rule scores are uncalibrated and language
dependent. Ties and missing evidence produce no label.

### NLP-05F — Action and procedure classification

```python
from nlp_lab.procedural_classification import project_classification_units, classify_procedural

projected, links, excluded = project_classification_units(
    corpus, procedural, unit="action", review_statuses=("accepted",)
)
result = classify_procedural(
    corpus, procedural, spec, decisions, options,
    unit="action", parameter_grid={"alpha": [1.0]},
    review_statuses=("accepted",)
)
```

Use action IDs for target decisions and split IDs with `unit="action"`.
Use original source record IDs with `unit="procedure"`. Select
`review_statuses=("candidate",)` explicitly to include extracted candidates.
Ambiguous source analyses are excluded unless `include_ambiguous=True`.
Training and test units must come from distinct source records. Vocabulary
and IDF are fitted on training units. The result links predictions back to
original text spans. Multilabel targets and optional ancestor expansion use
the structured classification interface.

### NLP-05G — Combined textual and non-textual predictors

```python
from nlp_lab.combined_classification import PredictorColumns, classify_combined

result = classify_combined(
    source, corpus, spec, decisions, options,
    text_column_id="procedure",
    predictors=PredictorColumns(
        numeric=("duration",), categorical=("equipment",),
        excluded_targets=("outcome",), missing="indicator"
    ),
    parameter_grid={"alpha": [1.0]},
)
```

Use a corpus with exactly one selected text column from the same finalized
ML_Lab transfer. Split and decision IDs are corpus record IDs. Select predictor
columns explicitly and exclude target or post-outcome columns to avoid leakage.
The implementation cannot identify all indirect leakage. Numeric means and
category levels are fitted on training rows. Missing numeric values can use
the training mean and an indicator. Categories have separate missing and unseen
indicators. The default missing policy is `error`. Structured predictors for
all observed corpus rows are validated during transformation. Text and
structured features are retained in the result with their source revision.

### NLP-05H — Procedural associations with dataset variables

```python
from nlp_lab.procedural_associations import AssociationConfig, analyze_procedural_associations

report = analyze_procedural_associations(
    source, corpus, procedural, text_column_id="procedure",
    config=AssociationConfig(numeric=("duration",), categorical=("equipment",),
                             action_statuses=("accepted",)),
    procedure_membership=(),  # optional (corpus record ID, procedure ID) pairs
)
```

The corpus must select one text column from the same ML_Lab transfer.
Actions require explicit canonical IDs. Candidate actions require an explicit
status selection. Procedure groups come from supplied membership pairs.
Numeric associations use Pearson r for action presence, frequency and group
indicators. Categorical associations use Cramér's V for presence and membership.
Each result includes contributing record IDs and pairwise sample counts.
Missing pairs are excluded and constant variables yield null scores.
These descriptive statistics do not establish causality or significance.

### NLP-05I — Outcome and duration modeling

```python
from nlp_lab.outcome_modeling import RegressionTarget, model_outcome

result = model_outcome(
    source, corpus, options,
    target=RegressionTarget(start_column_id="started", end_column_id="finished",
                            unit="minutes"),
    predictors=predictors, text_column_id="procedure",
    parameter_grid={"alpha": [1.0]},
)
```

Use `RegressionTarget(column_id="outcome")` for a numeric outcome.
`SupervisedOptions` supplies the regression estimator ID and explicit split.
Duration timestamps must be ISO strings with time zones. Durations are elapsed
time in seconds, minutes or hours. Target columns must be excluded from
predictors. Missing selected targets and negative durations are rejected.
The result contains held-out predictions and metrics. Undefined metrics are null.

### NLP-05J — Prediction interpretation and source-text attribution

```python
from nlp_lab.prediction_interpretation import interpret_classification

result = interpret_classification(
    source, corpus, spec, decisions, options,
    predictors=predictors, text_column_id="procedure",
    parameter_grid={"alpha": [1.0]}, max_features_per_record=100,
)
```

Use `interpret_outcome` with a `RegressionTarget` for numeric outcomes or durations.
The result contains the model report and held-out interpretations. Each text
attribution masks one vocabulary feature and reports the original score minus
the masked score. Classification holds the original predicted class fixed.
All occurrences of the term share one attribution and retain source offsets.
Structured predictors remain fixed. TF-IDF is not renormalized after masking.
Scores are model-dependent and do not establish causality. Multilabel models
are outside this interface. Classifiers must expose compatible probability or
decision scores.

### NLP-05K — Modeling workbench

Open **Modeling** in the native shell, load the current corpus, and assign
training and test records. For single-label classification, edit the label
definitions and reviewer in the JSON configuration, then select labels in the
record table. Reload the page of records after editing label definitions.
Multilabel decisions can be entered directly as arrays in the JSON.

For combined modeling, set `text_column_id` to the selected source column and
`predictors` to an object such as

```json
{"numeric":["duration_estimate"],"categorical":["equipment"],"excluded_targets":["outcome"],"missing":"indicator"}
```

For regression set `task` to `regression` and `target` to
`{"column_id":"outcome","start_column_id":null,"end_column_id":null,"unit":"seconds"}`.
For duration use a null column_id and explicit start/end columns.
Choose an ML_Lab regression estimator and parameter grid. Enable `interpret`
for combined single-label classification or regression to include text masking
attributions. Text-only classification uses null predictors and text_column_id.
Use explicit target exclusions and avoid post-outcome predictors.

Runs execute locally on demand. Download the JSON result before leaving the
session. The workbench does not register or save datasets.

### NLP-09A — Reproducible experiment configuration

Configure a run in **Modeling**, then open **Experiments** and pin the current
configuration. Validate or run the plan against the current corpus. Download
the plan and run JSON locally. A saved plan can be loaded for replay.

```python
from nlp_lab.experiments import prepare_experiment, validate_experiment, run_experiment

plan = prepare_experiment(corpus, source, experiment_id="trial-01", config=modeling_config)
check = validate_experiment(plan, corpus, source)
result = run_experiment(plan, corpus, source)
```

Pass `source=None` for text-only classification. The plan pins corpus identity,
selection, the matrix binding for combined runs, configuration and runtime
metadata. Validation checks structure and source identity without training.
Estimator compatibility is checked when running. Runtime differences are
rejected by default. Use `strict_runtime=False` only when deliberately
allowing drift. The run records the comparison. Package versions and Python
source hashes cannot certify identical results across hardware or dependency
builds. Plans contain target decisions and may be sensitive. Store them locally.

### NLP-09B — Reference annotations and ground-truth datasets

Open **Experiments → Reference annotations** to create a dataset for all
current corpus records or an explicit JSON array of record IDs. Load and
download reference drafts as local JSON. Select a record, identify the reviewer
and append a decision. For span tasks, select original text and add a labeled
span. Offsets count Unicode code points.

```python
from nlp_lab.reference_datasets import (
    ReferenceSpec, create_reference_dataset, append_reference_event,
    reference_projection,
)

spec = ReferenceSpec("segments", "spans", ("segment",), minimum_reviewers=2)
rid = corpus.records[0].record_id
draft = create_reference_dataset(corpus, spec, (rid,))
draft = append_reference_event(
    draft, corpus, record_id=rid, reviewer="reviewer-1", role="annotator",
    state="annotated", value=[{"start": 0, "end": 4, "label": "segment"}],
)
projection = reference_projection(draft, corpus)
```

Tasks are `spans`, `single_label`, `multi_label` and `numeric`.
An empty span or multilabel array is an explicit negative annotation.
Use `state="unresolved"` with a null value when a reviewer cannot decide.
Revisions must cite the reviewer's prior event via `supersedes`.
Adjudications cite all current annotator event IDs as `evidence_event_ids`.
A later annotator revision invalidates an earlier adjudication. Agreement
uses exact normalized values, including numeric JSON representation.
Use `require_complete=True` on projection to reject incomplete datasets.
Reviewer IDs and checksums provide provenance consistency without authenticating
reviewers. Keep annotation files local.

### NLP-09C — Segmentation accuracy evaluation

```python
from nlp_lab.context_segmentation import ContextSegmentationConfig
from nlp_lab.segmentation_evaluation import (
    SegmentationEvaluationConfig, run_segmentation_evaluation,
)

report = run_segmentation_evaluation(
    corpus, reference_dataset, ContextSegmentationConfig(),
    SegmentationEvaluationConfig(reference_label="segment", boundary_tolerance=2),
)
```

Use a reviewed span reference dataset. Select the label representing segments.
Exact spans require identical start and end offsets. Boundaries are the starts
of segments after the first, measured in Unicode code points. Tolerant
matching pairs boundaries one-to-one within the selected distance. Delimiters
are ignored. Segments must be nonempty and nonoverlapping.

The report includes per-record matches and micro precision, recall and F1.
Undefined metrics are null. Unresolved references raise an error by default.
Set `incomplete="exclude"` to list and exclude them. The native Experiments
panel also supports evaluation and local JSON download.

### NLP-09D — Entity and action extraction evaluation

```python
from nlp_lab.extraction_evaluation import (
    ExtractionEvaluationConfig, evaluate_entity_extraction, evaluate_action_extraction,
)

entity_report = evaluate_entity_extraction(corpus, reference_dataset, ner_artifact)
action_report = evaluate_action_extraction(
    corpus, reference_dataset, procedure_artifact,
    ExtractionEvaluationConfig(label_mode="span", min_iou=0.5, ambiguous="exclude"),
)
```

Use reviewed span references with offsets in original Unicode code points.
Exact and overlap metrics use one-to-one maximum-cardinality matching.
Overlap uses intersection over union. Ties are deterministic, with no guarantee
of maximum total overlap. Typed action evaluation requires canonical IDs on
all predicted actions. Span-only evaluation ignores labels. Undefined metrics
are null. Incomplete references and unsuccessful predictions raise by default
and can be explicitly excluded. Ambiguous action rows can also be included
explicitly. The Experiments panel supports local rule-based candidates and
downloads the report as JSON.

### NLP-09E — Normalization and semantic equivalence evaluation

```python
from nlp_lab.normalization import NormalizationConfig
from nlp_lab.equivalence_evaluation import (
    evaluate_normalization, build_equivalence_reference, evaluate_equivalence, EquivalenceConfig,
)

normalization_report = evaluate_normalization(
    corpus, canonical_text_reference,
    NormalizationConfig(case="casefold", whitespace="collapse_all", strip_edges=True),
)
pair_reference = build_equivalence_reference(corpus, [
    {"left": left_record_id, "right": right_record_id, "equivalent": True, "reviewer": "reviewer-1"},
])
pair_report = evaluate_equivalence(corpus, pair_reference, EquivalenceConfig())
```

Canonical-text references use reviewed single labels containing the expected
text. Normalization is scored by exact string equality. Pair judgments use
explicit record IDs and reviewer IDs. Duplicate unordered pairs are rejected.
Pair methods include normalized exact equality, token Jaccard and cosine of
locally supplied word-vector means. Cosine requires an explicit
`LocalWordEmbeddingProvider` and reports token coverage. These scores are
proxies for equivalence and require independently judged pairs and a suitable
threshold. Missing, empty or unscorable pairs raise by default and can be
listed with `unavailable="exclude"`. Undefined metrics are null. The native
Experiments panel supports both evaluations and local JSON downloads.

### NLP-09F — Procedure reconstruction and sequence evaluation

```python
from nlp_lab.procedure_evaluation import ProcedureEvaluationConfig, evaluate_procedure

report = evaluate_procedure(
    corpus, reviewed_procedure, candidate_procedure,
    ProcedureEvaluationConfig(unavailable="error", ambiguous="exclude", cycles="error"),
)
```

Both artifacts must refer to the same corpus revision. Reference actions and
relations must be accepted or rejected. Candidate and accepted predictions
are evaluated. Actions align by exact original source span. Duplicate included
spans are rejected as ambiguous.

Direct precedence normalizes `follows` to `precedes`. Implied precedence
compares transitive reachability in acyclic graphs. Structural comparisons
cover conditional, repeated, unordered, concurrent and alternative relations.
Unordered, concurrent and alternative relations are symmetric. Exact graph
accuracy compares actions, implied precedence and structural relations.
Mention order supplies no precedence evidence.

Reports contain micro precision, recall and F1, reversed-order counts,
per-record discrepancies and excluded records. Undefined metrics are null.
The Experiments panel accepts local procedural JSON files. The Procedural
Workbench can export the underlying procedural artifact. Reference relations
must be explicitly reviewed before using them as ground truth.

### NLP-09G — Classification and clustering evaluation

```python
from nlp_lab.model_evaluation import (
    import_ml_predictions, evaluate_model, ModelEvaluationConfig,
)

predictions = import_ml_predictions(corpus, ml_result)
report = evaluate_model(corpus, reviewed_reference, predictions,
                        ModelEvaluationConfig(missing="exclude", noise="exclude"))
```

Evaluation requires compatible local ML_Lab metric dependencies. Supported
results include NLP_Lab supervised, text classification, structured
classification and clustering projections. Explicit predictions can also be
bound with `build_evaluation_predictions`. Reference labels must match the
prediction taxonomy. Cluster IDs are arbitrary and agreement metrics are
invariant to their renaming. Noise is identified by cluster ID -1.

Single-label reports include ML_Lab metrics, per-label counts and confusion
entries. Multilabel reports include per-label ML_Lab metrics, micro scores and
subset accuracy. Clustering reports use ML_Lab external agreement metrics.
Missing references and predictions raise by default and can be excluded
explicitly. Reports evaluate existing predictions without training models.
Use the Experiments panel to load a local prediction result and download the
evaluation JSON.

### NLP-09H — Comparative preprocessing and representation experiments

```python
from nlp_lab.comparative_experiments import run_comparative_experiment

variants = [
    {"name": "count", "normalization": {}, "morphology": None,
     "representation": "count", "vectorizer": {}},
    {"name": "tfidf", "normalization": {"case": "casefold", "unicode_form": "NFC"},
     "morphology": None, "representation": "tfidf", "vectorizer": {}},
]
report = run_comparative_experiment(corpus, modeling_config, variants)
```

Use a text-only single-label classification Modeling configuration. All
variants share the same explicit train/test IDs, estimator, seed and search
grid. The first variant is the baseline. Normalization and optional morphology
are applied per record. Morphology joins derived word tokens, so punctuation
is removed. Count and TF-IDF vocabularies and IDF are fitted on training
records only.

ML_Lab internal cross-validation uses vectors fitted on the full training
split. Its scores do not estimate a fully nested preprocessing pipeline.
Holdout differences are descriptive and are not used to select a winner.
The Experiments panel runs comparisons locally and downloads the report,
including configurations, fitted vectorizers, source links and metric differences.

### NLP-09I — Conventional, neural and local LLM comparisons

```python
from nlp_lab.method_comparison import prepare_llm_request, run_local_llm, compare_methods

request = prepare_llm_request(corpus, modeling_config, example_ids=())
# Supply a trusted local adapter implementing describe() and classify(request).
response = run_local_llm(corpus, modeling_config, local_adapter, example_ids=())
report = compare_methods(corpus, modeling_config,
                         {"estimator_id": "mlp", "parameter_grid": {"max_iter": [200]}},
                         llm_response=response)
```

Use a text-only single-label Modeling configuration with a conventional
baseline. ML_Lab fits the baseline and MLP with the same split and preprocessing.
The optional LLM request contains holdout text without labels and only the
explicitly selected training examples. The adapter returns a response with
the request checksum, local model descriptor, settings and one status/label
row per input. The response schema is `nlp-lab.llm-classification-response@1`.

No LLM runtime, model download or remote endpoint is included. The caller
supplies a trusted local adapter or imports its response JSON. Provider
declarations and checksums establish consistency and cannot prove offline
execution. The native Experiments panel can export requests and import
responses. Missing LLM responses are reported as not supplied. With
`unavailable="exclude"`, abstained or failed records are excluded from every
method's metrics. Holdout scores are descriptive. ML_Lab's internal CV uses
vectors fitted on the full training split.

### NLP-09J — Training/test separation and leakage checks

```python
from nlp_lab.split_audit import (
    SplitPolicy, audit_splits, run_guarded_modeling, run_audited_folds,
)

audit = audit_splits(
    corpus, {"train": train_ids, "validation": validation_ids, "test": test_ids},
    SplitPolicy(duplicates="normalized", require_groups=True),
    groups=record_group_ids,
)
run = run_guarded_modeling(corpus, None, modeling_config, audit)
# Optional explicit outer folds within train_ids only.
fold_report = run_audited_folds(corpus, modeling_config, audit, folds)
```

The audit checks record overlap, duplicate text across splits and supplied
groups. Optional temporal checks require timezone-aware ISO 8601 timestamps
with strictly increasing split boundaries. Missing text is a violation.
Blank text and unassigned records are reported. Set `require_complete` to
reject unassigned records. Group IDs and timestamps are caller-supplied.

The guarded run verifies the audit and exact Modeling train/test membership.
Grouped proposals preserve connected duplicate and group components.
Temporal proposals require an explicit split instead. Proposals do not change
the Modeling configuration.

Outer folds use `{"train": [...], "validation": [...]}` records within the
training split. Each fold fits its own text vocabulary and IDF. A single fixed
parameter combination is required. ML_Lab internal CV remains ungrouped and
uses full fold-training vectors. Outer evaluation does not certify the
internal CV scores. The Experiments panel supports audits, proposals, guarded
runs and fold reports with local JSON downloads.

### NLP-09K — Computational performance and resource benchmarking

```python
from nlp_lab.benchmarks import BenchmarkOptions, run_benchmarks

# Call from a guarded Python entry point when using multiprocessing.
if __name__ == "__main__":
    report = run_benchmarks(corpus, [
        {"name": "count", "task": "count", "config": {}},
        {"name": "tfidf", "task": "tfidf", "config": {}},
    ], BenchmarkOptions(warmups=1, repetitions=3, timeout_seconds=120))
```

Supported tasks are normalize, tokenize, count, tfidf and classification.
Classification accepts a text-only single-label Modeling configuration with
`n_jobs=1`. Each case runs in a fresh spawned process. Warmups and repetitions
share that process. The timeout covers startup and the entire case.
Numerical thread limits require local threadpoolctl for classification.

Reports include wall and process CPU time, source-record throughput, output
hash stability and process peak RSS where available. RSS is a lifetime
high-water mark including imports and warmups. Optional Python allocation
tracing adds overhead and excludes native allocations. Speedup is reported
only for cases sharing the first case's task. Workload differences still
affect comparability.

The Experiments panel runs benchmarks explicitly and downloads JSON locally.
GPU telemetry and hardware discovery are disabled. No model or dependency
downloads are performed.

### NLP-09L — Experiment archives and comparison

Select local JSON experiment artifacts or one exported JSON bundle in Experiments.
Verify the artifacts, choose a baseline as `[artifact ID, series name]`, and
compare. An empty series name denotes a single-result artifact. Direction
overrides use a JSON object such as `{"accuracy":"higher"}`. Unknown or
mismatched evaluation contexts produce no deltas. Differences are descriptive.

The `nlp_lab.experiment_archive` API provides `build_bundle`,
`validate_bundle`, `compare_bundle`, `save_bundle` and `load_bundle`.
Use `format="zip"` for deterministic ZIP output. Existing paths are protected
unless `overwrite=True` is explicitly supplied. Reading accepts a configurable
`max_bytes` limit. Checksums establish content integrity and do not authenticate
authors or establish scientific validity. No training or external communication
occurs during archive inspection.

### NLP-11A — Native registration

The package declares `pah.modules` and `pah.runtimes` entry points for
`nlp_lab`. Inspect the declaration without starting a server:

```bash
python -m nlp_lab --module-manifest
```

The runtime adapter owns a loopback UI per adapter instance. A host can also
use its process launch specification to run `python -m nlp_lab.process_ui`
with `PAH_MODULE_INSTANCE_ID`, `PAH_MODULE_RUNTIME_DIR` and
`PAH_MODULE_PORT`. The supervisor supplies an existing runtime directory and
a port. No corpus is opened implicitly. The native UI requires compatible
local PAH_Shared assets. The manifest lists native API capabilities; optional
ML_Lab integration is resolved only when explicitly requested.

Package metadata must be refreshed after applying this patch for host
entry-point discovery. Use the existing local environment and local build
tools, for example `python -m pip install --no-index --no-deps --no-build-isolation -e .`.
Actual PAH installation and hosted acceptance remain to be verified.

### NLP-11C — Computation Lab configuration

NLP_Lab accepts an explicit, versioned navigation configuration. The default
includes all workbenches in their native order. Example local JSON

```json
{
  "schema": "nlp-lab.computation-config@1",
  "workbench_order": ["corpus", "modeling", "experiments"],
  "initial_workbench": "modeling"
}
```

Start standalone with `python -m nlp_lab --computation-config config.json`.
An adapter context may supply `computation_lab: {"nlp_lab": <configuration>}`.
Other modules' sections are ignored by NLP_Lab. The process launch specification
passes the validated configuration through `NLP_LAB_COMPUTATION_CONFIG`.
Inspect the active configuration at `/api/computation/config`.

Workbench visibility affects navigation. Scientific APIs and permission policy
remain independent. No data is opened and no analysis is launched by configuration.
The host must explicitly pass the composition to each module; hosted acceptance
has not yet been verified.

### NLP-11D — ML_Lab artifact exchange

In Modeling, download a typed matrix exchange for the active corpus. Original
text is included only when explicitly selected. Import a source-bound NLP/ML
classification or clustering result to download validated predictions.

The `nlp_lab.ml_exchange` API additionally accepts a source-bound numerical
representation and optional feature labels. `build_ml_exchange` produces a
portable bundle; `write_ml_exchange` writes a new local file, and
`read_ml_exchange` can replay against the original corpus and representation.
`verify_ml_decoder` optionally checks the actual local ML_Lab decoder.

The bundle contains the Shared matrix payload and its NLP lineage.
`import_ml_result` accepts supported source-bound NLP/ML result projections,
including workbench wrappers. It preserves missing predictions as absent rows.
Unbound external models and arbitrary raw ML result tables are unsupported.
Checksums establish consistency. No dataset is registered or activated in
ML_Lab by these operations. Existing owner publication remains explicit.

### NLP-11E — Scientific context

An optional `nlp-lab.scientific-context@1` declaration identifies a project,
dataset revision and study. The dataset must pin the exact active corpus and
selection. Matrix corpora also require the full matrix binding. Example for a
native corpus, with the SHA-256 placeholder replaced by its actual corpus hash

```json
{
  "schema": "nlp-lab.scientific-context@1",
  "project": {"id": "project-1", "label": "Procedure study"},
  "dataset": {
    "id": "dataset-1",
    "revision": "r1",
    "corpus_sha256": "<64 lowercase hex characters>",
    "selection_sha256": null,
    "matrix_binding": null
  },
  "science": {
    "study_id": "study-1",
    "objectives": ["Compare procedure descriptions"],
    "variables": [{"id": "outcome", "role": "outcome", "description": "Observed outcome"}]
  }
}
```

Start with `python -m nlp_lab --scientific-context context.json` and the
appropriate explicit corpus arguments. A host adapter may supply the same
object as `scientific_context` in its context. The process specification passes
it through `NLP_LAB_SCIENTIFIC_CONTEXT`.

The local status endpoint reports whether the declaration matches the active
corpus. Modeling can export a binding receipt for supported source-bound
artifacts. Receipts pin the declaration, workspace, projection and artifact.
Study roles and project IDs are caller declarations. Context never opens data,
grants access or changes scientific settings. The envelope is an NLP-side
adapter contract pending host adoption.

### NLP-11F — Standalone and hosted parity

The CLI, PAH adapter and supervised process use the same native launch path.
Source declarations are validated without opening files during discovery.
Actual source opening occurs at launch. All three paths require compatible
local Shared UI assets. Run `python -m nlp_lab --check` for diagnostics.

A host may explicitly supply `nlp_lab_sources` in the adapter context. For
example, a native source declaration contains

```json
{
  "schema": "nlp-lab.launch-sources@1",
  "kind": "native",
  "path": "/absolute/path/to/input.txt",
  "format": "text",
  "columns": null,
  "corpus_id": "native-workbench",
  "source_id": "explicit-native"
}
```

The process specification passes this declaration through `NLP_LAB_SOURCES`.
The same contract supports `matrix` with `path` and `manifest`, and
`ml_lab` with `path`, `header_mode`, `collection_manifest`, `columns`,
`all_columns` and `format`. ML source opening requires the local owner API.
Only the explicit standalone publication option writes through ML_Lab.
No host-side source discovery or publication occurs. PAH adoption remains
subject to host integration testing.

### NLP-11G — Instance and workspace isolation

Each launched native server owns its corpus selection, procedural draft and
request token. A host may supply `instance_id` and `workspace_id` in the
adapter context. The supervisor supplies `PAH_MODULE_INSTANCE_ID` and receives
the workspace identity through `NLP_LAB_WORKSPACE_ID`. Standalone launch also
accepts `--instance-id` and `--workspace-id`. Omitted identities are generated
per server.

Browser writes require the server's token in `X-NLP-Instance-Token`. Local API
clients can obtain it from `/api/shell` and must also send the matching local
Origin for POST requests. Tokens rotate on server restart. The
`/api/instance` endpoint returns public identity information only.

These checks scope browser requests and in-memory state. They do not provide
OS-level isolation or protect against a trusted local client that can access
the server. Separate servers sharing a workspace do not share live drafts.

### NLP-11H — Ordered chunk processing

Use `ChunkPlan.create(corpus, chunk_size, operation_id, config)` and
`process_chunks(plan, transform, checkpoint=..., cancelled=...)` from
`nlp_lab.chunk_processing`. Each yielded chunk carries ordered record IDs,
results, elapsed time and a checkpoint. Persist the result before saving its
checkpoint. Resuming an interrupted chunk repeats that chunk. The caller must
keep the operation ID and configuration consistent with the transform.

Chunking bounds temporary result batches. The input corpus is still in memory.
Execution is sequential and cancellation is checked between chunks.

### NLP-11I — Offline diagnostics

Run `python -m nlp_lab --check-offline` for a JSON report and exit status.
A fresh interpreter exercises representative native corpus, tokenization,
local embedding, chunk and manifest paths with optional imports and selected
network/process audit events blocked. The probe never installs dependencies.
It covers these paths only and is not an OS security boundary.

The native Python APIs need no optional scientific packages for the checked
operations. The standalone/hosted UI still requires compatible local
PAH_Shared assets. ML_Lab transfer requires its explicitly installed owner.
Use `python -m nlp_lab --check` to inspect UI readiness separately.

### NLP-11J — Procedural acceptance

Run `python -m nlp_lab.procedural_acceptance` for a JSON report and exit status.
The synthetic fixture exercises irregular clauses, source-bound review,
feature projections and evaluation against explicitly declared spans.
It does not establish accuracy on your own data or certify the hosted UI.
