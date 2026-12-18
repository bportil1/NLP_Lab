# NLP_Lab

**Prepared & authored by Bryan Portillo**

Local-first scientific natural-language and procedural analysis. NLP_Lab is an independent application intended to participate in the PAH Computation Lab alongside ML_Lab and Hierarchical Modeling Lab.

**Current status:** NLP-00A foundation, NLP-00B source-backed ownership audit and NLP-00C boundary contracts (ML_Lab 0.32.0 and PAH_Shared 0.4.1 snapshots). NLP-00D adds a native read-only workbench shell consuming the shared LCF-01 rail and table. NLP-00E adds local runtime guards and dependency diagnostics using the canonical Shared external policy. NLP-01A introduces immutable original text records and ordered corpus objects. No ingestion UI, analytical engines, provider backends or complete cross-application transfers are implemented yet.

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

Open the printed loopback URL. The shell binds only to `127.0.0.1`; port 0 selects an available port. Ctrl+C stops it. `/health` reports shell asset readiness separately from analytical readiness, which is false at this stage. The optional `ui` extra declares the Shared dependency for packaging; no automatic installation or download is performed by the application. Without the required assets, the page reports a diagnostic rather than rendering an independent replacement rail. Workbench selections are navigation only, not completed stages or executable operations. No dataset is opened or modified. Hosted PAH registration, scientific workflows and actual provider-specific enforcement remain pending.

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

This is an in-memory example, not a file import or analysis operation. Native source IDs and revisions must be supplied by the source owner; the ingestion adapter will establish source fingerprints and record identities in NLP-01B. Matrix records instead reuse `TextCellRef` and `TextSelection` from NLP-00C. A matrix corpus requires every selected cell, including absent, null and empty cells, in explicit row-major selection order. Record identity is independent of display position or text equality but is scoped to the original source revision/export. Corpus pins also include input states, original text hashes and order. Never use a record hash alone as proof of content equality or as a cross-revision join key. Preserve the original matrix manifest alongside the corpus. See the contracts document for validation boundaries. Full import, grouping, feature joining, persistence, chunked processing and text analysis remain pending.
