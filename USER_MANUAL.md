# NLP_Lab User Manual

## Choose a source

NLP_Lab works with original text records and source-bound derived results.
Choose a native file, a finalized Shared matrix export, or an ML_Lab source.
The application opens only the source you explicitly select.

For the local workbench, first follow [INSTALL.md](INSTALL.md) to make the
Shared UI assets available. From the repository root, with the environment
activated, launch an empty workbench with:

```bash
python -m nlp_lab --port 0
```

Open the loopback URL printed in the terminal. Each launch has its own
workspace state. Ctrl+C stops that instance. Changes to a draft are held in
memory; export what you need before stopping or reloading the session.

## Open native text

Create a small JSON source locally:

```bash
cat > /tmp/nlp-procedures-example.json <<'JSON'
[
  {"procedure": "inspect label \"A, B\"; reset switch"},
  {"procedure": "inspect panel, reset dial"},
  {"procedure": ""},
  {"procedure": null},
  {}
]
JSON
python -m nlp_lab --native-file /tmp/nlp-procedures-example.json \
  --native-format json --native-column procedure
```

Use a different path if that example file already exists. CSV and TSV require
an explicit header and at least one `--native-column`; repeat the option to
select more columns. Quoted fields may contain newlines or delimiters.
JSON object arrays preserve the distinction between absent keys, null and
empty strings. Plain text uses `--native-format text` without a column.
Input is strict UTF-8 in the launcher.

## Open an ML_Lab text column

Use a finalized Shared matrix export and its matching manifest:

```bash
python -m nlp_lab --matrix /absolute/path/matrix.tsv \
  --manifest /absolute/path/matrix.tsv.matrix.json
```

In **Data & Corpus**, inspect the visible text columns, select and order the
columns, then use the proposed column layout. The validated selection is
bound to the export revision. Reopen the source if the export changes.
Numeric columns are not converted to text.

For an ML_Lab source requiring the owner adapter, use the explicit source
and header interpretation. Column names must match the source:

```bash
python -m nlp_lab --ml-source /absolute/path/data.csv \
  --ml-header-mode present --ml-column Procedure
```

ML_Lab must be available locally. Use `--ml-all-columns` instead of
`--ml-column` only when all columns are intended. Publishing to an ML_Lab
project requires the separate explicit `--ml-publish-project` option and
a compatible owner project. Review the local ML_Lab project path first.

## Review procedures

Open **Procedural Analysis** after selecting the corpus. Supply the action
vocabulary and terminology rules in the workbench. For example:

```json
{
  "verbs": ["inspect", "reset"],
  "terms": [
    {"canonical_id": "inspect", "label": "Inspect", "aliases": ["inspect"]},
    {"canonical_id": "reset", "label": "Reset", "aliases": ["reset"]}
  ],
  "target_markers": {},
  "detail_cues": [],
  "units": [],
  "english_execution": false
}
```

Run the draft explicitly, inspect each source record and review candidate
actions. Accepted, rejected and needs-review decisions produce a new draft.
The original text remains unchanged. Commas inside quoted text are protected;
verb-led commas, semicolons and newlines can separate candidates. Unknown
clauses and unbalanced punctuation may require review.

Mention order alone does not establish execution order. A candidate does
not prove that an action was performed or succeeded. Use the source spans and
inspection diagnostics before interpreting the result.

## Export and reuse

Export the reviewed procedural artifact or linked tables from the workbench.
Action features retain missing and ambiguous states under the default policy.
For an ML_Lab-bound source, use the explicit feature transfer to produce
a source-row-bound export. Verify the transfer before importing it into
ML_Lab. The transfer does not activate a dataset in ML_Lab.

For a reproducible headless example using the JSON file above:

```python
from nlp_lab.ingestion import ingest_native_file
from nlp_lab.procedural_workbench import run_procedural_workbench, validate_workbench

corpus = ingest_native_file(
    "/tmp/nlp-procedures-example.json", format="json", columns=["procedure"],
    corpus_id="example", source_id="example-file"
).corpus
rules = {
    "verbs": ["inspect", "reset"],
    "terms": [
        {"canonical_id": "inspect", "label": "Inspect", "aliases": ["inspect"]},
        {"canonical_id": "reset", "label": "Reset", "aliases": ["reset"]},
    ],
    "target_markers": {}, "detail_cues": [], "units": [], "english_execution": False,
}
draft = run_procedural_workbench(corpus, rules)
bundle = validate_workbench(draft.bundle(), corpus)
print(bundle["result_sha256"])
print(bundle["action_matrix"]["shape"])
```

Use `review_procedural_workbench` with the current workbench digest and
explicit action decisions to create a reviewed draft. Validation replays
the source-bound projections. Changed sources or stale draft digests reject.

## Diagnostics

```bash
python -m nlp_lab --check
python -m nlp_lab --check-offline
python -m nlp_lab.procedural_acceptance
```

The offline check exercises representative native paths. The procedural
acceptance command uses a synthetic fixture with declared reference spans.
Neither certifies accuracy on your own data. For dependency failures, follow
[INSTALL.md](INSTALL.md). Detailed API examples remain in [README.md](README.md).
