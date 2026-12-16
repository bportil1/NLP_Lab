# NLP_Lab

**Prepared & authored by Bryan Portillo**

Local-first scientific natural-language and procedural analysis. NLP_Lab is an independent application intended to participate in the PAH Computation Lab alongside ML_Lab and Hierarchical Modeling Lab.

**Current status:** NLP-00A foundation, NLP-00B source-backed ownership audit and NLP-00C boundary contracts (ML_Lab 0.32.0 and PAH_Shared 0.4.1 snapshots). No analytical engines, graphical interface, provider execution or complete cross-application transfers are implemented yet.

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

Python 3.10 or newer. No runtime third-party dependencies are required by this foundation.

From the repository root on Linux:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Optional local editable installation, **only if** the active environment already contains a compatible setuptools build backend and required build tooling:

```bash
PIP_NO_INDEX=1 python -m pip install --no-build-isolation --no-deps -e .
python -c 'import nlp_lab; print(nlp_lab.__version__)'
```

No application launch command exists at this stage. Do not interpret a successful package import as a working NLP application.
