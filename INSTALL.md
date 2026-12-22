# Install NLP_Lab

## Requirements

Use Python 3.10 or newer and a local checkout of NLP_Lab. The native Python
analysis APIs use the standard library. The workbench UI requires local
PAH_Shared 0.4.2 or a compatible stable 0.4.x release with the LCF-01 assets.
ML_Lab is optional and is needed for owner-specific transfer operations.

## Local environment

From the NLP_Lab repository root on Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
PIP_NO_INDEX=1 python -m pip install --no-build-isolation --no-deps -e .
```

Editable installation requires setuptools 61 or newer and the environment's
editable-build tooling to be present locally. If these are unavailable, use
source mode below or provision the tooling through your approved local process.
The commands here disable package-index access and dependency resolution.

For source mode without installation:

```bash
export PYTHONPATH="$PWD/src"
python -m nlp_lab --check-offline
python -m nlp_lab.procedural_acceptance
```

These checks exercise representative native paths. They do not require the UI
or certify every provider and workflow.

## Shared workbench

Use your patched local PAH_Shared checkout. Replace the path below with its
actual location. Install it into the same environment if you want an editable
installation:

```bash
SHARED=/absolute/path/to/PAH_Shared
PIP_NO_INDEX=1 python -m pip install --no-build-isolation --no-deps -e "$SHARED"
python -m nlp_lab --check
python -m nlp_lab --port 0
```

Open the printed loopback URL. Stop the server with Ctrl+C. Alternatively,
use local sources without installing:

```bash
SHARED=/absolute/path/to/PAH_Shared
PYTHONPATH="$PWD/src:$SHARED/src" python -m nlp_lab --check
PYTHONPATH="$PWD/src:$SHARED/src" python -m nlp_lab --port 0
```

The Shared asset check verifies the loaded version and required files.
The diagnostic also reports loaded paths and installed distribution versions.
A matching version does not establish identical source revisions.

## ML_Lab and PAH

For ML_Lab owner integration, install the compatible local ML_Lab checkout
and its required local dependencies in the same environment. For source-only
sessions, add its `src` directory to `PYTHONPATH` alongside Shared and NLP_Lab.
Shared matrix decoding requires PAH_Shared. Native CSV/TSV/JSON ingestion
does not require ML_Lab.

PAH discovers the `pah.modules` and `pah.runtimes` entry points from the
installed NLP_Lab distribution. Install NLP_Lab and Shared in the environment
used by the host. The manifest can be inspected locally with:

```bash
python -m nlp_lab --module-manifest
```

Host installation and live workspace acceptance must be verified in your
PAH environment. The standalone shell binds to loopback only.

## Diagnostics and tests

```bash
python -m nlp_lab --check
python -m nlp_lab --check-offline
python -m nlp_lab.procedural_acceptance
python -m unittest discover -s tests -v
```

For source mode, set the `PYTHONPATH` values above first. Shared integration
tests skip when the local dependency is unavailable. Browser tests require
their own local browser tooling and may need additional setup. No command
above downloads models or installs optional dependencies automatically.

If the UI check fails, inspect `pah_shared.source`, `loaded_version`,
`distribution_version`, `version_mismatch` and `ui.missing` in the report.
Check the active interpreter with `python -m pip --version`. Verify the
local Shared checkout contains LCF-01 before reinstalling it. If PAH uses
another interpreter, run the same diagnostic there.

## Release validation

From the source checkout:

```bash
PYTHONPATH=src python -m nlp_lab.release_check --root .
PYTHONPATH=src python -m nlp_lab.release_check --root . --run-tests
```

The second command runs the local regression suite in a child process.
It excludes the two named Chromium-dependent tests and reports exclusions
and skips. Add local Shared and ML_Lab `src` paths to `PYTHONPATH` for
integrated coverage. Use `--timeout 600` to increase the test timeout.
A passing report covers the checks performed. Verify browser and PAH-hosted
acceptance separately before publishing. The command does not publish,
install packages or change the checkout.
