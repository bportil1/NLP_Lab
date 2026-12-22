"""Local release-readiness checks. No publishing, installation or host changes.

Run from the source checkout with PYTHONPATH=src or an editable installation.
The optional test worker excludes two browser tests requiring local Chromium.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from . import __version__
from .contracts import _json_digest

SCHEMA = 'nlp-lab.release-check@1'
BROWSER_EXCLUSIONS = frozenset({'test_actual_shared_browser', 'test_browser_missing_shared'})
ROOT_DOCS = ('README.md', 'USER_MANUAL.md', 'INSTALL.md', 'NLP_LAB_ROADMAP.md',
             'NLP_LAB_PROGRESS.md', 'NLP_LAB_CONTRACTS.md', 'NLP_LAB_CAPABILITY_AUDIT.md')


def _test_worker(root):
    import io
    import unittest

    def leaves(suite):
        for item in suite:
            if isinstance(item, unittest.TestSuite):
                yield from leaves(item)
            else:
                yield item

    suite = unittest.defaultTestLoader.discover(str(root / 'tests'))
    selected, excluded = [], []
    for test in leaves(suite):
        if test._testMethodName in BROWSER_EXCLUSIONS:
            excluded.append(test.id())
        else:
            selected.append(test)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=1).run(unittest.TestSuite(selected))
    return {'passed': result.wasSuccessful() and bool(selected),
            'run': result.testsRun, 'skipped': len(result.skipped),
            'excluded': sorted(excluded), 'failures': [t.id() for t, _ in result.failures],
            'errors': [t.id() for t, _ in result.errors],
            'unexpected_successes': [t.id() for t in result.unexpectedSuccesses]}


def release_check(root='.', *, run_tests=False, timeout=300):
    root = Path(root).resolve()
    checks = []

    def check(name, passed, detail=None):
        checks.append({'name': name, 'passed': bool(passed), 'detail': detail})

    for name in ROOT_DOCS:
        path = root / name
        check('document:' + name, path.is_file() and path.stat().st_size > 0)
    project = root / 'pyproject.toml'
    text = project.read_text(encoding='utf-8') if project.is_file() else ''
    project_section = re.search(r'(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)', text)
    version_match = re.search(r'(?m)^version\s*=\s*"([^"]+)"',
                              project_section.group(1) if project_section else '')
    check('project_version', bool(version_match) and version_match.group(1) == __version__,
          {'loaded': __version__, 'project': version_match.group(1) if version_match else None})
    expected_source = root / 'src' / 'nlp_lab' / '__init__.py'
    check('executing_source', expected_source.is_file() and
          expected_source.resolve() == Path(sys.modules['nlp_lab'].__file__).resolve())
    readme = root / 'README.md'
    check('readme_version', readme.is_file() and __version__ in readme.read_text(encoding='utf-8'))
    for section, target in (('pah.modules', 'module_manifest'), ('pah.runtimes', 'runtime_adapter')):
        entry = 'nlp_lab.pah_integration:' + target
        match = re.search(r'(?ms)^\[project\.entry-points\."' + re.escape(section) +
                          r'"\]\s*(.*?)(?=^\[|\Z)', text)
        declared = bool(match and re.search(r'(?m)^nlp_lab\s*=\s*"' +
                                              re.escape(entry) + r'"', match.group(1)))
        try:
            resolved = callable(getattr(importlib.import_module('nlp_lab.pah_integration'), target))
        except (ImportError, AttributeError):
            resolved = False
        check('entry_point:' + section, declared and resolved)
    try:
        from .web import OWN_ASSETS
        missing = [name for name in OWN_ASSETS if not (root / 'src/nlp_lab/static' / name).is_file()]
        check('native_ui_assets', not missing, {'missing': missing})
        check('package_asset_patterns', all(pattern in text for pattern in
              ('static/*.html', 'static/*.mjs', 'static/*.css')))
    except ImportError as exc:
        check('native_ui_assets', False, str(exc))
    from .offline_check import run_offline_check
    from .procedural_acceptance import run_procedural_acceptance
    offline = run_offline_check()
    check('offline_smoke', offline['passed'], {'schema': offline['schema']})
    procedural = run_procedural_acceptance()
    check('procedural_smoke', procedural['passed'], {'report_sha256': procedural['report_sha256']})
    tests = None
    if run_tests:
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(root / 'src'), env.get('PYTHONPATH'))))
        try:
            worker = subprocess.run([sys.executable, '-m', 'nlp_lab.release_check',
                                     '--test-worker', '--root', str(root)],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
            tests = json.loads(worker.stdout)
            check('nonbrowser_regression', worker.returncode == 0 and tests['passed'],
                  {'run': tests['run'], 'skipped': tests['skipped'], 'excluded': tests['excluded']})
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
            check('nonbrowser_regression', False, type(exc).__name__)
    report = {'schema': SCHEMA, 'version': __version__,
              'passed': all(c['passed'] for c in checks), 'checks': checks, 'tests': tests,
              'scope': 'Local source checks. Hosted UI, browser and real-data acceptance require separate validation.'}
    return {**report, 'report_sha256': _json_digest(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.', help='NLP_Lab source checkout')
    parser.add_argument('--run-tests', action='store_true', help='Run nonbrowser regression in a child process')
    parser.add_argument('--timeout', type=int, default=300, help='Regression timeout in seconds')
    parser.add_argument('--test-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    if args.test_worker:
        report = _test_worker(Path(args.root).resolve())
    else:
        report = release_check(args.root, run_tests=args.run_tests, timeout=args.timeout)
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
