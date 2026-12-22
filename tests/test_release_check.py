import tempfile
from pathlib import Path
import unittest

from nlp_lab.contracts import _json_digest
from nlp_lab.release_check import release_check


class ReleaseCheckTests(unittest.TestCase):
    def test_missing_checkout_is_not_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            report = release_check(directory)
        self.assertFalse(report['passed'])
        checks = {c['name']: c['passed'] for c in report['checks']}
        self.assertFalse(checks['project_version'])
        self.assertFalse(checks['executing_source'])
        self.assertFalse(checks['document:INSTALL.md'])

    def test_report_integrity_and_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            report = release_check(directory)
        self.assertEqual(report['report_sha256'], _json_digest(
            {k: v for k, v in report.items() if k != 'report_sha256'}))
        self.assertIsNone(report['tests'])
        self.assertIn('Hosted', report['scope'])
