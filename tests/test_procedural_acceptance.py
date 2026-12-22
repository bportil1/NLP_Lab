import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from nlp_lab.contracts import _json_digest
from nlp_lab.procedural_acceptance import run_procedural_acceptance


class ProceduralAcceptanceTests(unittest.TestCase):
    def test_native_pipeline_is_repeatable(self):
        report = run_procedural_acceptance()
        self.assertTrue(report['passed'], report)
        self.assertEqual(report, run_procedural_acceptance())
        self.assertEqual(report['report_sha256'], _json_digest(
            {k: v for k, v in report.items() if k != 'report_sha256'}))
        self.assertEqual(len(report['checks']), 12)

    def test_failure_is_reported(self):
        with patch('nlp_lab.procedural_acceptance.run_procedural_workbench',
                   side_effect=ValueError('fixture failure')):
            report = run_procedural_acceptance()
        self.assertFalse(report['passed'])
        self.assertEqual(report['checks'][-1]['name'], 'pipeline_exception')

    def test_command(self):
        result = subprocess.run([sys.executable, '-m', 'nlp_lab.procedural_acceptance'],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)['passed'])

    def test_optional_shared_matrix_transfer(self):
        import test_contracts
        if not test_contracts.SHARED:
            self.skipTest('Local Shared source required')
        from test_feature_transfer import binding
        from nlp_lab.procedural_workbench import run_procedural_workbench, export_workbench_ml
        source, corpus = binding(rows=('r1',))
        rules = {'verbs': ['checked', 'reset'], 'terms': [
            {'canonical_id': 'check', 'label': 'Check', 'aliases': ['checked']},
            {'canonical_id': 'reset', 'label': 'Reset', 'aliases': ['reset']}],
            'target_markers': {}, 'detail_cues': [], 'units': [], 'english_execution': False}
        draft = run_procedural_workbench(corpus, rules)
        transfer = export_workbench_ml(draft, corpus, source, text_column_id='procedure')
        decoded = transfer.verify()
        self.assertEqual([row['id'] for row in decoded['rows']],
                         list(source.workspace.available.row_ids))
        self.assertFalse(transfer.manifest()['registered_with_ml_lab'])
