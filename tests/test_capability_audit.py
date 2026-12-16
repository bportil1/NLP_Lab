"""Documentation consistency checks, not scientific or integration acceptance."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CapabilityAuditTests(unittest.TestCase):
    def test_evidence_and_limits_recorded(self):
        audit = (ROOT / 'NLP_LAB_CAPABILITY_AUDIT.md').read_text(encoding='utf-8')
        self.assertEqual(len(re.findall(r'`[a-f0-9]{64}`', audit)), 3)
        for term in ('pah-shared.matrix-delimited-export@1',
                     'pah-shared.matrix-null-delimited@1',
                     'decode_matrix_delimited_records', 'register_owned_matrix',
                     'not an arbitrary foreign-feature import', 'ML_Lab-main(13).zip',
                     'PAH_Shared-main(7).zip', 'row_ids=None',
                     'read_registered_matrix_binding', 'manifest.provenance.plan',
                     '34 passed, 1 deselected', 'never silently densify'):
            with self.subTest(term=term):
                self.assertIn(term, audit)

    def test_roadmap_and_ledger_match_scope(self):
        roadmap = (ROOT / 'NLP_LAB_ROADMAP.md').read_text(encoding='utf-8')
        ledger = (ROOT / 'NLP_LAB_PROGRESS.md').read_text(encoding='utf-8')
        self.assertIn('- [x] **NLP-00B**', roadmap)
        self.assertIn('- [ ] **NLP-00C**', roadmap)
        self.assertEqual(len(re.findall(r'^- \[[ x]\] \*\*NLP-', roadmap, re.M)), 127)
        self.assertIn('live interoperability remain open', ledger)
