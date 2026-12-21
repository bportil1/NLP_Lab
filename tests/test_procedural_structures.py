"""Recorded procedural structures and unresolved constraints."""
import copy
import unittest

from nlp_lab.action_sequences import SequenceConfig
from nlp_lab.contracts import ContractError, _json_digest
from nlp_lab.procedural_structures import (
    StructureConfig, project_procedural_structures, validate_procedural_structures,
)
from test_action_sequences import fixture


class StructureTests(unittest.TestCase):
    def test_recorded_structures_preserve_evidence(self):
        corpus, upstream, ids = fixture(5, [(0, 1, 'conditional_on', 'accepted'),
            (2, 1, 'repeats', 'accepted'), (0, 3, 'unordered', 'accepted'),
            (3, 4, 'concurrent', 'accepted'), (1, 4, 'alternative', 'accepted')])
        original = copy.deepcopy(upstream)
        result = project_procedural_structures(corpus, upstream)
        validate_procedural_structures(result, corpus, upstream)
        row = result['records'][0]
        for kind in ('conditional_on', 'repeats', 'unordered', 'concurrent', 'alternative'):
            self.assertEqual(len(row['structures'][kind]), 1)
        self.assertFalse(row['ambiguities'])
        self.assertEqual(row['structures']['repeats'][0]['source_id'], ids[2])
        self.assertEqual(upstream, original)
        self.assertEqual(result['result_sha256'], _json_digest({
            k: v for k, v in result.items() if k != 'result_sha256'}))

    def test_indirect_ordering_tension_has_witness(self):
        corpus, upstream, ids = fixture(3, [(0, 1, 'precedes', 'accepted'),
            (1, 2, 'precedes', 'accepted'), (2, 0, 'unordered', 'accepted'),
            (0, 2, 'concurrent', 'accepted')])
        row = project_procedural_structures(corpus, upstream)['records'][0]
        tensions = [a for a in row['ambiguities'] if a['kind'] == 'ordering_tension']
        self.assertEqual(len(tensions), 2)
        self.assertTrue(all(a['precedence_path'] == ids for a in tensions))

    def test_cycles_do_not_create_counts_or_conditions(self):
        corpus, upstream, ids = fixture(3, [(0, 1, 'conditional_on', 'accepted'),
            (1, 0, 'conditional_on', 'accepted'), (1, 2, 'repeats', 'accepted'),
            (2, 1, 'repeats', 'accepted'), (0, 2, 'precedes', 'accepted'),
            (2, 0, 'precedes', 'accepted')])
        row = project_procedural_structures(corpus, upstream)['records'][0]
        cycles = [a for a in row['ambiguities'] if a['kind'] == 'relation_cycle']
        self.assertEqual([a['structure_kind'] for a in cycles], ['conditional_on', 'repeats'])
        self.assertIn('precedence_cycle', [a['kind'] for a in row['ambiguities']])
        self.assertNotIn('repeat_count', row['structures']['repeats'][0])

    def test_review_gates_and_candidate_opt_in(self):
        corpus, upstream, ids = fixture(3, [(0, 1, 'conditional_on', 'candidate'),
            (1, 2, 'repeats', 'needs_review')], statuses={2: 'needs_review'})
        row = project_procedural_structures(corpus, upstream)['records'][0]
        self.assertFalse(row['structures']['conditional_on'])
        self.assertIn('action_needs_review', [a['kind'] for a in row['ambiguities']])
        config = StructureConfig(SequenceConfig(relation_statuses=('accepted', 'candidate')))
        row = project_procedural_structures(corpus, upstream, config)['records'][0]
        self.assertEqual(len(row['structures']['conditional_on']), 1)
        self.assertFalse(row['structures']['repeats'])

    def test_tampering_and_stale_source_rejected(self):
        corpus, upstream, _ = fixture(2, [(0, 1, 'repeats', 'accepted')])
        result = project_procedural_structures(corpus, upstream)
        bad = copy.deepcopy(result)
        bad['records'][0]['structures']['repeats'].clear()
        with self.assertRaises(ContractError):
            validate_procedural_structures(bad, corpus, upstream)
        other, _, _ = fixture(3)
        with self.assertRaises(ContractError):
            project_procedural_structures(other, upstream)
        with self.assertRaises(ContractError):
            StructureConfig(sequence=None)
