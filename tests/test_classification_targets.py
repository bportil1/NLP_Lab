import unittest
from nlp_lab.classification_targets import (TargetLabel, TargetSpec, TargetDecision,
                                             build_target_annotations, validate_target_annotations)
from nlp_lab.contracts import ContractError
from test_action_matrix import fixture


class TargetTests(unittest.TestCase):
    def test_labels_and_unresolved(self):
        corpus, _ = fixture()
        spec = TargetSpec('category', (TargetLabel('a', 'A'), TargetLabel('b', 'B', ('a',))), 'multi')
        decisions = (TargetDecision(corpus.records[0].record_id, ('b',), 'reviewer'),
                     TargetDecision(corpus.records[1].record_id, None, 'reviewer'))
        result = build_target_annotations(corpus, spec, decisions)
        self.assertEqual([r['state'] for r in result['rows'][:3]], ['labeled', 'unresolved', 'unreviewed'])
        validate_target_annotations(result, corpus, spec, decisions)
        result['rows'][0]['labels'] = ['a']
        with self.assertRaises(ContractError):
            validate_target_annotations(result, corpus, spec, decisions)

    def test_invalid_hierarchy_and_labels(self):
        with self.assertRaises(ContractError):
            TargetSpec('x', (TargetLabel('a', 'A', ('b',)), TargetLabel('b', 'B', ('a',))))
        corpus, _ = fixture()
        with self.assertRaises(ContractError):
            build_target_annotations(corpus, TargetSpec('x', (TargetLabel('a', 'A'),)),
                (TargetDecision(corpus.records[0].record_id, ('unknown',), 'r'),))
