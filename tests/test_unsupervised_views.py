import unittest
import json
from nlp_lab.action_transitions import build_action_transitions
from nlp_lab.unsupervised_views import transition_view, export_transition_view
from nlp_lab.contracts import ContractError
from test_action_matrix import fixture


class ViewTests(unittest.TestCase):
    def test_empty_export_and_integrity(self):
        corpus, procedural = fixture()
        transitions = build_action_transitions(corpus, procedural)
        view = transition_view(corpus, procedural, transitions)
        self.assertEqual(json.loads(export_transition_view(view))['graph']['nodes'], [])
        self.assertIn('source_action,target_action,count', export_transition_view(view, format='csv'))
        view['matrix']['labels'].append('bad')
        with self.assertRaises(ContractError):
            export_transition_view(view)

    def test_source_mismatch(self):
        corpus, procedural = fixture()
        transitions = build_action_transitions(corpus, procedural)
        transitions['labels'].append('bad')
        with self.assertRaises(ContractError):
            transition_view(corpus, procedural, transitions)

    def test_itemset_table_export(self):
        from nlp_lab.action_matrix import build_action_matrix
        from nlp_lab.action_cooccurrence import analyze_action_combinations, CooccurrenceOptions
        from nlp_lab.unsupervised_views import unsupervised_table, export_unsupervised_table
        corpus, procedural = fixture()
        report = analyze_action_combinations(corpus, procedural, build_action_matrix(corpus, procedural),
                                              options=CooccurrenceOptions(min_count=1))
        table = unsupervised_table(report)
        self.assertTrue(table['rows'])
        self.assertTrue(export_unsupervised_table(report).startswith('actions,count,support'))
