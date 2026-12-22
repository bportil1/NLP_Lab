import unittest
from nlp_lab.sequential_patterns import PatternOptions, discover_sequential_patterns, validate_sequential_patterns
from nlp_lab.contracts import ContractError
from test_action_matrix import fixture


class PatternTests(unittest.TestCase):
    def test_no_mention_order_inference(self):
        corpus, procedural = fixture()
        result = discover_sequential_patterns(corpus, procedural)
        self.assertEqual(result['patterns'], [])
        self.assertEqual(result['eligible'], [])
        validate_sequential_patterns(result, corpus, procedural)
        result['patterns'].append({})
        with self.assertRaises(ContractError):
            validate_sequential_patterns(result, corpus, procedural)

    def test_options(self):
        with self.assertRaises(ContractError):
            PatternOptions(max_length=1)

    def test_recorded_precedence(self):
        import copy
        from nlp_lab.contracts import EvidenceKind
        from nlp_lab.procedures import build_procedural_artifact, relation_between
        corpus, procedural = fixture()
        rows = copy.deepcopy(procedural['records'])
        actions = rows[0]['actions']
        relation = relation_between(corpus.records[0], actions[0]['id'], actions[-1]['id'],
            relation_kind='precedes', occurrence_key='test', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        relation['review_status'] = 'accepted'
        rows[0]['relations'] = [relation]
        reviewed = build_procedural_artifact(corpus, rows, producer_id='test',
            producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        result = discover_sequential_patterns(corpus, reviewed, options=PatternOptions(min_records=1))
        self.assertEqual(result['patterns'][0]['actions'], ['inspect', 'close'])
        self.assertEqual(result['patterns'][0]['count'], 1)
