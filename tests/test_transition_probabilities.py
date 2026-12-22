import unittest
from nlp_lab.transition_probabilities import conditional_transitions, validate_conditional_transitions
from nlp_lab.contracts import ContractError, EvidenceKind
from nlp_lab.procedures import build_procedural_artifact, relation_between
from test_action_matrix import fixture


class ProbabilityTests(unittest.TestCase):
    def test_empty_and_validation(self):
        corpus, procedural = fixture()
        report = conditional_transitions(corpus, procedural)
        self.assertEqual(report['entries'], [])
        validate_conditional_transitions(report, corpus, procedural)
        report['basis'] = 'outgoing'
        with self.assertRaises(ContractError):
            validate_conditional_transitions(report, corpus, procedural)

    def test_branching(self):
        import copy
        corpus, procedural = fixture()
        rows = copy.deepcopy(procedural['records'])
        actions = rows[0]['actions']
        for i in (1, 2):
            rel = relation_between(corpus.records[0], actions[0]['id'], actions[i]['id'],
                relation_kind='precedes', occurrence_key=str(i), evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
            rel['review_status'] = 'accepted'
            rows[0]['relations'].append(rel)
        reviewed = build_procedural_artifact(corpus, rows, producer_id='test',
            producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        records = conditional_transitions(corpus, reviewed)
        outgoing = conditional_transitions(corpus, reviewed, basis='outgoing')
        self.assertTrue(all(e['probability'] == 1 for e in records['network']['edges']))
        self.assertTrue(all(e['probability'] == .5 for e in outgoing['network']['edges']))
