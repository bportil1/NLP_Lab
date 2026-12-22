import copy
import unittest
from nlp_lab.action_transitions import (TransitionOptions, build_action_transitions,
                                         validate_action_transitions)
from nlp_lab.contracts import ContractError, EvidenceKind
from nlp_lab.procedures import build_procedural_artifact, relation_between
from test_action_matrix import fixture


class TransitionTests(unittest.TestCase):
    def test_no_implicit_edges(self):
        corpus, procedural = fixture()
        report = build_action_transitions(corpus, procedural)
        self.assertEqual(report['entries'], [])
        validate_action_transitions(report, corpus, procedural)
        report['entries'].append([0, 1, 1])
        with self.assertRaises(ContractError):
            validate_action_transitions(report, corpus, procedural)

    def test_recorded_edges(self):
        corpus, procedural = fixture()
        rows = copy.deepcopy(procedural['records'])
        actions = rows[0]['actions']
        for i in (0, 1):
            relation = relation_between(corpus.records[0], actions[i]['id'], actions[2]['id'],
                relation_kind='precedes', occurrence_key=str(i), evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
            relation['review_status'] = 'accepted'
            rows[0]['relations'].append(relation)
        reviewed = build_procedural_artifact(corpus, rows, producer_id='test',
            producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        records = build_action_transitions(corpus, reviewed)
        occurrences = build_action_transitions(corpus, reviewed, options=TransitionOptions('occurrences'))
        self.assertEqual(records['entries'][0][2], 1)
        self.assertEqual(occurrences['entries'][0][2], 2)
        self.assertEqual(len(occurrences['network']['edges'][0]['witnesses']), 2)
