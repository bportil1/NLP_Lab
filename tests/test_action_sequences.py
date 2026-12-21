"""Recorded precedence, partial order and cycle diagnostics."""
import copy
import unittest

from nlp_lab.action_sequences import SequenceConfig, reconstruct_action_sequences, validate_action_sequences
from nlp_lab.contracts import ContractError, EvidenceKind, NativeTextRef, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import action_for_span, relation_between, empty_procedure_row, build_procedural_artifact


def fixture(count, relations=(), statuses=None):
    words = [f'a{i}' for i in range(count)]
    text = ' '.join(words)
    record = TextRecord.from_text(NativeTextRef('notes', 'rev', 'r'), text)
    corpus = TextCorpus.create('sequence', [record])
    row = empty_procedure_row(record, analysis_status='ok')
    offset = 0
    for i, word in enumerate(words):
        action = action_for_span(record, offset, offset + len(word), occurrence_key=str(i),
                                 evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        if statuses and i in statuses:
            action['review_status'] = statuses[i]
        row['actions'].append(action)
        offset += len(word) + 1
    ids = [a['id'] for a in row['actions']]
    for i, (source, target, kind, status) in enumerate(relations):
        relation = relation_between(record, ids[source], ids[target], relation_kind=kind,
            occurrence_key=str(i), evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        relation['review_status'] = status
        row['relations'].append(relation)
    artifact = build_procedural_artifact(corpus, [row], producer_id='fixture',
        producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
    return corpus, artifact, ids


class SequenceTests(unittest.TestCase):
    def test_precedence_not_mention_order_and_follows(self):
        corpus, upstream, ids = fixture(4, [(2, 0, 'precedes', 'accepted'),
            (1, 0, 'follows', 'accepted'), (2, 0, 'precedes', 'accepted')])
        result = reconstruct_action_sequences(corpus, upstream)
        validate_action_sequences(result, corpus, upstream)
        row = result['records'][0]
        self.assertEqual(row['layers'], [[ids[2], ids[3]], [ids[0]], [ids[1]]])
        self.assertEqual(len(row['ordering_edges']), 2)
        self.assertEqual(len(row['ordering_edges'][1]['relations']), 2)
        self.assertTrue(row['acyclic'])
        self.assertTrue(row['has_ordering_evidence'])

    def test_cycles_and_blocked_successors_are_separate(self):
        corpus, upstream, ids = fixture(5, [(0, 1, 'precedes', 'accepted'),
            (1, 0, 'precedes', 'accepted'), (1, 2, 'precedes', 'accepted'),
            (2, 3, 'precedes', 'accepted')])
        row = reconstruct_action_sequences(corpus, upstream)['records'][0]
        self.assertEqual(row['layers'], [[ids[4]]])
        self.assertEqual(row['cyclic_components'], [[ids[0], ids[1]]])
        self.assertEqual(row['blocked_action_ids'], [ids[2], ids[3]])
        self.assertFalse(row['acyclic'])

    def test_candidates_and_nonordering_relations_not_inferred(self):
        corpus, upstream, ids = fixture(3, [(0, 1, 'precedes', 'candidate'),
            (1, 2, 'concurrent', 'accepted'), (0, 2, 'conditional_on', 'accepted')],
            statuses={2: 'rejected'})
        row = reconstruct_action_sequences(corpus, upstream)['records'][0]
        self.assertFalse(row['has_ordering_evidence'])
        self.assertEqual(row['layers'], [[ids[0], ids[1]]])
        self.assertEqual([r['reason'] for r in row['ignored_relations']],
                         ['relation_status', 'excluded_endpoint', 'excluded_endpoint'])
        config = SequenceConfig(relation_statuses=('accepted', 'candidate'))
        row = reconstruct_action_sequences(corpus, upstream, config)['records'][0]
        self.assertEqual(row['layers'], [[ids[0]], [ids[1]]])

    def test_nonordering_kind_and_integrity(self):
        corpus, upstream, ids = fixture(2, [(0, 1, 'unordered', 'accepted')])
        result = reconstruct_action_sequences(corpus, upstream)
        self.assertEqual(result['records'][0]['ignored_relations'][0]['reason'], 'non_ordering_kind')
        self.assertEqual(result['result_sha256'], _json_digest({
            k: v for k, v in result.items() if k != 'result_sha256'}))
        bad = copy.deepcopy(result)
        bad['records'][0]['layers'].reverse()
        bad['records'][0]['layers'].append([ids[0]])
        with self.assertRaises(ContractError):
            validate_action_sequences(bad, corpus, upstream)
        other, _, _ = fixture(3)
        with self.assertRaises(ContractError):
            reconstruct_action_sequences(other, upstream)

    def test_deep_cycle_is_iterative(self):
        size = 1600
        relations = [(i, (i + 1) % size, 'precedes', 'accepted') for i in range(size)]
        corpus, upstream, ids = fixture(size, relations)
        row = reconstruct_action_sequences(corpus, upstream)['records'][0]
        self.assertEqual(len(row['cyclic_components'][0]), size)
        self.assertFalse(row['blocked_action_ids'])

    def test_invalid_status_configuration(self):
        with self.assertRaises(ContractError):
            SequenceConfig(relation_statuses=('rejected',))
        with self.assertRaises(ContractError):
            SequenceConfig(action_statuses=('candidate', 'candidate'))
