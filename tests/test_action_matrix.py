"""Action presence/frequency matrices preserve source and uncertainty."""
import copy
import unittest

from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.action_matrix import ActionMatrixConfig, build_action_matrix, dense_action_rows, validate_action_matrix
from nlp_lab.action_terminology import ActionTerm, TerminologyConfig, normalize_action_terms
from nlp_lab.contracts import (ContractError, EvidenceKind, MatrixTextBinding, NativeTextRef,
                               ResultStatus, TextCellRef, TextSelection, _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import build_procedural_artifact


def fixture():
    texts = ['inspect valve; inspect lid; close hatch', '', None, 'notes', 'check pressure']
    records = []
    for i, text in enumerate(texts):
        ref = NativeTextRef('notes', 'rev', str(i))
        records.append(TextRecord.from_text(ref, text) if text is not None else
                       TextRecord(ref, ResultStatus.NULL))
    records.append(TextRecord(NativeTextRef('notes', 'rev', 'absent'), ResultStatus.ABSENT))
    corpus = TextCorpus.create('actions', records)
    actions = extract_action_candidates(corpus, ActionExtractionConfig(('inspect', 'close', 'check')))
    normalized = normalize_action_terms(corpus, actions, TerminologyConfig((
        ActionTerm('inspect', 'Inspect', ('inspect',)), ActionTerm('close', 'Close', ('close',)))))
    return corpus, normalized


class ActionMatrixTests(unittest.TestCase):
    def test_counts_presence_missing_and_unmapped(self):
        corpus, upstream = fixture()
        result = build_action_matrix(corpus, upstream)
        validate_action_matrix(result, corpus, upstream)
        self.assertEqual(result['canonical_ids'], ['close', 'inspect'])
        self.assertEqual(result['shape'], [6, 4])
        self.assertEqual(dense_action_rows(result, corpus, upstream),
                         [[1, 1, 1, 2], [0, 0, 0, 0], None, [0, 0, 0, 0], None, None])
        self.assertEqual([r['status'] for r in result['rows']],
                         ['observed', 'observed', 'null', 'observed', 'unmapped', 'absent'])
        self.assertEqual(result['rows'][4]['coverage']['unmapped_actions'], 1)
        self.assertEqual(result['result_sha256'], _json_digest({
            k: v for k, v in result.items() if k != 'result_sha256'}))

    def test_explicit_order_subset_and_partial_policy(self):
        corpus, upstream = fixture()
        config = ActionMatrixConfig(('inspect',), ('frequency', 'presence'), unmapped_policy='exclude')
        result = build_action_matrix(corpus, upstream, config)
        self.assertEqual([(f['canonical_id'], f['measure']) for f in result['features']],
                         [('inspect', 'frequency'), ('inspect', 'presence')])
        self.assertEqual(result['rows'][0]['coverage']['outside_vocabulary_actions'], 1)
        self.assertEqual(result['rows'][4]['status'], 'partial')
        self.assertEqual(dense_action_rows(result, corpus, upstream, config)[0], [2, 1])

    def test_ambiguous_and_review_status_gates(self):
        corpus, upstream = fixture()
        rows = copy.deepcopy(upstream['records'])
        rows[0]['analysis_status'] = 'ambiguous'
        rows[0]['actions'][0]['review_status'] = 'rejected'
        rows[0]['actions'][1]['review_status'] = 'accepted'
        upstream = build_procedural_artifact(corpus, rows, producer_id='fixture',
            producer_revision='2', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        self.assertIsNone(build_action_matrix(corpus, upstream)['rows'][0]['entries'])
        config = ActionMatrixConfig(ambiguous_policy='include', review_statuses=('accepted',))
        result = build_action_matrix(corpus, upstream, config)
        self.assertEqual(result['rows'][0]['status'], 'partial')
        self.assertEqual(result['rows'][0]['coverage']['filtered_actions'], 2)
        self.assertEqual(result['canonical_ids'], ['inspect'])

    def test_matrix_text_binding(self):
        binding = MatrixTextBinding('ML_Lab', 'data', 'rev', 'a'*64, 'b'*64)
        selection = TextSelection(binding, ('procedure',), ('r1', 'r2'))
        corpus = TextCorpus.create('matrix', [
            TextRecord.from_text(TextCellRef(binding, 'r1', 'procedure'), 'inspect valve'),
            TextRecord(TextCellRef(binding, 'r2', 'procedure'), ResultStatus.NULL),
        ], selection=selection)
        actions = extract_action_candidates(corpus, ActionExtractionConfig(('inspect',)))
        normalized = normalize_action_terms(corpus, actions, TerminologyConfig((
            ActionTerm('inspect', 'Inspect', ('inspect',)),)))
        result = build_action_matrix(corpus, normalized)
        self.assertEqual(result['selection_sha256'], selection.selection_sha256)
        self.assertEqual([r['record_id'] for r in result['rows']], [r.record_id for r in corpus.records])
        self.assertIsNone(result['rows'][1]['entries'])

    def test_validation_budget_and_tampering(self):
        corpus, upstream = fixture()
        result = build_action_matrix(corpus, upstream)
        with self.assertRaises(ContractError):
            dense_action_rows(result, corpus, upstream, max_cells=1)
        bad = copy.deepcopy(result)
        bad['rows'][0]['entries'][0][1] = 999
        with self.assertRaises(ContractError):
            validate_action_matrix(bad, corpus, upstream)
        with self.assertRaises(ContractError):
            validate_action_matrix(result, corpus, upstream, ActionMatrixConfig(('close',)))
        with self.assertRaises(ContractError):
            ActionMatrixConfig(('a', 'a'))
        with self.assertRaises(ContractError):
            ActionMatrixConfig(measures=('unknown',))
        with self.assertRaises(ContractError):
            ActionMatrixConfig(review_statuses=('rejected',))

    def test_empty_vocabulary_and_stable_features(self):
        corpus, upstream = fixture()
        empty = build_action_matrix(corpus, upstream, ActionMatrixConfig(()))
        self.assertEqual(empty['shape'], [6, 0])
        self.assertEqual(empty['rows'][0]['entries'], [])
        first = build_action_matrix(corpus, upstream, ActionMatrixConfig(('inspect',), ('frequency',)))
        second = build_action_matrix(corpus, upstream, ActionMatrixConfig(('close', 'inspect'), ('frequency',)))
        self.assertEqual(first['features'][0]['feature_id'], second['features'][1]['feature_id'])
