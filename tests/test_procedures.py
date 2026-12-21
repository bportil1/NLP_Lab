"""NLP-07A: canonical procedural representation, source binding and safety checks."""
import copy
import json
import unittest

from nlp_lab.contracts import (ContractError, EvidenceKind, MatrixTextBinding,
                               NativeTextRef, ResultStatus, TextSelection, _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import (PROCEDURE_SCHEMA, action_for_span,
    argument_for_span, relation_between, empty_procedure_row,
    build_procedural_artifact, validate_procedural_artifact)

E = EvidenceKind.HUMAN_ANNOTATION


def native():
    return TextCorpus.create('procedure-experiment', [
        TextRecord.from_text(NativeTextRef('notes', 'revA', '1'),
                             '🔧 Inspect valve; attempt restart, then record failure.'),
        TextRecord.from_text(NativeTextRef('notes', 'revA', '2'), ''),
        TextRecord(NativeTextRef('notes', 'revA', '3'), ResultStatus.NULL),
        TextRecord(NativeTextRef('notes', 'revA', '4'), ResultStatus.ABSENT),
        TextRecord.from_text(NativeTextRef('notes', 'revA', '5'), 'unknown'),
    ])


def build(corpus, rows):
    return build_procedural_artifact(corpus, rows, producer_id='reviewer',
                                     producer_revision='1', evidence_kind=E,
                                     settings={'mode': 'manual', 'changed': False})


def prepared(corpus):
    rows = [empty_procedure_row(r) for r in corpus.records]
    r = corpus.records[0]
    first = action_for_span(r, 2, 15, occurrence_key='inspect', evidence_kind=E)
    second = action_for_span(r, 17, 32, occurrence_key='restart', evidence_kind=E,
                             interpretation={'polarity': 'unknown', 'activity': 'attempted',
                                             'outcome': 'failure', 'conditionality': 'unknown'})
    second['arguments'].append(argument_for_span(r, 25, 32, occurrence_key='object',
                                                 role='object', evidence_kind=E))
    relation = relation_between(r, first['id'], second['id'], relation_kind='precedes',
                                occurrence_key='manual-sequence', evidence_kind=E,
                                evidence_span=(17, 32))
    rows[0].update(analysis_status='ok', actions=[first, second], relations=[relation])
    rows[-1]['analysis_status'] = 'no_match'
    return rows


class ProcedureContracts(unittest.TestCase):
    def setUp(self):
        self.corpus = native()
        self.rows = prepared(self.corpus)
        self.artifact = build(self.corpus, self.rows)

    def assert_invalid(self, artifact):
        # Recalculate checksum to test schema/revision checks independent of digest.
        artifact['result_sha256'] = _json_digest({k: v for k, v in artifact.items()
                                                   if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            validate_procedural_artifact(artifact, self.corpus)

    def test_valid_bundle_complete_and_json_roundtrip(self):
        self.assertEqual(self.artifact['schema'], PROCEDURE_SCHEMA)
        self.assertEqual(len(self.artifact['records']), 5)
        self.assertEqual(validate_procedural_artifact(json.loads(json.dumps(self.artifact)), self.corpus),
                         self.artifact)
        self.assertEqual([v['analysis_status'] for v in self.artifact['records']],
                         ['ok', 'empty', 'null', 'absent', 'no_match'])

    def test_original_unicode_span_and_arguments(self):
        action = self.artifact['records'][0]['actions'][0]
        self.assertEqual(action['text'], 'Inspect valve')
        second = self.artifact['records'][0]['actions'][1]
        self.assertEqual(second['text'], 'attempt restart')
        self.assertEqual(second['arguments'][0]['text'], 'restart')
        self.assertEqual(self.corpus.records[0].original_text[second['start']:second['end']], second['text'])
        self.assertEqual(second['interpretation']['activity'], 'attempted')
        self.assertEqual(second['interpretation']['outcome'], 'failure')

    def test_no_automatic_order_or_semantic_inference(self):
        rows = [empty_procedure_row(r) for r in self.corpus.records]
        r = self.corpus.records[0]
        one = action_for_span(r, 2, 15, occurrence_key='a', evidence_kind=E)
        two = action_for_span(r, 17, 32, occurrence_key='b', evidence_kind=E)
        rows[0].update(analysis_status='ok', actions=[two, one])
        value = build(self.corpus, rows)
        self.assertEqual(value['records'][0]['relations'], [])
        self.assertEqual(one['interpretation'], {
            'polarity': 'unknown', 'activity': 'unknown', 'outcome': 'unknown',
            'conditionality': 'unknown'})
        self.assertEqual(value['records'][0]['actions'][0]['id'], two['id'])

    def test_repeated_equal_spans_and_distinct_occurrences(self):
        r = self.corpus.records[0]
        one = action_for_span(r, 2, 15, occurrence_key='first', evidence_kind=E)
        two = action_for_span(r, 2, 15, occurrence_key='second', evidence_kind=E)
        self.assertNotEqual(one['id'], two['id'])
        self.assertEqual(one, action_for_span(r, 2, 15, occurrence_key='first', evidence_kind=E))
        rows = [empty_procedure_row(x) for x in self.corpus.records]
        rows[0].update(analysis_status='ambiguous', actions=[one, two])
        self.assertEqual(len(build(self.corpus, rows)['records'][0]['actions']), 2)

    def test_pinned_source_record_and_selection(self):
        wrong_corpus = TextCorpus.create('other-corpus', self.corpus.records)
        with self.assertRaises(ContractError):
            validate_procedural_artifact(self.artifact, wrong_corpus)
        modified = copy.deepcopy(self.artifact)
        modified['records'][0]['record_id'] = self.corpus.records[1].record_id
        self.assert_invalid(modified)
        modified = copy.deepcopy(self.artifact)
        modified['records'].reverse()
        self.assert_invalid(modified)
        changed_ref = NativeTextRef('notes', 'revB', '1')
        changed = TextCorpus.create(self.corpus.corpus_id,
                    [TextRecord.from_text(changed_ref, self.corpus.records[0].original_text),
                     *self.corpus.records[1:]])
        with self.assertRaises(ContractError):
            validate_procedural_artifact(self.artifact, changed)

    def test_matrix_selection_binding_preserved(self):
        h = '0' * 64
        binding = MatrixTextBinding('ml_lab', 'exp', 'revision', h, h)
        selection = TextSelection(binding, ('procedure',), ('r1', 'r2'))
        records = [TextRecord.from_text(selection.cell('r1', 'procedure'), 'inspect'),
                   TextRecord(selection.cell('r2', 'procedure'), ResultStatus.NULL)]
        corpus = TextCorpus.create('matrix', records, selection=selection)
        artifact = build(corpus, [empty_procedure_row(x) for x in records])
        self.assertEqual(artifact['selection_sha256'], selection.selection_sha256)
        other = TextSelection(binding, ('procedure',), ('r2', 'r1'))
        other_records = [records[1], records[0]]
        with self.assertRaises(ContractError):
            validate_procedural_artifact(artifact, TextCorpus.create('matrix', other_records, selection=other))

    def test_tampered_spans_types_and_arguments(self):
        for mutate in (
            lambda a: a.update(text='forged'),
            lambda a: a.update(start=True),
            lambda a: a.update(end=999),
            lambda a: a.update(interpretation={**a['interpretation'], 'activity': 'definitely'}),
            lambda a: a.update(evidence_kind='certain'),
            lambda a: a.update(review_status='confirmed'),
            lambda a: a.update(canonical_id=''),
            lambda a: a['arguments'].append(copy.deepcopy(a['arguments'][0])),
            lambda a: a['arguments'][0].update(text='wrong'),
        ):
            with self.subTest(mutate=mutate):
                value = copy.deepcopy(self.artifact)
                action = value['records'][0]['actions'][1]
                mutate(action)
                self.assert_invalid(value)

    def test_duplicate_actions_and_unknown_relations(self):
        value = copy.deepcopy(self.artifact)
        value['records'][0]['actions'][1]['id'] = value['records'][0]['actions'][0]['id']
        self.assert_invalid(value)
        for mutate in (
            lambda r: r.update(target_id='missing'),
            lambda r: r.update(target_id=r['source_id']),
            lambda r: r.update(kind='assumed_sequence'),
            lambda r: r.update(evidence={'start': 0, 'end': 1, 'text': 'wrong'}),
            lambda r: r.update(review_status='automatic'),
        ):
            with self.subTest(mutate=mutate):
                value = copy.deepcopy(self.artifact)
                mutate(value['records'][0]['relations'][0])
                self.assert_invalid(value)

    def test_no_actions_in_missing_empty_or_failed(self):
        for index in (1, 2, 3, 4):
            value = copy.deepcopy(self.artifact)
            value['records'][index]['actions'] = [copy.deepcopy(self.rows[0]['actions'][0])]
            self.assert_invalid(value)
        value = copy.deepcopy(self.artifact)
        value['records'][0]['analysis_status'] = 'not_processed'
        self.assert_invalid(value)

    def test_argument_id_unique_across_actions_and_nonfinite_values_rejected(self):
        record = self.corpus.records[0]
        value = copy.deepcopy(self.artifact)
        argument = copy.deepcopy(value['records'][0]['actions'][1]['arguments'][0])
        value['records'][0]['actions'][0]['arguments'].append(argument)
        self.assert_invalid(value)
        with self.assertRaises(ContractError):
            argument_for_span(record, 25, 32, occurrence_key='nan', role='quantity',
                              evidence_kind=E, normalized_value=float('nan'))

    def test_method_provenance_and_checksum(self):
        value = copy.deepcopy(self.artifact)
        value['method']['settings']['mode'] = 'changed'
        self.assert_invalid(value)
        value = copy.deepcopy(self.artifact)
        value['result_sha256'] = '0' * 64
        with self.assertRaises(ContractError):
            validate_procedural_artifact(value, self.corpus)
        with self.assertRaises(ContractError):
            build_procedural_artifact(self.corpus, self.rows, producer_id='x',
                                      producer_revision='1', evidence_kind='manual')

    def test_original_and_inputs_remain_unchanged(self):
        source = self.corpus.records[0].original_text
        rows = copy.deepcopy(self.rows)
        artifact = build(self.corpus, rows)
        rows[0]['actions'].clear()
        self.assertEqual(len(artifact['records'][0]['actions']), 2)
        self.assertEqual(self.corpus.records[0].original_text, source)

    def test_large_one_to_many_actions_no_arbitrary_cap(self):
        n = 10020
        record = TextRecord.from_text(NativeTextRef('stress', 'r', 'one'), 'Go ' * n)
        corpus = TextCorpus.create('stress', [record])
        actions = [action_for_span(record, i * 3, i * 3 + 2,
                                   occurrence_key=str(i), evidence_kind=E)
                   for i in range(n)]
        rows = [empty_procedure_row(record)]
        rows[0].update(analysis_status='ok', actions=actions)
        artifact = build(corpus, rows)
        self.assertEqual(len(artifact['records'][0]['actions']), n)
        self.assertEqual(len(set(a['id'] for a in artifact['records'][0]['actions'])), n)


if __name__ == '__main__':
    unittest.main()
