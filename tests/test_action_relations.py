"""Source-bound relational projections and parameter links."""
import copy
import unittest

from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.action_relations import LinkedTableConfig, build_linked_action_tables, validate_linked_action_tables
from nlp_lab.contracts import (ContractError, EvidenceKind, MatrixTextBinding, NativeTextRef,
                               ResultStatus, TextCellRef, TextSelection, _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedure_details import DetailConfig, DetailCue, extract_procedure_details
from nlp_lab.procedures import build_procedural_artifact, relation_between


def fixture():
    record = TextRecord.from_text(NativeTextRef('notes', 'rev', 'r1'),
                                  'move valve for 2 kg; inspect lid result: success')
    corpus = TextCorpus.create('relations', [record])
    upstream = extract_action_candidates(corpus, ActionExtractionConfig(('move', 'inspect')))
    upstream = extract_procedure_details(corpus, upstream, DetailConfig((
        DetailCue('quantity', 'for'), DetailCue('outcome', 'result')), ('kg',)))
    rows = copy.deepcopy(upstream['records'])
    a, b = rows[0]['actions']
    rows[0]['relations'].append(relation_between(record, a['id'], b['id'], relation_kind='precedes',
        occurrence_key='order', evidence_kind=EvidenceKind.HUMAN_ANNOTATION))
    upstream = build_procedural_artifact(corpus, rows, producer_id='fixture', producer_revision='1',
                                         evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
    return corpus, upstream


class LinkedTablesTests(unittest.TestCase):
    def test_foreign_keys_values_and_checksums(self):
        corpus, upstream = fixture()
        original = copy.deepcopy(upstream)
        result = build_linked_action_tables(corpus, upstream)
        validate_linked_action_tables(result, corpus, upstream)
        tables = result['tables']
        records = {r['record_id'] for r in tables['records']}
        actions = {a['action_id'] for a in tables['actions']}
        arguments = {a['argument_id']: a for a in tables['arguments']}
        self.assertEqual(len(actions), 2)
        self.assertTrue(all(a['record_id'] in records for a in tables['actions']))
        self.assertTrue(all(a['action_id'] in actions for a in tables['arguments']))
        self.assertTrue(all(p['argument_id'] in arguments for p in tables['parameters']))
        parameter = tables['parameters'][0]
        self.assertEqual((parameter['role'], parameter['normalized_value'], parameter['unit']),
                         ('quantity', '2', 'kg'))
        self.assertEqual(arguments[parameter['argument_id']]['text'], '2 kg')
        relation = tables['relations'][0]
        self.assertIn(relation['source_action_id'], actions)
        self.assertIn(relation['target_action_id'], actions)
        for name, values in tables.items():
            self.assertEqual(result['table_sha256'][name], _json_digest(values))
        self.assertEqual(upstream, original)

    def test_filtered_endpoint_and_parameter_selection(self):
        corpus, upstream = fixture()
        rows = copy.deepcopy(upstream['records'])
        rows[0]['actions'][1]['review_status'] = 'rejected'
        upstream = build_procedural_artifact(corpus, rows, producer_id='fixture', producer_revision='2',
                                             evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        config = LinkedTableConfig(parameter_roles=('outcome',))
        tables = build_linked_action_tables(corpus, upstream, config)['tables']
        self.assertEqual(len(tables['excluded_actions']), 1)
        self.assertEqual(tables['excluded_relations'][0]['reason'], 'excluded_endpoint')
        self.assertFalse(tables['relations'])
        self.assertFalse(tables['parameters'])

    def test_matrix_reference_and_missing_records(self):
        binding = MatrixTextBinding('ML_Lab', 'data', 'rev', 'a'*64, 'b'*64)
        selection = TextSelection(binding, ('procedure',), ('r1', 'r2'))
        corpus = TextCorpus.create('matrix', [
            TextRecord.from_text(TextCellRef(binding, 'r1', 'procedure'), 'inspect valve'),
            TextRecord(TextCellRef(binding, 'r2', 'procedure'), ResultStatus.NULL),
        ], selection=selection)
        upstream = extract_action_candidates(corpus, ActionExtractionConfig(('inspect',)))
        result = build_linked_action_tables(corpus, upstream)
        self.assertEqual(result['selection_sha256'], selection.selection_sha256)
        self.assertEqual(result['tables']['records'][0]['source_reference']['kind'], 'matrix')
        self.assertEqual(result['tables']['records'][1]['source_status'], 'null')

    def test_tampered_and_stale_source(self):
        corpus, upstream = fixture()
        result = build_linked_action_tables(corpus, upstream)
        bad = copy.deepcopy(result)
        bad['tables']['parameters'][0]['unit'] = 'lb'
        with self.assertRaises(ContractError):
            validate_linked_action_tables(bad, corpus, upstream)
        with self.assertRaises(ContractError):
            validate_linked_action_tables(result, corpus, upstream, LinkedTableConfig(parameter_roles=('outcome',)))
        with self.assertRaises(ContractError):
            LinkedTableConfig(action_statuses=('rejected',))
