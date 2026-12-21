"""Source-bound lexical procedural detail candidates."""
import copy
import unittest

from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.action_arguments import ArgumentRule, ArgumentExtractionConfig, extract_action_arguments
from nlp_lab.contracts import (ContractError, NativeTextRef, MatrixTextBinding, ResultStatus,
                               TextCellRef, TextSelection, _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedure_details import (
    DetailCue, DetailConfig, extract_procedure_details, inspect_procedure_details,
)
from nlp_lab.procedures import validate_procedural_artifact


CONFIG = DetailConfig((DetailCue('parameter', 'at'), DetailCue('quantity', 'for'),
                       DetailCue('condition', 'only if'), DetailCue('condition', 'if'),
                       DetailCue('outcome', 'result')), ('kg', 'bar', 'mL'))


def fixture(text):
    corpus = TextCorpus.create('details', [
        TextRecord.from_text(NativeTextRef('notes', 'rev', 'row'), text)])
    upstream = extract_action_candidates(corpus, ActionExtractionConfig(('inspect', 'move', 'set')))
    return corpus, upstream


class DetailTests(unittest.TestCase):
    def test_all_roles_and_preserved_upstream(self):
        corpus, upstream = fixture('set pressure at 5 bar for 2 kg only if valve open result: partial')
        original = copy.deepcopy(upstream)
        result = extract_procedure_details(corpus, upstream, CONFIG)
        validate_procedural_artifact(result, corpus)
        action = result['records'][0]['actions'][0]
        self.assertEqual([(a['role'], a['text']) for a in action['arguments']],
                         [('parameter', '5 bar'), ('quantity', '2 kg'),
                          ('condition', 'valve open'), ('outcome', 'partial')])
        quantity = action['arguments'][1]
        self.assertEqual((quantity['normalized_value'], quantity['unit']), ('2', 'kg'))
        self.assertEqual(action['id'], upstream['records'][0]['actions'][0]['id'])
        self.assertTrue(all(x == 'unknown' for x in action['interpretation'].values()))
        self.assertEqual(upstream, original)
        self.assertEqual(result['method']['settings']['upstream_sha256'], upstream['result_sha256'])
        self.assertEqual(result, extract_procedure_details(corpus, upstream, CONFIG))

    def test_longest_cue_and_unicode_spans(self):
        corpus, upstream = fixture('inspect café 🧪 only if prêt result: «ok»')
        result = extract_procedure_details(corpus, upstream, CONFIG)
        args = result['records'][0]['actions'][0]['arguments']
        self.assertEqual([(a['role'], a['text']) for a in args],
                         [('condition', 'prêt'), ('outcome', '«ok»')])
        for arg in args:
            self.assertEqual(corpus.records[0].original_text[arg['start']:arg['end']], arg['text'])

    def test_quotes_brackets_and_comma_boundaries(self):
        corpus, upstream = fixture('inspect "if open, result bad" (at bay) if "A, B", result: good')
        args = extract_procedure_details(corpus, upstream, CONFIG)['records'][0]['actions'][0]['arguments']
        self.assertEqual([a['text'] for a in args], ['"A, B"', 'good'])

    def test_unknown_unit_and_numeric_separator_rejected(self):
        for text in ('move valve for 5 psi', 'move valve for 5,000 kg', 'move valve for many'):
            with self.subTest(text=text):
                corpus, upstream = fixture(text)
                result = extract_procedure_details(corpus, upstream, CONFIG)
                self.assertEqual(result['records'][0]['analysis_status'], 'ambiguous')
                self.assertEqual(result['records'][0]['actions'][0]['arguments'], [])
                trace = inspect_procedure_details(corpus, upstream, CONFIG)
                self.assertEqual(trace['records'][0]['actions'][0]['cues'][0]['status'],
                                 'unrecognized_quantity_or_unit')

    def test_numeric_values_preserve_precision_and_unit_case(self):
        corpus, upstream = fixture('move valve for -1.234567890123456789e-3 mL')
        arg = extract_procedure_details(corpus, upstream, CONFIG)['records'][0]['actions'][0]['arguments'][0]
        self.assertEqual(arg['normalized_value'], '-1.234567890123456789e-3')
        self.assertEqual(arg['unit'], 'mL')
        corpus, upstream = fixture('move valve for 5 ml')
        self.assertEqual(extract_procedure_details(corpus, upstream, CONFIG)
                         ['records'][0]['actions'][0]['arguments'], [])

    def test_overlap_is_reported_without_replacing_object(self):
        corpus, upstream = fixture('move valve to bay if ready')
        enriched = extract_action_arguments(corpus, upstream,
            ArgumentExtractionConfig((ArgumentRule('move', ('to',)),)))
        result = extract_procedure_details(corpus, enriched, CONFIG)
        trace = inspect_procedure_details(corpus, enriched, CONFIG)
        cue = trace['records'][0]['actions'][0]['cues'][0]
        self.assertTrue(cue['overlapping_argument_ids'])
        self.assertEqual(result['records'][0]['analysis_status'], 'ambiguous')
        self.assertEqual(result['records'][0]['actions'][0]['arguments'][:2],
                         enriched['records'][0]['actions'][0]['arguments'])
        self.assertEqual(trace['procedural_sha256'], result['result_sha256'])
        self.assertEqual(trace['result_sha256'], _json_digest({k:v for k,v in trace.items()
                                                               if k != 'result_sha256'}))

    def test_empty_and_leading_cues_are_reviewable(self):
        corpus, upstream = fixture('inspect valve if')
        trace = inspect_procedure_details(corpus, upstream, CONFIG)
        self.assertEqual(trace['records'][0]['actions'][0]['cues'][0]['status'], 'empty_value')
        corpus, upstream = fixture('if ready inspect valve')
        upstream = extract_action_candidates(corpus, ActionExtractionConfig(('inspect',), match_policy='anywhere'))
        trace = inspect_procedure_details(corpus, upstream, CONFIG)
        self.assertEqual(trace['records'][0]['actions'][0]['cues'][0]['status'],
                         'leading_cue_requires_review')

    def test_reject_stale_or_already_enriched(self):
        corpus, upstream = fixture('inspect valve if ready')
        other, _ = fixture('inspect lid if ready')
        with self.assertRaises(ContractError):
            extract_procedure_details(other, upstream, CONFIG)
        result = extract_procedure_details(corpus, upstream, CONFIG)
        with self.assertRaises(ContractError):
            extract_procedure_details(corpus, result, CONFIG)
        bad = copy.deepcopy(upstream)
        bad['records'][0]['actions'][0]['text'] = 'forged'
        with self.assertRaises(ContractError):
            extract_procedure_details(corpus, bad, CONFIG)

    def test_matrix_binding_and_null(self):
        binding = MatrixTextBinding('ML_Lab', 'dataset', 'rev', 'a'*64, 'b'*64)
        selection = TextSelection(binding, ('procedure',), ('r1', 'r2'))
        corpus = TextCorpus.create('matrix', [
            TextRecord.from_text(TextCellRef(binding, 'r1', 'procedure'), 'inspect valve if ready'),
            TextRecord(TextCellRef(binding, 'r2', 'procedure'), ResultStatus.NULL),
        ], selection=selection)
        upstream = extract_action_candidates(corpus, ActionExtractionConfig(('inspect',)))
        result = extract_procedure_details(corpus, upstream, CONFIG)
        self.assertEqual(result['selection_sha256'], selection.selection_sha256)
        self.assertEqual(result['records'][1]['analysis_status'], 'null')
        validate_procedural_artifact(result, corpus)

    def test_config_validation(self):
        for role, text in [('actor', 'if'), ('condition', ''), ('condition', 'only  if')]:
            with self.assertRaises(ContractError):
                DetailCue(role, text)
        with self.assertRaises(ContractError):
            DetailConfig((DetailCue('condition', 'if'), DetailCue('outcome', 'IF')))
        with self.assertRaises(ContractError):
            DetailConfig((DetailCue('condition', 'if'),), ('kg', 'kg'))
