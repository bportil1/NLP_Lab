"""Explicit lexical action normalization, with no inferred equivalence."""
import copy
import unittest

from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.action_terminology import (
    ActionTerm, TerminologyConfig, normalize_action_terms, inspect_action_terms,
)
from nlp_lab.contracts import (ContractError, MatrixTextBinding, NativeTextRef, ResultStatus,
                               TextCellRef, TextSelection, _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.execution_states import english_execution_config, classify_execution_candidates
from nlp_lab.procedures import validate_procedural_artifact

VERBS = ('close', 'shut', 'inspect', 'vérifier', 'straße')
CONFIG = TerminologyConfig((
    ActionTerm('close', 'Close', ('close', 'shut', 'shut down')),
    ActionTerm('inspect', 'Inspect', ('inspect', 'vérifier')),
    ActionTerm('street', 'Street', ('straße',)),
), ('', 'did not', 'planned to', 'then'))


def fixture(text):
    corpus = TextCorpus.create('terms', [
        TextRecord.from_text(NativeTextRef('notes', 'rev', 'r1'), text)])
    upstream = extract_action_candidates(corpus, ActionExtractionConfig(VERBS, match_policy='anywhere'))
    return corpus, upstream


class TerminologyTests(unittest.TestCase):
    def test_aliases_and_longest_phrase(self):
        corpus, upstream = fixture('shut down pump; close lid; inspect valve')
        original = copy.deepcopy(upstream)
        result = normalize_action_terms(corpus, upstream, CONFIG)
        validate_procedural_artifact(result, corpus)
        self.assertEqual([a['canonical_id'] for a in result['records'][0]['actions']],
                         ['close', 'close', 'inspect'])
        trace = inspect_action_terms(corpus, upstream, CONFIG)
        self.assertEqual(trace['records'][0]['actions'][0]['span']['text'], 'shut down')
        self.assertEqual(upstream, original)
        self.assertEqual(result['method']['settings']['upstream_sha256'], upstream['result_sha256'])
        self.assertEqual(trace['procedural_sha256'], result['result_sha256'])
        self.assertEqual(trace['result_sha256'], _json_digest({
            k: v for k, v in trace.items() if k != 'result_sha256'}))

    def test_preserves_execution_and_identity(self):
        corpus, upstream = fixture('did not close lid')
        classified = classify_execution_candidates(corpus, upstream, english_execution_config(VERBS))
        result = normalize_action_terms(corpus, classified, CONFIG)
        a = result['records'][0]['actions'][0]
        old = classified['records'][0]['actions'][0]
        self.assertEqual(a['id'], old['id'])
        self.assertEqual(a['interpretation'], old['interpretation'])
        self.assertEqual(a['interpretation']['polarity'], 'negated')
        self.assertEqual(a['canonical_id'], 'close')

    def test_ambiguous_alias_is_not_assigned(self):
        config = TerminologyConfig((ActionTerm('a', 'A', ('inspect',)),
                                    ActionTerm('b', 'B', ('inspect',))))
        corpus, upstream = fixture('inspect valve')
        result = normalize_action_terms(corpus, upstream, config)
        trace = inspect_action_terms(corpus, upstream, config)['records'][0]['actions'][0]
        self.assertIsNone(result['records'][0]['actions'][0]['canonical_id'])
        self.assertEqual(result['records'][0]['analysis_status'], 'ambiguous')
        self.assertEqual(trace['status'], 'ambiguous_alias')
        self.assertEqual([x['canonical_id'] for x in trace['alternatives']], ['a', 'b'])

    def test_unknown_prefix_and_quoted_mentions_do_not_map(self):
        for text in ('might inspect valve', 'inspect "close lid"'):
            corpus, upstream = fixture(text)
            result = normalize_action_terms(corpus, upstream, CONFIG)
            action = result['records'][0]['actions'][0]
            self.assertEqual(action['canonical_id'], None if text.startswith('might') else 'inspect')
        corpus, upstream = fixture('might "inspect" close valve')
        result = normalize_action_terms(corpus, upstream, CONFIG)
        self.assertIsNone(result['records'][0]['actions'][0]['canonical_id'])

    def test_unicode_original_spans(self):
        corpus, upstream = fixture('VÉRIFIER câble; STRASSE 🧪')
        trace = inspect_action_terms(corpus, upstream, CONFIG)['records'][0]['actions']
        self.assertEqual([t['span']['text'] for t in trace], ['VÉRIFIER', 'STRASSE'])
        self.assertEqual([t['canonical_id'] for t in trace], ['inspect', 'street'])
        for t in trace:
            span = t['span']
            self.assertEqual(corpus.records[0].original_text[span['start']:span['end']], span['text'])

    def test_stale_or_pre_normalized_input_rejected(self):
        corpus, upstream = fixture('close lid')
        result = normalize_action_terms(corpus, upstream, CONFIG)
        with self.assertRaises(ContractError):
            normalize_action_terms(corpus, result, CONFIG)
        other, _ = fixture('close valve')
        with self.assertRaises(ContractError):
            normalize_action_terms(other, upstream, CONFIG)

    def test_matrix_null_and_config(self):
        binding = MatrixTextBinding('ML_Lab', 'data', 'rev', 'a'*64, 'b'*64)
        selection = TextSelection(binding, ('procedure',), ('r1', 'r2'))
        corpus = TextCorpus.create('matrix', [
            TextRecord.from_text(TextCellRef(binding, 'r1', 'procedure'), 'close lid'),
            TextRecord(TextCellRef(binding, 'r2', 'procedure'), ResultStatus.NULL),
        ], selection=selection)
        upstream = extract_action_candidates(corpus, ActionExtractionConfig(VERBS))
        result = normalize_action_terms(corpus, upstream, CONFIG)
        self.assertEqual(result['selection_sha256'], selection.selection_sha256)
        self.assertEqual(result['records'][1]['analysis_status'], 'null')
        with self.assertRaises(ContractError):
            ActionTerm('a', 'A', ('close', 'CLOSE'))
        with self.assertRaises(ContractError):
            TerminologyConfig((ActionTerm('a', 'A', ('close',)), ActionTerm('a', 'B', ('shut',))))
        with self.assertRaises(ContractError):
            TerminologyConfig(CONFIG.terms, ('did not', 'DID NOT'))
