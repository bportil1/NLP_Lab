"""NLP-07E: explicit candidate execution facets and source evidence."""
import copy
import unittest

from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.contracts import (ContractError, NativeTextRef, MatrixTextBinding, ResultStatus,
                               TextCellRef, TextSelection, _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.execution_states import (
    ExecutionCue, ExecutionConfig, OutcomeValue, english_execution_config,
    classify_execution_candidates, inspect_execution_candidates,
)
from nlp_lab.procedure_details import DetailCue, DetailConfig, extract_procedure_details
from nlp_lab.procedures import validate_procedural_artifact

VERBS = ('inspect', 'inspected', 'move')
CONFIG = english_execution_config(VERBS)


def fixture(text, details=False):
    corpus = TextCorpus.create('execution-test', [
        TextRecord.from_text(NativeTextRef('notes', 'rev', 'row'), text)])
    upstream = extract_action_candidates(corpus, ActionExtractionConfig(VERBS, match_policy='anywhere'))
    if details:
        upstream = extract_procedure_details(corpus, upstream,
            DetailConfig((DetailCue('outcome', 'result'),)))
    return corpus, upstream


def classify(text, details=False):
    corpus, upstream = fixture(text, details)
    result = classify_execution_candidates(corpus, upstream, CONFIG)
    validate_procedural_artifact(result, corpus)
    trace = inspect_execution_candidates(corpus, upstream, CONFIG)
    return corpus, upstream, result, trace


class ExecutionTests(unittest.TestCase):
    def test_explicit_prefixes(self):
        cases = [
            ('planned to inspect valve', {'activity': 'planned'}),
            ('attempted to inspect valve', {'activity': 'attempted'}),
            ('tried to inspect valve', {'activity': 'attempted'}),
            ('did inspect valve', {'activity': 'performed'}),
            ('was inspected', {'activity': 'performed'}),
            ('did not inspect valve', {'activity': 'not_performed', 'polarity': 'negated'}),
            ("didn’t inspect valve", {'activity': 'not_performed', 'polarity': 'negated'}),
            ('was not inspected', {'polarity': 'negated', 'activity': 'not_performed'}),
            ('failed to inspect valve', {'outcome': 'failure'}),
            ('successfully inspected valve', {'outcome': 'success'}),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                corpus, upstream, result, trace = classify(text)
                action = result['records'][0]['actions'][0]
                facets = action['interpretation']
                for key, value in facets.items():
                    self.assertEqual(value, expected.get(key, 'unknown'))
                self.assertEqual(action['id'], upstream['records'][0]['actions'][0]['id'])
                self.assertEqual(action['review_status'], 'candidate')
                evidence = trace['records'][0]['actions'][0]['evidence'][0]['span']
                self.assertEqual(corpus.records[0].original_text[evidence['start']:evidence['end']],
                                 evidence['text'])

    def test_cued_verb_preferred_when_auxiliary_is_in_vocabulary(self):
        corpus, upstream = fixture('attempted to inspect valve')
        config = english_execution_config(('attempted', 'inspect'))
        result = classify_execution_candidates(corpus, upstream, config)
        trace = inspect_execution_candidates(corpus, upstream, config)
        self.assertEqual(result['records'][0]['actions'][0]['interpretation']['activity'], 'attempted')
        self.assertEqual(trace['records'][0]['actions'][0]['verb']['text'], 'inspect')

    def test_bare_verb_does_not_imply_performed(self):
        _, _, result, trace = classify('inspect valve')
        self.assertTrue(all(v == 'unknown' for v in result['records'][0]['actions'][0]['interpretation'].values()))
        self.assertEqual(trace['records'][0]['actions'][0]['status'], 'no_cues')

    def test_unknown_scope_does_not_apply_suffix_cue(self):
        _, _, result, trace = classify('might not have successfully inspected valve result: success', True)
        self.assertEqual(trace['records'][0]['actions'][0]['status'], 'unrecognized_prefix')
        self.assertEqual(result['records'][0]['actions'][0]['interpretation']['outcome'], 'unknown')
        self.assertEqual(result['records'][0]['analysis_status'], 'ambiguous')

    def test_outcome_from_explicit_detail_and_conflict(self):
        _, upstream, result, trace = classify('inspect valve result: partial', True)
        self.assertEqual(result['records'][0]['actions'][0]['interpretation']['outcome'], 'partial')
        self.assertEqual(trace['records'][0]['actions'][0]['evidence'][0]['argument_id'],
                         upstream['records'][0]['actions'][0]['arguments'][0]['id'])
        _, _, result, trace = classify('failed to inspect valve result: success', True)
        self.assertEqual(result['records'][0]['actions'][0]['interpretation']['outcome'], 'unknown')
        self.assertEqual(trace['records'][0]['actions'][0]['conflicts'], ['outcome'])
        self.assertEqual(result['records'][0]['analysis_status'], 'ambiguous')

    def test_neutral_prefix_and_quoted_cues(self):
        _, _, result, trace = classify('then did inspect "not failed"')
        self.assertEqual(result['records'][0]['actions'][0]['interpretation']['activity'], 'performed')
        self.assertEqual(trace['records'][0]['actions'][0]['evidence'][0]['span']['text'], 'did')
        _, _, result, _ = classify('inspect "failed to inspect"')
        self.assertEqual(result['records'][0]['actions'][0]['interpretation']['outcome'], 'unknown')

    def test_no_implicit_condition_or_order(self):
        _, upstream, result, trace = classify('inspect valve if ready; move valve')
        self.assertEqual(result['records'][0]['relations'], upstream['records'][0]['relations'])
        for action in result['records'][0]['actions']:
            self.assertEqual(action['interpretation']['conditionality'], 'unknown')
        self.assertEqual(trace['result_sha256'], _json_digest({
            k: v for k, v in trace.items() if k != 'result_sha256'}))

    def test_refuse_stale_and_preclassified(self):
        corpus, upstream, result, _ = classify('did inspect valve')
        other, _ = fixture('did inspect lid')
        with self.assertRaises(ContractError):
            classify_execution_candidates(other, upstream, CONFIG)
        with self.assertRaises(ContractError):
            classify_execution_candidates(corpus, result, CONFIG)
        bad = copy.deepcopy(upstream)
        bad['records'][0]['actions'][0]['text'] = 'forged'
        with self.assertRaises(ContractError):
            classify_execution_candidates(corpus, bad, CONFIG)

    def test_matrix_and_null(self):
        binding = MatrixTextBinding('ML_Lab', 'data', 'rev', 'a'*64, 'b'*64)
        selection = TextSelection(binding, ('procedure',), ('r1', 'r2'))
        corpus = TextCorpus.create('matrix', [
            TextRecord.from_text(TextCellRef(binding, 'r1', 'procedure'), 'did not inspect valve'),
            TextRecord(TextCellRef(binding, 'r2', 'procedure'), ResultStatus.NULL),
        ], selection=selection)
        upstream = extract_action_candidates(corpus, ActionExtractionConfig(VERBS, match_policy='anywhere'))
        result = classify_execution_candidates(corpus, upstream, CONFIG)
        self.assertEqual(result['selection_sha256'], selection.selection_sha256)
        self.assertEqual(result['records'][1]['analysis_status'], 'null')
        self.assertEqual(result['records'][0]['actions'][0]['interpretation']['polarity'], 'negated')

    def test_config_validation(self):
        with self.assertRaises(ContractError):
            ExecutionCue('did', (('activity', 'certain'),))
        with self.assertRaises(ContractError):
            ExecutionCue('did', (('activity', 'performed'), ('activity', 'planned')))
        with self.assertRaises(ContractError):
            ExecutionConfig(VERBS, (ExecutionCue('did', (('activity', 'performed'),)),
                                    ExecutionCue('DID', (('activity', 'planned'),))))
        with self.assertRaises(ContractError):
            OutcomeValue('ok', 'unknown')
        with self.assertRaises(ContractError):
            ExecutionConfig((), CONFIG.cues)
