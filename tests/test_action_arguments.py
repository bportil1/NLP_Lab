"""NLP-07C: conservative, source-linked object/target candidates."""
import copy
import unittest

from nlp_lab.action_arguments import (
    ArgumentRule, ArgumentExtractionConfig, extract_action_arguments, inspect_action_arguments,
)
from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.contracts import ContractError, NativeTextRef, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import validate_procedural_artifact


def fixture(text):
    record = TextRecord.from_text(NativeTextRef('notes', 'rev-1', 'r1'), text)
    corpus = TextCorpus.create('argument-test', [record])
    actions = extract_action_candidates(corpus, ActionExtractionConfig(
        ('move', 'copy', 'inspect', 'close', 'vérifier')))
    return corpus, actions


CONFIG = ArgumentExtractionConfig((
    ArgumentRule('move', ('to', 'into', 'onto')),
    ArgumentRule('copy', ('to',)),
    ArgumentRule('inspect'), ArgumentRule('close'), ArgumentRule('vérifier'),
))


class ArgumentTests(unittest.TestCase):
    def test_objects_targets_and_provenance(self):
        corpus, upstream = fixture('Move valve to bay; inspect lid; copy "a to b" to folder')
        original = copy.deepcopy(upstream)
        result = extract_action_arguments(corpus, upstream, CONFIG)
        validate_procedural_artifact(result, corpus)
        actions = result['records'][0]['actions']
        self.assertEqual([[(v['role'], v['text']) for v in a['arguments']] for a in actions],
                         [[('object', 'valve'), ('target', 'bay')],
                          [('object', 'lid')],
                          [('object', '"a to b"'), ('target', 'folder')]])
        self.assertEqual([a['id'] for a in actions],
                         [a['id'] for a in upstream['records'][0]['actions']])
        self.assertEqual(result['method']['settings']['upstream_sha256'], upstream['result_sha256'])
        self.assertEqual(upstream, original)
        self.assertFalse(result['records'][0]['relations'])
        self.assertTrue(all(v == 'unknown' for a in actions for v in a['interpretation'].values()))
        self.assertEqual(result, extract_action_arguments(corpus, upstream, CONFIG))

    def test_unicode_spans(self):
        corpus, upstream = fixture('vérifier câble 🧪')
        result = extract_action_arguments(corpus, upstream, CONFIG)
        arg = result['records'][0]['actions'][0]['arguments'][0]
        self.assertEqual(arg['text'], 'câble 🧪')
        self.assertEqual(corpus.records[0].original_text[arg['start']:arg['end']], arg['text'])

    def test_ambiguous_and_incomplete_are_reviewable(self):
        for text, reason in [('move valve to bay into rack', 'multiple_target_markers'),
                             ('move valve to', 'incomplete_target'),
                             ('inspect valve and lid', 'coordinated_phrase'),
                             ('move valve or lid to bay', 'coordinated_phrase'),
                             ('close', 'no_object'),
                             ('inspect (valve', 'unbalanced_context')]:
            with self.subTest(text=text):
                corpus, upstream = fixture(text)
                trace = inspect_action_arguments(corpus, upstream, CONFIG)
                self.assertEqual(trace['records'][0]['actions'][0]['status'], reason)
                self.assertEqual(trace['result_sha256'], _json_digest({
                    k: v for k, v in trace.items() if k != 'result_sha256'}))

    def test_quoted_nested_markers_and_conjunctions(self):
        corpus, upstream = fixture('move "A and B" (to C) to [bay 2]')
        result = extract_action_arguments(corpus, upstream, CONFIG)
        args = result['records'][0]['actions'][0]['arguments']
        self.assertEqual([x['text'] for x in args], ['"A and B" (to C)', '[bay 2]'])

    def test_unrecognized_rule_requires_review(self):
        corpus, upstream = fixture('close lid')
        config = ArgumentExtractionConfig((ArgumentRule('move', ('to',)),))
        result = extract_action_arguments(corpus, upstream, config)
        self.assertEqual(result['records'][0]['analysis_status'], 'ambiguous')
        self.assertEqual(result['records'][0]['actions'][0]['arguments'], [])
        self.assertEqual(inspect_action_arguments(corpus, upstream, config)
                         ['records'][0]['actions'][0]['status'], 'unrecognized_verb')

    def test_refuses_stale_or_preannotated_input(self):
        corpus, upstream = fixture('move valve to bay')
        other, _ = fixture('move valve to rack')
        with self.assertRaises(ContractError):
            extract_action_arguments(other, upstream, CONFIG)
        enriched = extract_action_arguments(corpus, upstream, CONFIG)
        with self.assertRaises(ContractError):
            extract_action_arguments(corpus, enriched, CONFIG)
        bad = copy.deepcopy(upstream)
        bad['records'][0]['actions'][0]['text'] = 'forged'
        with self.assertRaises(ContractError):
            extract_action_arguments(corpus, bad, CONFIG)

    def test_configuration_validation(self):
        for args in [('', ()), ('move', ('to', 'TO')), ('move', ['to'])]:
            with self.assertRaises(ContractError):
                ArgumentRule(*args)
        with self.assertRaises(ContractError):
            ArgumentExtractionConfig((ArgumentRule('move'), ArgumentRule('MOVE')))
        with self.assertRaises(ContractError):
            ArgumentExtractionConfig(())

    def test_missing_and_empty_preserved(self):
        from nlp_lab.contracts import ResultStatus
        corpus = TextCorpus.create('states', [
            TextRecord.from_text(NativeTextRef('notes', 'rev', 'empty'), ''),
            TextRecord(NativeTextRef('notes', 'rev', 'null'), ResultStatus.NULL, None),
        ])
        upstream = extract_action_candidates(corpus, ActionExtractionConfig(('move',)))
        result = extract_action_arguments(corpus, upstream, CONFIG)
        self.assertEqual([r['analysis_status'] for r in result['records']], ['empty', 'null'])
        validate_procedural_artifact(result, corpus)
