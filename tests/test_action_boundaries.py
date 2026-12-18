"""NLP-02D: heuristic action/clause boundary regression tests."""
import unittest
from nlp_lab.action_boundaries import (ActionBoundaryConfig, identify_action_boundaries,
                                      identify_corpus_action_boundaries)
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord


class ActionBoundaryTests(unittest.TestCase):
    def test_explicit_boundaries(self):
        text = 'open valve; close valve\nverify pressure'
        result = identify_action_boundaries(text)
        self.assertEqual([x['text'] for x in result], ['open valve', 'close valve', 'verify pressure'])
        self.assertTrue(all(text[x['start']:x['end']] == x['text'] for x in result))

    def test_conjunction_requires_declared_verb(self):
        config = ActionBoundaryConfig(action_verbs=('close', 'verify'))
        self.assertEqual([x['text'] for x in identify_action_boundaries('open valve and close valve then verify pressure', config)],
                         ['open valve', 'close valve', 'verify pressure'])
        self.assertEqual(len(identify_action_boundaries('red and blue indicator', config)), 1)

    def test_opt_in_vocabulary_and_no_claims(self):
        text = 'move carriage and inspect lens'
        self.assertEqual(len(identify_action_boundaries(text)), 1)
        result = identify_action_boundaries(text, ActionBoundaryConfig(action_verbs=('inspect',)))
        self.assertEqual([x['interpretation'] for x in result], ['candidate', 'candidate'])

    def test_unicode_offsets(self):
        text = '🔬 calibrate café; vérifier état'
        parts = identify_action_boundaries(text)
        self.assertEqual([x['text'] for x in parts], ['🔬 calibrate café', 'vérifier état'])
        self.assertEqual(parts[1]['start'], text.index('vérifier'))

    def test_missing_and_deterministic(self):
        corpus = TextCorpus('actions', (TextRecord.from_text(NativeTextRef('local', 'r', '1'), 'open;close'),
                                        TextRecord(NativeTextRef('local', 'r', '2'), ResultStatus.NULL),
                                        TextRecord.from_text(NativeTextRef('local', 'r', '3'), '')))
        first = identify_corpus_action_boundaries(corpus)
        self.assertEqual([len(x['clauses']) for x in first['records']], [2, 0, 0])
        self.assertEqual(first, identify_corpus_action_boundaries(corpus))

    def test_config_validation(self):
        for verbs in (['close'], ('two words',), ('',), (42,)):
            with self.assertRaises(ContractError): ActionBoundaryConfig(action_verbs=verbs)
        with self.assertRaises(ContractError): ActionBoundaryConfig(trim=1)

    def test_long_procedure(self):
        text = ('open; ' * 10002) + 'close'
        self.assertEqual(len(identify_action_boundaries(text)), 10003)

    def test_explicit_only(self):
        config = ActionBoundaryConfig(explicit_separators=False, conjunction_candidates=False)
        self.assertEqual(len(identify_action_boundaries('open; close and verify', config)), 1)
