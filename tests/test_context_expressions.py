"""NLP-04G deterministic lexical context cues with source binding."""
import copy
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.context_expressions import (
    CONTEXT_CAPABILITY, LocalContextExpressionProvider,
    detect_context_expressions, validate_context_result,
)
from nlp_lab.linguistic_providers import LinguisticProviderRegistry


def sample_corpus():
    return TextCorpus.create('procedure-context', [
        TextRecord.from_text(NativeTextRef('local', 'r1', 'a'),
                             '🔧 If the valve is shut, do not start; you must inspect before restart.'),
        TextRecord(NativeTextRef('local', 'r1', 'b'), ResultStatus.NULL),
        TextRecord.from_text(NativeTextRef('local', 'r1', 'c'), ''),
        TextRecord(NativeTextRef('local', 'r1', 'd'), ResultStatus.ABSENT),
    ])


def resign(value):
    value['result_sha256'] = _json_digest({k: v for k, v in value.items() if k != 'result_sha256'})
    return value


class ContextExpressionTests(unittest.TestCase):
    def setUp(self):
        self.c = sample_corpus()
        self.p = LocalContextExpressionProvider()

    def test_negation_modality_condition_and_temporal_cues(self):
        result = detect_context_expressions(self.c, self.p)
        anns = result['rows'][0]['annotations']
        self.assertEqual([(a['text'], a['label']) for a in anns], [
            ('If', 'CONDITIONAL_CUE'), ('do not', 'NEGATION_CUE'),
            ('must', 'MODALITY_CUE'), ('before', 'CONTEXT_CUE'),
        ])
        for a in anns:
            text = self.c.records[0].original_text
            self.assertEqual(text[a['start']:a['end']], a['text'])
            self.assertEqual(a['attributes']['interpretation'], 'lexical_candidate')
            self.assertNotIn('score', a)
        self.assertEqual(validate_context_result(result, self.c, expected_provider=self.p.describe()), result)

    def test_missing_null_observed_empty(self):
        rows = detect_context_expressions(self.c, self.p)['rows']
        self.assertEqual([row['analysis_status'] for row in rows],
                         ['ok', 'not_processed', 'no_match', 'not_processed'])
        self.assertIsNone(rows[1]['annotations'])
        self.assertEqual(rows[2]['annotations'], [])
        self.assertIsNone(rows[3]['relations'])

    def test_multiword_precedence_and_contractions(self):
        corpus = TextCorpus.create('longest', [TextRecord.from_text(
            NativeTextRef('local', 'v1', 'a'),
            'Only if safe may operate; cannot start; can’t start; don’t open, not ready.')])
        result = detect_context_expressions(corpus, self.p)
        self.assertEqual([a['text'] for a in result['rows'][0]['annotations']],
                         ['Only if', 'may', 'cannot', 'can’t', 'don’t', 'not'])

    def test_quoted_cues_are_opt_in_and_contractions_are_not_quotes(self):
        text = 'Say "do not" then do not run; `may` can operate; don\'t reset.'
        corpus = TextCorpus.create('quotes', [TextRecord.from_text(
            NativeTextRef('local', 'v1', 'a'), text)])
        default = detect_context_expressions(corpus, self.p)['rows'][0]['annotations']
        self.assertEqual([a['text'] for a in default], ['then', 'do not', 'can', "don't"])
        all_cues = detect_context_expressions(corpus, self.p, settings={
            'include_quoted': True})['rows'][0]['annotations']
        self.assertEqual([a['text'] for a in all_cues],
                         ['do not', 'then', 'do not', 'may', 'can', "don't"])

    def test_type_filtering_and_unsupported_language(self):
        result = detect_context_expressions(self.c, self.p, settings={'cue_types': ['NEGATION']})
        self.assertEqual([a['text'] for a in result['rows'][0]['annotations']], ['do not'])
        self.assertEqual(detect_context_expressions(self.c, self.p, settings={
            'cue_types': []})['rows'][0]['analysis_status'], 'no_match')
        unsupported = detect_context_expressions(self.c, self.p, settings={'language': 'de'})
        self.assertEqual([r['analysis_status'] for r in unsupported['rows']],
                         ['unsupported', 'not_processed', 'unsupported', 'not_processed'])
        validate_context_result(unsupported, self.c)

    def test_configurable_domain_cues_and_revision_pin(self):
        p = LocalContextExpressionProvider(extra_cues={
            'CONDITIONAL': {'contingent on': 'condition'},
            'NEGATION': {'blocked from': 'prohibition'},
        })
        c = TextCorpus.create('custom', [TextRecord.from_text(
            NativeTextRef('local', 'v1', 'x'), 'Blocked from restart; contingent on test result.')])
        annotations = detect_context_expressions(c, p)['rows'][0]['annotations']
        self.assertEqual([a['text'] for a in annotations], ['Blocked from', 'contingent on'])
        self.assertTrue(all(a['attributes']['origin'] == 'custom' for a in annotations))
        with self.assertRaisesRegex(ContractError, 'revision'):
            validate_context_result(detect_context_expressions(c, p), c,
                                    expected_provider=self.p.describe())

    def test_settings_and_custom_catalog_fail_closed(self):
        for bad in ({'other': True}, {'language': None}, {'cue_types': 'NEGATION'},
                    {'cue_types': ['NEGATION', 'NEGATION']}, {'cue_types': ['UNKNOWN']},
                    {'include_quoted': 1}):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                detect_context_expressions(self.c, self.p, settings=bad)
        for bad in ({'OTHER': {'foo': 'bar'}}, {'NEGATION': ['foo']},
                    {'NEGATION': {'not': 'negative'}}, {'CONTEXT': {'': 'x'}},
                    {'MODALITY': {'maybe\n': 'x'}}, {'MODALITY': {'okay': ''}}):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                LocalContextExpressionProvider(extra_cues=bad)
        with self.assertRaises(ContractError):
            LocalContextExpressionProvider(case_sensitive='no')

    def test_provenance_registry_and_determinism(self):
        registry = LinguisticProviderRegistry()
        registry.register(self.p)
        self.assertIs(registry.resolve(self.p.describe().provider_id, CONTEXT_CAPABILITY), self.p)
        artifact = detect_context_expressions(self.c, self.p)
        self.assertEqual(artifact, detect_context_expressions(self.c, self.p))
        changed = TextCorpus.create('other-corpus', list(self.c.records))
        with self.assertRaisesRegex(ContractError, 'revision'):
            validate_context_result(artifact, changed)

    def test_tampering_rejected_even_with_new_result_checksum(self):
        original = detect_context_expressions(self.c, self.p, settings={'cue_types': ['NEGATION', 'MODALITY', 'CONDITIONAL', 'CONTEXT']})
        for name in ('label', 'subtype', 'builtin-subtype', 'origin', 'overlap', 'relation', 'status', 'selection', 'slice'):
            with self.subTest(name=name):
                changed = copy.deepcopy(original)
                anns = changed['rows'][0]['annotations']
                if name == 'label':
                    anns[0]['label'] = 'PERSON'
                elif name == 'subtype':
                    anns[0]['attributes']['subtype'] = ''
                elif name == 'builtin-subtype':
                    anns[0]['attributes']['subtype'] = 'alternative'
                elif name == 'origin':
                    anns[0]['attributes']['origin'] = 'remote'
                elif name == 'overlap':
                    anns[1]['start'] = anns[0]['start']
                    anns[1]['text'] = self.c.records[0].original_text[anns[1]['start']:anns[1]['end']]
                elif name == 'relation':
                    changed['rows'][0]['relations'].append({
                        'source_id': anns[0]['id'], 'target_id': anns[1]['id'], 'label': 'scopes'})
                elif name == 'status':
                    changed['rows'][0]['analysis_status'] = 'no_match'
                elif name == 'selection':
                    changed['method']['settings_json'] = '{"cue_types": []}'
                elif name == 'slice':
                    anns[0]['text'] = 'other'
                with self.assertRaises(ContractError):
                    validate_context_result(resign(changed), self.c)

    def test_literal_boundaries_no_prohibited_semantic_inference(self):
        c = TextCorpus.create('not', [TextRecord.from_text(
            NativeTextRef('local', 'r1', 'x'),
            'ifconfig cannot; willnot; notable; safety; mayday; do not run')])
        anns = detect_context_expressions(c, self.p)['rows'][0]['annotations']
        self.assertEqual([a['text'] for a in anns], ['cannot', 'do not'])
        self.assertEqual(anns[0]['attributes']['interpretation'], 'lexical_candidate')

    def test_many_cues_without_arbitrary_ceiling(self):
        c = TextCorpus.create('long', [TextRecord.from_text(
            NativeTextRef('local', 'v1', 'x'), ' '.join(['must'] * 10007))])
        result = detect_context_expressions(c, self.p, settings={'cue_types': ['MODALITY']})
        self.assertEqual(len(result['rows'][0]['annotations']), 10007)
        validate_context_result(result, c, expected_provider=self.p.describe())


if __name__ == '__main__':
    unittest.main()
