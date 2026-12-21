"""NLP-04E deterministic general-purpose NER baseline and structural checks."""
import copy
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.linguistic_providers import LinguisticProviderRegistry
from nlp_lab.named_entities import (
    LocalRuleNERProvider, NER_CAPABILITY, recognize_entities, validate_ner_result,
)


def corpus():
    return TextCorpus.create('ner-corpus', [
        TextRecord.from_text(NativeTextRef('local', 'v1', 'a'),
            '🔬 Ada Lovelace joined Example Org in Zürich on 2026-12-21 at 09:45 AM. Cost $1,234.50 (25%).'),
        TextRecord(NativeTextRef('local', 'v1', 'b'), ResultStatus.NULL),
        TextRecord.from_text(NativeTextRef('local', 'v1', 'c'), ''),
        TextRecord(NativeTextRef('local', 'v1', 'd'), ResultStatus.ABSENT),
        TextRecord.from_text(NativeTextRef('local', 'v1', 'e'),
            'Something Happened on 2026-02-30 at 25:88.'),
    ])


def provider():
    return LocalRuleNERProvider(gazetteer={
        'Ada Lovelace': 'PERSON', 'Example Org': 'ORG', 'Zürich': 'GPE',
    })


def resign(artifact):
    artifact['result_sha256'] = _json_digest({k: v for k, v in artifact.items() if k != 'result_sha256'})
    return artifact


class NERTests(unittest.TestCase):
    def setUp(self):
        self.c = corpus()
        self.p = provider()

    def test_general_named_entities_patterns_original_unicode_spans(self):
        artifact = recognize_entities(self.c, self.p)
        found = artifact['rows'][0]['annotations']
        self.assertEqual([(a['text'], a['label']) for a in found], [
            ('Ada Lovelace', 'PERSON'), ('Example Org', 'ORG'),
            ('Zürich', 'GPE'), ('2026-12-21', 'DATE'), ('09:45 AM', 'TIME'),
            ('$1,234.50', 'MONEY'), ('25%', 'PERCENT'),
        ])
        for a in found:
            self.assertEqual(self.c.records[0].original_text[a['start']:a['end']], a['text'])
            self.assertNotIn('score', a)  # no fake confidence predictions
        self.assertEqual(validate_ner_result(artifact, self.c, expected_provider=self.p.describe()), artifact)

    def test_missing_empty_and_invalid_dates_are_not_guesswork(self):
        rows = recognize_entities(self.c, self.p)['rows']
        self.assertEqual([r['analysis_status'] for r in rows],
                         ['ok', 'not_processed', 'no_match', 'not_processed', 'no_match'])
        self.assertIsNone(rows[1]['annotations'])
        self.assertEqual(rows[2]['annotations'], [])
        self.assertIsNone(rows[3]['relations'])
        self.assertEqual(rows[4]['annotations'], [])

    def test_no_proper_noun_guessing_without_gazetteer(self):
        c = TextCorpus.create('none', [TextRecord.from_text(
            NativeTextRef('local', 'r', 'a'), 'Alice visited London at Headquarters')])
        result = recognize_entities(c, LocalRuleNERProvider())
        self.assertEqual(result['rows'][0]['analysis_status'], 'no_match')
        self.assertEqual(result['rows'][0]['annotations'], [])

    def test_case_sensitive_and_literal_gazetteer(self):
        c = TextCorpus.create('case', [TextRecord.from_text(
            NativeTextRef('local', 'r', 'a'), 'OpenAI and openai; ACME (Inc.) and ACME Inc')])
        p = LocalRuleNERProvider(gazetteer={'OpenAI': 'ORG', 'ACME (Inc.)': 'ORG'}, case_sensitive=True)
        row = recognize_entities(c, p, settings={'pattern_labels': []})['rows'][0]
        self.assertEqual([a['text'] for a in row['annotations']], ['OpenAI', 'ACME (Inc.)'])
        self.assertEqual(row['annotations'][1]['start'], c.records[0].original_text.index('ACME (Inc.)'))

    def test_longest_leftmost_overlap_and_boundaries(self):
        c = TextCorpus.create('overlap', [TextRecord.from_text(
            NativeTextRef('local', 'r', 'a'), 'New York City and New York; xNew York')])
        p = LocalRuleNERProvider(gazetteer={'New York': 'GPE', 'New York City': 'GPE'})
        row = recognize_entities(c, p, settings={'pattern_labels': []})['rows'][0]
        self.assertEqual([a['text'] for a in row['annotations']], ['New York City', 'New York'])

    def test_configurable_patterns_and_valid_clock(self):
        c = TextCorpus.create('patterns', [TextRecord.from_text(NativeTextRef('local', 'r', 'a'),
            '22:59 13:70 12:15 PM 00:00 AM 2024-02-29 2023-02-29 $50 0.5%')])
        row = recognize_entities(c, LocalRuleNERProvider(), settings={
            'pattern_labels': ['DATE', 'TIME']})['rows'][0]
        self.assertEqual([(a['text'], a['label']) for a in row['annotations']], [
            ('22:59', 'TIME'), ('12:15 PM', 'TIME'), ('2024-02-29', 'DATE'),
        ])

    def test_bad_gazetteer_settings_rejected(self):
        for words in ({'Ada': 'INVALID'}, {'Ada': 1}, {'': 'PERSON'},
                      {'ADA': 'PERSON', 'ada': 'PERSON'}, ['Ada']):
            with self.subTest(words=words), self.assertRaises(ContractError):
                LocalRuleNERProvider(gazetteer=words)
        with self.assertRaises(ContractError):
            LocalRuleNERProvider(case_sensitive=1)
        for opts in ({'pattern_labels': 'DATE'}, {'pattern_labels': ['DATE', 'DATE']},
                     {'pattern_labels': ['INVALID']}, {'language': None}, {'other': True}):
            with self.subTest(opts=opts), self.assertRaises(ContractError):
                recognize_entities(self.c, self.p, settings=opts)

    def test_no_silent_language_fallback(self):
        artifact = recognize_entities(self.c, self.p, settings={'language': 'de'})
        self.assertEqual([r['analysis_status'] for r in artifact['rows']],
                         ['unsupported', 'not_processed', 'unsupported', 'not_processed', 'unsupported'])
        validate_ner_result(artifact, self.c)

    def test_registry_and_model_pin(self):
        registry = LinguisticProviderRegistry()
        registry.register(self.p)
        self.assertIs(registry.resolve(self.p.describe().provider_id, NER_CAPABILITY), self.p)
        with self.assertRaises(ContractError):
            registry.register(LocalRuleNERProvider())
        artifact = recognize_entities(self.c, self.p)
        with self.assertRaisesRegex(ContractError, 'revision'):
            validate_ner_result(artifact, self.c, expected_provider=LocalRuleNERProvider().describe())
        self.p._gazetteer['other'] = 'ORG'
        with self.assertRaisesRegex(ContractError, 'changed'):
            registry.resolve(self.p.describe().provider_id, NER_CAPABILITY)

    def test_tampering_rejected_even_after_checksum_rewrite(self):
        original = recognize_entities(self.c, self.p)
        for name in ('overlap', 'bad_label', 'wrong_slice', 'relation', 'empty_ok'):
            with self.subTest(name=name):
                data = copy.deepcopy(original)
                ann = data['rows'][0]['annotations']
                if name == 'overlap':
                    ann[1]['start'] = ann[0]['start']
                    ann[1]['text'] = self.c.records[0].original_text[ann[1]['start']:ann[1]['end']]
                elif name == 'bad_label':
                    ann[0]['label'] = 'MACHINE_PART'
                elif name == 'wrong_slice':
                    ann[0]['text'] = 'fake'
                elif name == 'relation':
                    data['rows'][0]['relations'].append({
                        'source_id': ann[0]['id'], 'target_id': ann[1]['id'], 'label': 'related'})
                else:
                    ann.clear()
                with self.assertRaises(ContractError):
                    validate_ner_result(resign(data), self.c)

    def test_source_provenance_and_repeatability(self):
        self.assertEqual(recognize_entities(self.c, self.p), recognize_entities(self.c, self.p))
        other = TextCorpus.create('different', list(self.c.records))
        with self.assertRaisesRegex(ContractError, 'revision'):
            validate_ner_result(recognize_entities(self.c, self.p), other)

    def test_many_entities_without_arbitrary_ceiling(self):
        text = ' '.join(['Ada'] * 10005)
        c = TextCorpus.create('long', [TextRecord.from_text(
            NativeTextRef('local', 'r', 'a'), text)])
        p = LocalRuleNERProvider(gazetteer={'Ada': 'PERSON'})
        artifact = recognize_entities(c, p, settings={'pattern_labels': []})
        self.assertEqual(len(artifact['rows'][0]['annotations']), 10005)
        validate_ner_result(artifact, c)


if __name__ == '__main__':
    unittest.main()
