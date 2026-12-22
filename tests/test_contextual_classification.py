import unittest
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.contextual_classification import (
    ContextCue, ContextConfig, classify_context, validate_context_classification)


def corpus(*texts):
    return TextCorpus.create('fixture', [
        TextRecord.from_text(NativeTextRef('fixture', 'revision', str(i)), text)
        for i, text in enumerate(texts)
    ])


def config():
    return ContextConfig(
        (ContextCue('good', 'positive', kind='sentiment'),
         ContextCue('bad', 'negative', kind='sentiment'),
         ContextCue('pressure fault', 'equipment')),
        sentiment_inverses=(('positive', 'negative'), ('negative', 'positive')))


class ContextTests(unittest.TestCase):
    def test_negation_scope_and_evidence(self):
        source = corpus('not very good', 'not bad', 'not. good', 'pressure fault', 'good bad', '', 'nothing')
        result = classify_context(source, config())
        self.assertEqual([r['label'] for r in result['rows']],
                         ['negative', 'positive', 'positive', 'equipment', None, None, None])
        self.assertEqual(result['rows'][0]['scores']['negative'], 1.5)
        self.assertEqual(result['rows'][4]['state'], 'ambiguous')
        self.assertEqual(result['rows'][6]['state'], 'no_evidence')
        for record, row in zip(source.records, result['rows']):
            for evidence in row['evidence']:
                self.assertEqual(record.original_text[evidence['start']:evidence['end']], evidence['text'])
        validate_context_classification(result, source, config())
        result['rows'][0]['label'] = 'positive'
        with self.assertRaises(ContractError):
            validate_context_classification(result, source, config())

    def test_longest_cue_and_validation(self):
        rules = ContextConfig((ContextCue('pressure', 'short'), ContextCue('pressure fault', 'long')))
        self.assertEqual(classify_context(corpus('pressure fault'), rules)['rows'][0]['label'], 'long')
        with self.assertRaises(ContractError):
            ContextConfig((ContextCue('good', 'positive', kind='sentiment'),))
        with self.assertRaises(ContractError):
            ContextConfig((ContextCue('A', 'one'), ContextCue('a', 'two')))
