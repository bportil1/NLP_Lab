import unittest
from nlp_lab.ngrams import NgramConfig, extract_ngrams, extract_corpus_ngrams
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.contracts import NativeTextRef, ResultStatus, ContractError


def corpus(*texts):
    records = []
    for i, value in enumerate(texts):
        ref = NativeTextRef(source_id='ngrams-test', revision='rev-1', unit_id=str(i))
        records.append(TextRecord(ref, ResultStatus.NULL, None) if value is None
                       else TextRecord.from_text(ref, value))
    return TextCorpus.create('ngrams-test', records)


class NgramTests(unittest.TestCase):
    def test_word_bigrams_and_original_spans(self):
        text = 'Open  valve; close valve'
        grams = extract_ngrams(text, NgramConfig(min_n=2, max_n=2))
        self.assertEqual([g['key'] for g in grams], ['open valve', 'valve close', 'close valve'])
        self.assertEqual(grams[0]['text'], 'Open  valve')
        self.assertTrue(all(text[g['start']:g['end']] == g['text'] for g in grams))
    def test_character_overlapping(self):
        grams = extract_ngrams('aaaa', NgramConfig(mode='character', min_n=2, max_n=2))
        self.assertEqual(len(grams), 3)
        self.assertEqual([g['start'] for g in grams], [0, 1, 2])
    def test_character_whitespace_policy(self):
        text = 'a b'
        grams = extract_ngrams(text, NgramConfig(mode='character', min_n=2, max_n=2, include_whitespace=False))
        self.assertEqual(grams, [])
        self.assertEqual(len(extract_ngrams(text, NgramConfig(mode='character', min_n=2, max_n=2))), 2)
    def test_unicode_and_casefold(self):
        text = 'Straße 東京'
        grams = extract_ngrams(text, NgramConfig(min_n=1, max_n=1))
        self.assertEqual(grams[0]['key'], 'strasse')
        self.assertEqual(grams[0]['text'], 'Straße')
        self.assertEqual(grams[1]['text'], '東京')
    def test_corpus_frequency_missing_and_provenance(self):
        c = corpus('a b a', 'a b', '', None)
        r = extract_corpus_ngrams(c, NgramConfig(min_n=2, max_n=2))
        self.assertEqual(r['terms'][0]['key'], 'a b')
        self.assertEqual((r['terms'][0]['term_frequency'], r['terms'][0]['document_frequency']), (2, 2))
        self.assertEqual(r['coverage']['observed_document_count'], 3)
        self.assertIsNone(r['records'][-1]['ngrams'])
        self.assertEqual(r, extract_corpus_ngrams(c, NgramConfig(min_n=2, max_n=2)))
        self.assertEqual(c.records[0].original_text, 'a b a')
    def test_invalid_config_and_inputs(self):
        for kwargs in ({'min_n': 0}, {'max_n': 0}, {'min_n': 3, 'max_n': 2},
                       {'mode': 'byte'}, {'casefold': 1}, {'min_n': True}):
            with self.assertRaises(ContractError): NgramConfig(**kwargs)
        with self.assertRaises(ContractError): extract_ngrams(None)
        with self.assertRaises(ContractError): extract_corpus_ngrams(None)
    def test_no_arbitrary_ngram_ceiling(self):
        grams = extract_ngrams('x ' * 11000, NgramConfig(min_n=2, max_n=2))
        self.assertEqual(len(grams), 10999)
