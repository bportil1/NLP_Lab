import unittest
from nlp_lab.vocabulary import VocabularyConfig, build_vocabulary
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.contracts import NativeTextRef, ResultStatus, ContractError


def corpus(*texts):
    records = []
    for i, text in enumerate(texts):
        ref = NativeTextRef(source_id='vocab-test', revision='rev-1', unit_id=str(i))
        records.append(TextRecord(ref, ResultStatus.NULL, None) if text is None
                       else TextRecord.from_text(ref, text))
    return TextCorpus.create('vocab-test', records)


class VocabularyTests(unittest.TestCase):
    def test_counts_and_document_frequency(self):
        r = build_vocabulary(corpus('A a beta', 'beta A', '', None))
        self.assertEqual([(x['term'], x['term_frequency'], x['document_frequency'])
                          for x in r['terms']], [('a', 3, 2), ('beta', 2, 2)])
        self.assertEqual(r['coverage']['observed_document_count'], 3)
        self.assertEqual(r['coverage']['missing_record_count'], 1)
        self.assertIsNone(r['records'][-1]['token_count'])
    def test_filter_is_non_destructive(self):
        c = corpus('alpha alpha beta', 'beta')
        a = build_vocabulary(c, VocabularyConfig(min_term_frequency=2, min_document_frequency=2))
        self.assertEqual([x['term'] for x in a['terms']], ['beta'])
        self.assertEqual(a['coverage']['unfiltered_vocabulary_size'], 2)
        self.assertEqual(c.records[0].original_text, 'alpha alpha beta')
    def test_lexical_order(self):
        r = build_vocabulary(corpus('z z a'), VocabularyConfig(sort_by='lexical'))
        self.assertEqual([x['term'] for x in r['terms']], ['a', 'z'])
    def test_casefold(self):
        c = corpus('A a')
        self.assertEqual(len(build_vocabulary(c)['terms']), 1)
        self.assertEqual(len(build_vocabulary(c, VocabularyConfig(casefold=False))['terms']), 2)
    def test_empty(self):
        r = build_vocabulary(corpus(None, '', ' '))
        self.assertEqual(r['terms'], [])
        self.assertEqual(r['coverage']['observed_document_count'], 2)
    def test_unicode_and_determinism(self):
        c = corpus('naïve 東京 naïve')
        self.assertEqual(build_vocabulary(c), build_vocabulary(c))
        self.assertEqual(build_vocabulary(c)['terms'][0]['term'], 'naïve')
    def test_invalid_config(self):
        for kwargs in ({'min_term_frequency': 0}, {'min_document_frequency': True},
                       {'sort_by': 'arbitrary'}, {'casefold': 1}):
            with self.assertRaises(ContractError): VocabularyConfig(**kwargs)
        with self.assertRaises(ContractError): build_vocabulary(None)
    def test_large_repeated_terms(self):
        r = build_vocabulary(corpus('item ' * 12000))
        self.assertEqual(r['terms'][0]['term_frequency'], 12000)
