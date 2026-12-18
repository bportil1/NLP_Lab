import copy
import unittest
from nlp_lab.count_vectorization import (CountVectorizerConfig, fit_count_vectorizer,
                                          transform_count_corpus, fit_transform_count_corpus)
from nlp_lab.contracts import NativeTextRef, ResultStatus, ContractError
from nlp_lab.corpus import TextCorpus, TextRecord


def corpus(*texts):
    records = []
    for i, value in enumerate(texts):
        ref = NativeTextRef(source_id='counts', revision='1', unit_id=str(i))
        records.append(TextRecord(ref, ResultStatus.NULL, None) if value is None else TextRecord.from_text(ref, value))
    return TextCorpus.create('counts', records)


class CountVectorizationTests(unittest.TestCase):
    def test_sparse_counts_and_order(self):
        c = corpus('beta alpha beta', 'alpha', '', None)
        model, matrix = fit_transform_count_corpus(c)
        self.assertEqual([x['term'] for x in model['terms']], ['alpha', 'beta'])
        self.assertEqual(matrix['shape'], [4, 2])
        self.assertEqual(matrix['rows'][0]['entries'], [[0, 1], [1, 2]])
        self.assertEqual(matrix['rows'][1]['entries'], [[0, 1]])
        self.assertEqual(matrix['rows'][2]['entries'], [])
        self.assertIsNone(matrix['rows'][3]['entries'])
        self.assertEqual(matrix['rows'][0]['record_id'], c.records[0].record_id)
    def test_binary_and_case(self):
        c = corpus('A a B')
        _, matrix = fit_transform_count_corpus(c, CountVectorizerConfig(binary=True))
        self.assertEqual(matrix['rows'][0]['entries'], [[0, 1], [1, 1]])
        model = fit_count_vectorizer(c, CountVectorizerConfig(casefold=False))
        self.assertEqual(len(model['terms']), 3)
    def test_train_transform_unknowns(self):
        model = fit_count_vectorizer(corpus('alpha beta'))
        matrix = transform_count_corpus(corpus('beta gamma gamma', None), model)
        self.assertEqual(matrix['rows'][0]['entries'], [[1, 1]])
        self.assertEqual(matrix['unknown_token_count'], 2)
        self.assertIsNone(matrix['rows'][1]['unknown_token_count'])
    def test_filter_and_zero_vocabulary(self):
        c = corpus('alpha', 'beta')
        model, matrix = fit_transform_count_corpus(c, CountVectorizerConfig(min_document_frequency=2))
        self.assertEqual(model['terms'], [])
        self.assertEqual(matrix['shape'], [2, 0])
        self.assertEqual(matrix['unknown_token_count'], 2)
    def test_integrity_and_immutability(self):
        c = corpus('東京 naïve', None)
        before = c.corpus_sha256
        model, matrix = fit_transform_count_corpus(c)
        self.assertEqual(matrix, transform_count_corpus(c, model))
        self.assertEqual(before, c.corpus_sha256)
        broken = copy.deepcopy(model)
        broken['terms'][0]['term'] = 'modified'
        with self.assertRaises(ContractError): transform_count_corpus(c, broken)
    def test_invalid_configuration(self):
        for kwargs in ({'binary': 1}, {'casefold': 0}, {'min_term_frequency': True},
                       {'min_document_frequency': 0}):
            with self.assertRaises(ContractError): CountVectorizerConfig(**kwargs)
        with self.assertRaises(ContractError): fit_count_vectorizer(None)
    def test_large_counts(self):
        _, matrix = fit_transform_count_corpus(corpus('alpha ' * 12000))
        self.assertEqual(matrix['rows'][0]['entries'], [[0, 12000]])
