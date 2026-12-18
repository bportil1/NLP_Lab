import copy
import math
import unittest
from nlp_lab.tfidf import TfidfConfig, fit_tfidf, transform_tfidf, fit_transform_tfidf
from nlp_lab.contracts import NativeTextRef, ResultStatus, ContractError
from nlp_lab.corpus import TextCorpus, TextRecord


def corpus(*texts):
    records = []
    for i, text in enumerate(texts):
        ref = NativeTextRef(source_id='tfidf', revision='1', unit_id=str(i))
        records.append(TextRecord(ref, ResultStatus.NULL, None) if text is None else TextRecord.from_text(ref, text))
    return TextCorpus.create('tfidf', records)


class TfidfTests(unittest.TestCase):
    def test_smoothed_idf_and_sparse(self):
        model, matrix = fit_transform_tfidf(corpus('alpha beta beta', 'alpha', '', None), TfidfConfig(norm='none'))
        self.assertEqual(matrix['shape'], [4, 2])
        self.assertAlmostEqual(model['terms'][0]['idf'], 1 + math.log(4/3))
        self.assertAlmostEqual(model['terms'][1]['idf'], 1 + math.log(4/2))
        self.assertEqual(matrix['rows'][2]['entries'], [])
        self.assertIsNone(matrix['rows'][3]['entries'])
        self.assertAlmostEqual(matrix['rows'][0]['entries'][1][1], 2*(1+math.log(2)))
    def test_unsmoothed(self):
        model = fit_tfidf(corpus('alpha beta', 'alpha'), TfidfConfig(smooth_idf=False))
        self.assertAlmostEqual(model['terms'][0]['idf'], 1)
        self.assertAlmostEqual(model['terms'][1]['idf'], 1+math.log(2))
    def test_normalization(self):
        for norm in ('l1', 'l2'):
            _, matrix = fit_transform_tfidf(corpus('a b b'), TfidfConfig(norm=norm))
            values = [v for _,v in matrix['rows'][0]['entries']]
            size = sum(abs(v) for v in values) if norm=='l1' else math.sqrt(sum(v*v for v in values))
            self.assertAlmostEqual(size, 1)
    def test_sublinear_and_unknowns(self):
        model = fit_tfidf(corpus('alpha beta'), TfidfConfig(sublinear_tf=True, norm='none'))
        matrix = transform_tfidf(corpus('beta beta gamma', None), model)
        self.assertAlmostEqual(matrix['rows'][0]['entries'][0][1], 1+math.log(2))
        self.assertEqual(matrix['unknown_token_count'], 1)
        self.assertIsNone(matrix['rows'][1]['entries'])
    def test_frozen_vocabulary_and_determinism(self):
        c = corpus('東京 naïve', '', None)
        before = c.corpus_sha256
        model, matrix = fit_transform_tfidf(c)
        self.assertEqual(matrix, transform_tfidf(c, model))
        self.assertEqual(before, c.corpus_sha256)
        self.assertEqual(model, fit_tfidf(c))
    def test_tampering(self):
        c = corpus('alpha beta')
        model = fit_tfidf(c)
        bad = copy.deepcopy(model)
        bad['terms'][0]['idf'] = 999
        with self.assertRaises(ContractError): transform_tfidf(c, bad)
        bad = copy.deepcopy(model)
        bad['terms'][0]['idf'] = 999
        from nlp_lab.contracts import _json_digest
        bad['model_sha256'] = _json_digest({k:v for k,v in bad.items() if k!='model_sha256'})
        with self.assertRaises(ContractError): transform_tfidf(c, bad)
    def test_invalid_config(self):
        for kw in ({'norm':'l0'}, {'smooth_idf':1}, {'sublinear_tf':None}, {'min_term_frequency':0}):
            with self.assertRaises(ContractError): TfidfConfig(**kw)
    def test_empty_vocabulary(self):
        model, matrix = fit_transform_tfidf(corpus('', None))
        self.assertEqual(model['terms'], [])
        self.assertEqual(matrix['shape'], [2,0])
