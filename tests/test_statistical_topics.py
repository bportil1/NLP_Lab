import importlib.util
import unittest
from nlp_lab.statistical_topics import TopicOptions, fit_statistical_topics, inspect_topic
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.contracts import ContractError
from test_ml_clustering import fixture


@unittest.skipUnless(importlib.util.find_spec('sklearn'), 'Local sklearn required')
class TopicTests(unittest.TestCase):
    def test_lda_nmf(self):
        corpus, _ = fixture()
        model, counts = fit_transform_count_corpus(corpus)
        for method in ('lda', 'nmf'):
            result = fit_statistical_topics(corpus, counts, model, TopicOptions(2, method=method, missing='drop'))
            self.assertEqual(len(result['components']), 2)
            self.assertEqual(len(result['documents']), 6)
            self.assertTrue(inspect_topic(result, 0))
        with self.assertRaises(ContractError):
            fit_statistical_topics(corpus, counts, model, TopicOptions(2))
