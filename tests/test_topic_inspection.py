import importlib.util
import unittest
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.topic_inspection import inspect_statistical_vocabulary, inspect_embedding_vocabulary
from nlp_lab.statistical_topics import TopicOptions, fit_statistical_topics
from nlp_lab.embeddings import LocalWordEmbeddingProvider, embed_corpus
from nlp_lab.embedding_topics import discover_embedding_topics
from nlp_lab.ml_clustering import ClusteringOptions
from nlp_lab.contracts import ContractError
from test_ml_clustering import fixture


@unittest.skipUnless(importlib.util.find_spec('sklearn'), 'Local sklearn required')
class InspectionTests(unittest.TestCase):
    def test_statistical(self):
        corpus, _ = fixture()
        model, counts = fit_transform_count_corpus(corpus)
        result = fit_statistical_topics(corpus, counts, model, TopicOptions(2, missing='drop'))
        self.assertEqual(len(inspect_statistical_vocabulary(result, top_terms=2)), 2)

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_embedding(self):
        from threadpoolctl import threadpool_limits
        corpus, _ = fixture()
        model, counts = fit_transform_count_corpus(corpus)
        embeddings = embed_corpus(corpus, LocalWordEmbeddingProvider({
            'valve':[1.,0.], 'pressure':[1.,0.], 'motor':[0.,1.], 'speed':[0.,1.]}))
        with threadpool_limits(limits=1):
            result = discover_embedding_topics(corpus, embeddings,
                ClusteringOptions('kmeans', 100, missing='drop'), parameter_grid={'n_clusters':[2]})
        report = inspect_embedding_vocabulary(result, corpus, counts, model, top_terms=3)
        self.assertEqual(len(report['topics']), 2)
        with self.assertRaises(ContractError):
            inspect_embedding_vocabulary(result, corpus, counts, model, top_terms=0)
