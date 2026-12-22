import importlib.util
import unittest
from nlp_lab.embeddings import LocalWordEmbeddingProvider, embed_corpus
from nlp_lab.embedding_topics import discover_embedding_topics
from nlp_lab.ml_clustering import ClusteringOptions
from nlp_lab.contracts import ContractError
from test_ml_clustering import fixture


@unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
class EmbeddingTopicTests(unittest.TestCase):
    def test_local_topics(self):
        from threadpoolctl import threadpool_limits
        corpus, _ = fixture()
        provider = LocalWordEmbeddingProvider({'valve': [1., 0.], 'pressure': [1., 0.],
                                                'motor': [0., 1.], 'speed': [0., 1.]})
        vectors = embed_corpus(corpus, provider)
        with threadpool_limits(limits=1):
            result = discover_embedding_topics(corpus, vectors,
                ClusteringOptions('kmeans', 100, missing='drop'), parameter_grid={'n_clusters':[2]})
        self.assertEqual(len(result['topics']), 2)
        self.assertEqual(sum(t['count'] for t in result['topics']), 6)
        with self.assertRaises(ContractError):
            discover_embedding_topics(corpus, vectors, ClusteringOptions('kmeans', 100),
                                      parameter_grid={}, representatives=0)
