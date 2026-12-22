import importlib.util
import unittest
from nlp_lab.procedure_clustering import prepare_action_clustering, cluster_procedures
from nlp_lab.ml_clustering import ClusteringOptions
from test_action_matrix import fixture


class ProcedureClusteringTests(unittest.TestCase):
    def test_source_links_and_missing(self):
        corpus, procedural = fixture()
        projected, vectors, links = prepare_action_clustering(corpus, procedural, unit='action')
        self.assertEqual(len(projected.records), len(links))
        self.assertTrue(all(l['action_id'] for l in links))
        projected, vectors, links = prepare_action_clustering(corpus, procedural, unit='procedure')
        self.assertNotIn(corpus.records[2].record_id, [l['record_id'] for l in links])
        self.assertEqual(vectors['shape'][0], len(links))

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_action_owner_run(self):
        from threadpoolctl import threadpool_limits
        corpus, procedural = fixture()
        with threadpool_limits(limits=1):
            result = cluster_procedures(corpus, procedural, ClusteringOptions('kmeans', 1000),
                                        unit='action', parameter_grid={'n_clusters':[2]})
        self.assertTrue(all(a['action_id'] for a in result['assignments']))
