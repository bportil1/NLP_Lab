import copy
import importlib.util
import unittest
from nlp_lab.hierarchical_clustering import build_cluster_tree, cut_cluster_tree
from nlp_lab.ml_clustering import ClusteringOptions
from nlp_lab.contracts import ContractError
from test_ml_clustering import fixture


@unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
class TreeTests(unittest.TestCase):
    def test_tree_and_cuts(self):
        from threadpoolctl import threadpool_limits
        corpus, vectors = fixture()
        with threadpool_limits(limits=1):
            tree = build_cluster_tree(corpus, vectors,
                ClusteringOptions('agglomerative', 1000, missing='drop', zero='drop'))
        self.assertEqual(len(tree['nodes']), 11)
        for k in range(1, 7):
            cut = cut_cluster_tree(tree, clusters=k)
            self.assertEqual(len({a['cluster'] for a in cut['assignments']}), k)
        bad = copy.deepcopy(tree); bad['root'] = 0
        with self.assertRaises(ContractError):
            cut_cluster_tree(bad, clusters=2)
