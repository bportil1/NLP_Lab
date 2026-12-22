import copy
import importlib.util
import unittest

from nlp_lab.contracts import ContractError, _json_digest
from nlp_lab.document_clustering import document_cluster_report, inspect_document_clusters, cluster_documents
from nlp_lab.ml_clustering import ClusteringOptions
from test_ml_clustering import fixture


@unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
class DocumentClusters(unittest.TestCase):
    def test_source_report_and_pagination(self):
        from threadpoolctl import threadpool_limits
        corpus, vectors = fixture()
        options = ClusteringOptions('kmeans', 1000, missing='drop', zero='drop')
        with threadpool_limits(limits=1):
            result = cluster_documents(corpus, vectors, options, parameter_grid={'n_clusters':[2]})
        report = result['documents']
        self.assertEqual(sum(g['count'] for g in report['groups']), 6)
        self.assertEqual(len(report['excluded']), 2)
        group = report['groups'][0]
        page = inspect_document_clusters(report, cluster=group['cluster'], limit=1)
        self.assertEqual(len(page['records']), 1)
        if page['next_offset'] is not None:
            second = inspect_document_clusters(report, cluster=group['cluster'], offset=page['next_offset'])
            self.assertNotEqual(page['records'][0]['record_id'], second['records'][0]['record_id'])
        bad = copy.deepcopy(report); bad['groups'][0]['count'] = 999
        with self.assertRaises(ContractError):
            inspect_document_clusters(bad, cluster=group['cluster'])
        self.assertEqual(document_cluster_report(result['clustering'], corpus, vectors, options), report)
