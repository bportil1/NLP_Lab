"""NLP-06A local clustering bridge, with optional real ML_Lab integration."""
import copy
import importlib.util
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.ml_clustering import (ClusteringOptions, clustering_capabilities,
                                   prepare_clustering_input, run_ml_clustering, validate_ml_clustering)


def fixture():
    texts = ['valve pressure open', 'valve pressure close', 'valve pressure inspect',
             'motor speed start', 'motor speed stop', 'motor speed reset', '', None]
    records = [TextRecord.from_text(NativeTextRef('test', '1', str(i)), t) if t is not None else
               TextRecord(NativeTextRef('test', '1', str(i)), ResultStatus.NULL)
               for i, t in enumerate(texts)]
    corpus = TextCorpus.create('cluster-fixture', records)
    return corpus, fit_transform_count_corpus(corpus)[1]


class InputTests(unittest.TestCase):
    def test_explicit_missing_zero_and_budget(self):
        corpus, matrix = fixture()
        with self.assertRaisesRegex(ContractError, 'Unavailable'):
            prepare_clustering_input(corpus, matrix, ClusteringOptions('kmeans', 1000))
        p = prepare_clustering_input(corpus, matrix, ClusteringOptions('kmeans', 1000, missing='drop'))
        self.assertEqual(len(p['rows']), 7)
        self.assertEqual(p['rows'][-1]['entries'], [])
        self.assertEqual(p['excluded'][0]['reason'], 'missing')
        p = prepare_clustering_input(corpus, matrix, ClusteringOptions('kmeans', 1000, missing='drop', zero='drop'))
        self.assertEqual(len(p['rows']), 6)
        self.assertEqual([r['reason'] for r in p['excluded']], ['zero', 'missing'])
        with self.assertRaisesRegex(ContractError, 'budget'):
            prepare_clustering_input(corpus, matrix, ClusteringOptions('kmeans', 1, missing='drop'))

    def test_source_tampering_and_reordering(self):
        corpus, matrix = fixture()
        options = ClusteringOptions('kmeans', 1000, missing='drop')
        reordered = copy.deepcopy(matrix)
        reordered['rows'].reverse()
        reordered['result_sha256'] = _json_digest({k:v for k,v in reordered.items() if k != 'result_sha256'})
        self.assertEqual(prepare_clustering_input(corpus, matrix, options)['rows'],
                         prepare_clustering_input(corpus, reordered, options)['rows'])
        reordered['rows'][0]['text_sha256'] = 'bad'
        reordered['result_sha256'] = _json_digest({k:v for k,v in reordered.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            prepare_clustering_input(corpus, reordered, options)
        with self.assertRaises(ContractError):
            ClusteringOptions('kmeans', -1)


@unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
class OwnerTests(unittest.TestCase):
    def test_registry_and_real_kmeans(self):
        from threadpoolctl import threadpool_limits
        caps = clustering_capabilities()
        self.assertIn('kmeans', [e['id'] for e in caps['estimators']])
        corpus, matrix = fixture()
        options = ClusteringOptions('kmeans', 1000, missing='drop', zero='drop', repeats=2,
                                    stability_analysis=True)
        with threadpool_limits(limits=1):
            result = run_ml_clustering(corpus, matrix, options, parameter_grid={'n_clusters':[2]})
        validate_ml_clustering(result, corpus, matrix, options)
        bad = copy.deepcopy(result)
        bad['assignments'][0]['record_id'] = 'wrong'
        bad['result_sha256'] = _json_digest({k:v for k,v in bad.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            validate_ml_clustering(bad, corpus, matrix, options)
        self.assertEqual(len(result['assignments']), 6)
        self.assertEqual(len({r['cluster'] for r in result['assignments']}), 2)
        self.assertEqual(result['owner_result']['estimator_id'], 'kmeans')
        self.assertEqual(result['result_sha256'], _json_digest({k:v for k,v in result.items() if k != 'result_sha256'}))
        with self.assertRaisesRegex(ContractError, 'unknown estimator'):
            run_ml_clustering(corpus, matrix, options, parameter_grid={'not_a_parameter':[1]})
