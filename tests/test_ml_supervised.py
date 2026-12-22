import importlib.util
import unittest
from nlp_lab.classification_targets import TargetLabel, TargetSpec, TargetDecision, build_target_annotations
from nlp_lab.ml_supervised import SupervisedOptions, prepare_supervised, run_ml_supervised
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.contracts import ContractError
from test_ml_clustering import fixture


def setup():
    corpus, _ = fixture()
    _, vectors = fit_transform_count_corpus(corpus)
    spec = TargetSpec('category', (TargetLabel('valve', 'Valve'), TargetLabel('motor', 'Motor')))
    decisions = tuple(TargetDecision(r.record_id, ('valve' if i < 3 else 'motor',), 'reviewer')
                      for i,r in enumerate(corpus.records[:6]))
    annotations = build_target_annotations(corpus, spec, decisions)
    ids = tuple(r.record_id for r in corpus.records)
    options = SupervisedOptions('ridge', (ids[0], ids[1], ids[3], ids[4]), (ids[2], ids[5]), 1000)
    return corpus, vectors, annotations, spec, decisions, options


class SupervisedTests(unittest.TestCase):
    def test_split_validation(self):
        args = setup()
        self.assertEqual(len(prepare_supervised(*args)['train']), 4)
        with self.assertRaises(ContractError):
            SupervisedOptions('ridge', ('x',), ('x',), 10)

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_owner_search(self):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            result = run_ml_supervised(*setup(), parameter_grid={'alpha':[1.0]})
        self.assertEqual(result['estimator_id'], 'ridge')
        self.assertEqual(result['cv_folds_used'], 2)
