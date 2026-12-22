import importlib.util
import unittest
from nlp_lab.classification_targets import TargetLabel, TargetSpec, TargetDecision, build_target_annotations
from nlp_lab.structured_classification import classify_targets
from nlp_lab.contracts import ContractError
from test_ml_supervised import setup


class StructuredTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_multilabel_and_hierarchy(self):
        from threadpoolctl import threadpool_limits
        corpus, vectors, _, _, _, options = setup()
        spec = TargetSpec('hierarchy', (TargetLabel('all','All'), TargetLabel('valve','Valve',('all',)),
                                        TargetLabel('motor','Motor',('all',))), mode='multi')
        decisions = tuple(TargetDecision(r.record_id, ('valve',) if i < 3 else ('motor',), 'reviewer')
                          for i,r in enumerate(corpus.records[:6]))
        annotations = build_target_annotations(corpus, spec, decisions)
        with threadpool_limits(limits=1):
            result = classify_targets(corpus, vectors, annotations, spec, decisions, options,
                                      parameter_grid={'alpha':[1.0]}, include_ancestors=True)
        self.assertEqual(result['models'][0]['model']['kind'], 'constant')
        self.assertEqual(len(result['predictions']), 2)
        self.assertIn('all', result['predictions'][0]['truth'])
        with self.assertRaises(ContractError):
            classify_targets(corpus, vectors, annotations, spec, decisions,
                             type(options)('ridge', options.train_ids, ('unknown',), 1000),
                             parameter_grid={})
