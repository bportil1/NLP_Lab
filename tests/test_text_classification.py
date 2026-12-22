import importlib.util
import unittest
from nlp_lab.text_classification import TextClassificationConfig, classify_text
from nlp_lab.contracts import ContractError
from test_ml_supervised import setup


@unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
class TextClassificationTests(unittest.TestCase):
    def test_train_only_vocabulary(self):
        from threadpoolctl import threadpool_limits
        corpus, _, annotations, spec, decisions, options = setup()
        with threadpool_limits(limits=1):
            for representation in ('count', 'tfidf'):
                result = classify_text(corpus, annotations, spec, decisions, options,
                    parameter_grid={'alpha':[1.0]}, text_config=TextClassificationConfig(representation))
                terms = {t['term'] for t in result['model']['terms']}
                self.assertNotIn('inspect', terms)  # Present only in held-out fixture record.
                self.assertEqual(result['classification']['estimator_id'], 'ridge')

    def test_invalid_config(self):
        with self.assertRaises(ContractError):
            TextClassificationConfig('unknown')
