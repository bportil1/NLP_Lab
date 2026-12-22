import copy
from pathlib import Path
import tempfile
import unittest

from nlp_lab.contracts import ContractError, _json_digest
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.ml_exchange import (build_ml_exchange, validate_exchange, verify_ml_decoder,
    import_ml_result, write_ml_exchange, read_ml_exchange)
from test_count_vectorization import corpus

try:
    import pah_shared
    SHARED = hasattr(pah_shared, 'matrix_workbench_export')
except ImportError:
    SHARED = False


def sealed(body):
    return {**body, 'result_sha256':_json_digest(body)}


@unittest.skipUnless(SHARED, 'Local PAH_Shared matrix APIs required')
class ExchangeTests(unittest.TestCase):
    def test_native_corpus_and_feature_roundtrip(self):
        c = corpus('open close open', '', None)
        model, matrix = fit_transform_count_corpus(c)
        exchange = build_ml_exchange(c, representation=matrix, feature_labels=['close','open'])
        decoded = validate_exchange(exchange.bundle(), corpus=c, representation=matrix)
        self.assertEqual(len(decoded['rows']), 3)
        self.assertNotIn('original_text', decoded['rows'][0]['values'])
        self.assertEqual(decoded['rows'][1]['values']['input_state'], 'empty')
        self.assertEqual(decoded['rows'][2]['values']['input_state'], 'null')
        features = exchange.bundle()['source']['columns'][2:]
        self.assertEqual(decoded['rows'][0]['values'][features[1]['id']], 2)
        self.assertIsNone(decoded['rows'][2]['values'][features[0]['id']])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'exchange.json'
            write_ml_exchange(exchange, path)
            self.assertEqual(read_ml_exchange(path, corpus=c, representation=matrix).bundle(), exchange.bundle())
            with self.assertRaises(FileExistsError):
                write_ml_exchange(exchange, path)

    def test_text_opt_in_and_changed_source_rejected(self):
        c = corpus('private', None)
        exchange = build_ml_exchange(c, include_text=True, format='csv')
        self.assertEqual(exchange.verify()['rows'][0]['values']['original_text'], 'private')
        with self.assertRaises(ContractError):
            validate_exchange(exchange.bundle(), corpus=corpus('changed', None))
        _, matrix = fit_transform_count_corpus(c)
        with self.assertRaises(ContractError):
            build_ml_exchange(corpus('different'), representation=matrix)
        with self.assertRaises(ContractError):
            build_ml_exchange(c, representation=matrix, max_materialized_cells=0)

    def test_tampered_exchange_rejected(self):
        c = corpus('one')
        bundle = build_ml_exchange(c).bundle()
        bundle['exchange']['text'] += 'x'
        bundle['exchange_sha256'] = _json_digest(bundle['exchange'])
        bundle['result_sha256'] = _json_digest({k:v for k,v in bundle.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            validate_exchange(bundle)

    def test_return_predictions_and_wrappers(self):
        c = corpus('one','two')
        result = sealed({'schema':'nlp-lab.supervised-result@1', 'corpus_sha256':c.corpus_sha256,
            'test_predictions':[{'record_id':c.records[1].record_id,'label':'yes'}]})
        wrapped = sealed({'schema':'nlp-lab.modeling-workbench@1',
                          'corpus_sha256':c.corpus_sha256, 'report':result})
        prediction = import_ml_result(c, wrapped)
        self.assertEqual(prediction['rows'][0]['record_id'], c.records[1].record_id)
        self.assertEqual(prediction['rows'][0]['labels'], ['yes'])
        wrapped['report']['test_predictions'][0]['label'] = 'changed'
        with self.assertRaises(ContractError):
            import_ml_result(c, wrapped)
        with self.assertRaises(ContractError):
            import_ml_result(corpus('other'), result)

    def test_actual_ml_decoder(self):
        try:
            from ml_lab.data import decode_working_matrix_export
        except ImportError:
            self.skipTest('Local ML_Lab unavailable')
        exchange = build_ml_exchange(corpus('hello', '', None))
        self.assertEqual(verify_ml_decoder(exchange)['rows'], exchange.verify()['rows'])
