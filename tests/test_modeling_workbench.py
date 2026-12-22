import http.client
import importlib.util
import json
from threading import Thread
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.modeling_workbench import modeling_catalog, run_modeling_workbench
from nlp_lab.web import create_server


def fixture():
    return TextCorpus.create('fixture', [
        TextRecord.from_text(NativeTextRef('fixture', '1', str(i)),
                             'inspect valve' if i < 3 else 'close lid') for i in range(6)])


def config(corpus):
    ids = [r.record_id for r in corpus.records]
    return {'task': 'classification', 'options': {'estimator_id': 'ridge',
        'train_ids': [ids[i] for i in (0, 1, 3, 4)], 'test_ids': [ids[2], ids[5]],
        'max_dense_cells': 1000, 'cv_folds': 2, 'random_state': 42, 'n_jobs': 1, 'scaling': 'none'},
        'text_config': {'representation': 'tfidf', 'min_document_frequency': 1},
        'predictors': None, 'text_column_id': None, 'interpret': False,
        'target': {'id': 'type', 'mode': 'single', 'labels': [
            {'id': 'a', 'name': 'A', 'parents': []}, {'id': 'b', 'name': 'B', 'parents': []}],
            'decisions': {rid: ['a' if i < 3 else 'b'] for i, rid in enumerate(ids)}, 'reviewer': 'r'},
        'parameter_grid': {'alpha': [1.0]}}


class WorkbenchTests(unittest.TestCase):
    def test_catalog_and_invalid_config(self):
        corpus = fixture()
        page = modeling_catalog(corpus, offset=3, limit=2)
        self.assertEqual(page['next_offset'], 5)
        self.assertEqual(page['records'][0]['record_id'], corpus.records[3].record_id)
        with self.assertRaises(ContractError):
            modeling_catalog(corpus, offset=-1)
        bad = config(corpus)
        bad['task'] = 'regression'
        with self.assertRaises(ContractError):
            run_modeling_workbench(corpus, None, bad)

    def test_http_catalog_and_stale_revision(self):
        corpus = fixture()
        with create_server(corpus=corpus) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            host = f'127.0.0.1:{server.server_port}'
            def post(body, origin=None):
                conn = http.client.HTTPConnection(host, timeout=5)
                try:
                    conn.request('POST', '/api/modeling/catalog', json.dumps(body),
                        {'Content-Type': 'application/json', 'Origin': origin or 'http://' + host})
                    response = conn.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    conn.close()
            try:
                self.assertEqual(post({'corpus_sha256': corpus.corpus_sha256, 'offset': 0})[0], 200)
                self.assertEqual(post({'corpus_sha256': 'stale', 'offset': 0})[0], 400)
                self.assertEqual(post({'corpus_sha256': corpus.corpus_sha256, 'offset': 0},
                                      'http://example.org')[0], 403)
            finally:
                server.shutdown()
                thread.join()

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_local_training(self):
        from threadpoolctl import threadpool_limits
        corpus = fixture()
        with threadpool_limits(limits=1):
            result = run_modeling_workbench(corpus, None, config(corpus))
        self.assertEqual(result['task'], 'classification')
        self.assertEqual(len(result['report']['classification']['test_predictions']), 2)
