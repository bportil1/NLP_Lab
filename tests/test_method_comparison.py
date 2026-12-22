import copy
import importlib.util
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

from nlp_lab.contracts import ContractError, EvidenceKind, ProviderDescriptor
from nlp_lab.method_comparison import (CAPABILITY, RESPONSE, prepare_llm_request, run_local_llm,
    validate_llm_response, compare_methods)
from nlp_lab.experiment_routes import handle_experiment
from nlp_lab.web import create_server
from test_modeling_workbench import fixture, config


class FakeLocalProvider:
    def describe(self):
        return ProviderDescriptor('test-adapter', '1', (CAPABILITY,), EvidenceKind.MODEL_INTERPRETATION,
                                  model_id='test-model', model_revision='fixture-1')

    def classify(self, request):
        desc = asdict(self.describe())
        desc['capabilities'] = list(desc['capabilities'])
        desc['evidence_kind'] = desc['evidence_kind'].value
        return {'schema':RESPONSE, 'request_sha256':request['request_sha256'], 'provider':desc,
                'settings':{'temperature':0},
                'rows':[{'record_id':r['record_id'], 'status':'ok', 'label':label}
                        for r,label in zip(request['inputs'], ['a','b'])]}


class MethodComparisonTests(unittest.TestCase):
    def test_request_hides_holdout_labels_and_rejects_test_examples(self):
        corpus = fixture()
        cfg = config(corpus)
        request = prepare_llm_request(corpus, cfg, example_ids=cfg['options']['train_ids'][:1])
        self.assertEqual(len(request['examples']), 1)
        self.assertTrue(all('label' not in r for r in request['inputs']))
        with self.assertRaises(ContractError):
            prepare_llm_request(corpus, cfg, example_ids=cfg['options']['test_ids'])

    def test_provider_and_response_validation(self):
        corpus = fixture()
        cfg = config(corpus)
        response = run_local_llm(corpus, cfg, FakeLocalProvider())
        request = prepare_llm_request(corpus, cfg)
        validate_llm_response(response, request)
        for change in ('stale', 'label', 'external', 'missing'):
            bad = copy.deepcopy(response)
            if change == 'stale': bad['request_sha256'] = 'stale'
            if change == 'label': bad['rows'][0]['label'] = 'unknown'
            if change == 'external': bad['provider']['execution'] = 'external'
            if change == 'missing': bad['rows'].pop()
            with self.assertRaises(ContractError):
                validate_llm_response(bad, request)
        class External(FakeLocalProvider):
            def describe(self): return replace(super().describe(), execution='external')
            def classify(self, request): raise AssertionError('external invoked')
        with self.assertRaises(PermissionError):
            run_local_llm(corpus, cfg, External())

    def test_common_cohort_and_abstentions(self):
        corpus = fixture()
        cfg = config(corpus)
        response = run_local_llm(corpus, cfg, FakeLocalProvider())
        response['rows'][0].update(status='abstained', label=None)
        def fake_run(corpus, source, config):
            return {'report':{'classification':{'test_predictions':[
                {'record_id':rid,'label':label} for rid,label in zip(config['options']['test_ids'], ['a','b'])]}}}
        neural = {'estimator_id':'mlp','parameter_grid':{'alpha':[0.001]}}
        with patch('nlp_lab.method_comparison.run_modeling_workbench', side_effect=fake_run), \
             patch('nlp_lab.method_comparison._owner_metrics', return_value={'accuracy':1.0}):
            with self.assertRaises(ContractError):
                compare_methods(corpus, cfg, neural, llm_response=response)
            report = compare_methods(corpus, cfg, neural, llm_response=response, unavailable='exclude')
        self.assertEqual(report['evaluated_ids'], cfg['options']['test_ids'][1:])
        self.assertEqual(len(report['excluded']), 1)
        self.assertEqual(set(report['metrics']), {'conventional','neural','llm'})

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_real_neural_and_conventional(self):
        from threadpoolctl import threadpool_limits
        corpus = fixture()
        with create_server(corpus=corpus) as server, threadpool_limits(limits=1):
            request = {'corpus_sha256':corpus.corpus_sha256, 'config':config(corpus),
                'neural':{'estimator_id':'mlp','parameter_grid':{'max_iter':[50]}},
                'example_ids':[], 'llm_response':None,'unavailable':'error'}
            report = handle_experiment(server, '/api/experiments/compare-methods', request)
        self.assertEqual(report['llm_status'], 'not_supplied')
        self.assertEqual(set(report['metrics']), {'conventional','neural'})
        self.assertEqual(len(report['evaluated_ids']), 2)


if __name__ == '__main__':
    unittest.main()
