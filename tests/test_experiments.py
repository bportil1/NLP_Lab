import copy
import importlib.util
import unittest
from unittest.mock import patch

from nlp_lab.contracts import ContractError, NativeTextRef, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.experiments import prepare_experiment, validate_experiment, run_experiment, runtime_snapshot
from nlp_lab.experiment_routes import handle_experiment
from nlp_lab.web import create_server
from test_modeling_workbench import fixture, config


class ExperimentTests(unittest.TestCase):
    def test_plan_detached_preflight_and_source_pin(self):
        corpus = fixture()
        request = config(corpus)
        with patch('nlp_lab.experiments.run_modeling_workbench', side_effect=AssertionError('trained')):
            plan = prepare_experiment(corpus, None, experiment_id='trial', config=request, packages=())
            self.assertTrue(validate_experiment(plan, corpus)['runtime_matches'])
        request['options']['train_ids'].clear()
        self.assertTrue(plan['config']['options']['train_ids'])
        changed = list(corpus.records)
        changed[0] = TextRecord.from_text(changed[0].reference, 'changed source')
        with self.assertRaisesRegex(ContractError, 'source revision'):
            validate_experiment(plan, TextCorpus.create(corpus.corpus_id, changed))
        altered = copy.deepcopy(plan)
        altered['description'] = 'changed'
        with self.assertRaisesRegex(ContractError, 'checksum'):
            validate_experiment(altered, corpus)

    def test_runtime_drift_requires_explicit_override(self):
        corpus = fixture()
        plan = prepare_experiment(corpus, None, experiment_id='trial', config=config(corpus), packages=())
        plan['runtime']['python'] = 'different'
        plan['plan_sha256'] = _json_digest({k:v for k,v in plan.items() if k != 'plan_sha256'})
        with self.assertRaisesRegex(ContractError, 'runtime differs'):
            validate_experiment(plan, corpus)
        self.assertFalse(validate_experiment(plan, corpus, strict_runtime=False)['runtime_matches'])
        with self.assertRaises(ContractError):
            runtime_snapshot(('not/a/package',))

    def test_route_rejects_stale_source(self):
        corpus = fixture()
        with create_server(corpus=corpus) as server:
            with self.assertRaises(ContractError):
                handle_experiment(server, '/api/experiments/prepare', {
                    'corpus_sha256': 'stale', 'experiment_id': 'x', 'description': '', 'config': config(corpus)})
            plan = handle_experiment(server, '/api/experiments/prepare', {
                'corpus_sha256': corpus.corpus_sha256, 'experiment_id': 'x',
                'description': '', 'config': config(corpus)})
            check = handle_experiment(server, '/api/experiments/validate', {
                'corpus_sha256': corpus.corpus_sha256, 'plan': plan, 'strict_runtime': True})
            self.assertTrue(check['runtime_matches'])

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_local_replay(self):
        from threadpoolctl import threadpool_limits
        corpus = fixture()
        plan = prepare_experiment(corpus, None, experiment_id='trial', config=config(corpus), packages=())
        with threadpool_limits(limits=1):
            result = run_experiment(plan, corpus)
        self.assertEqual(result['plan_sha256'], plan['plan_sha256'])
        self.assertEqual(len(result['result']['report']['classification']['test_predictions']), 2)
