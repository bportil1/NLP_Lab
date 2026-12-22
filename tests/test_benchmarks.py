import copy
import importlib.util
import unittest

from nlp_lab.benchmarks import (BenchmarkOptions, parse_benchmark_options, run_benchmarks,
                                 validate_benchmark_report, _isolated)
from nlp_lab.contracts import ContractError
from nlp_lab.experiment_routes import handle_experiment
from nlp_lab.web import create_server
from test_modeling_workbench import fixture, config


def case(name='normalize', task='normalize', config=None):
    return {'name':name,'task':task,'config':{} if config is None else config}


class BenchmarkTests(unittest.TestCase):
    def test_options_and_cases_validate_before_execution(self):
        for options in ({'repetitions':0}, {'warmups':-1}, {'threads':True}, {'timeout_seconds':float('nan')},
                        {'trace_python':1}, {'unknown':1}):
            with self.assertRaises(ContractError):
                parse_benchmark_options(options)
        with self.assertRaises(ContractError):
            run_benchmarks(fixture(), [case(), case()])
        with self.assertRaises(ContractError):
            run_benchmarks(fixture(), [case(task='unknown')])
        with self.assertRaises(ContractError):
            run_benchmarks(fixture(), [case(config={'unknown':True})])

    def test_isolated_samples_and_integrity(self):
        corpus = fixture()
        opts = BenchmarkOptions(warmups=1, repetitions=2, timeout_seconds=30, trace_python=True)
        report = run_benchmarks(corpus, [case(), case('normal2','normalize',{'case':'casefold'}),
                                        case('tokens','tokenize')], opts)
        self.assertEqual([r['status'] for r in report['results']], ['ok','ok','ok'])
        first = report['results'][0]
        self.assertEqual(len(first['samples']), 2)
        self.assertTrue(first['summary']['output_stable'])
        self.assertGreater(first['summary']['wall_median_seconds'], 0)
        self.assertIsNotNone(first['summary']['python_peak_bytes'])
        self.assertIsNone(report['results'][2]['speedup_vs_first'])
        validate_benchmark_report(report, corpus)
        altered = copy.deepcopy(report)
        altered['results'][0]['status'] = 'changed'
        with self.assertRaises(ContractError):
            validate_benchmark_report(altered, corpus)

    def test_timeout_and_worker_error(self):
        corpus = fixture()
        timeout = run_benchmarks(corpus, [case()], BenchmarkOptions(timeout_seconds=0.001))
        self.assertEqual(timeout['results'][0]['status'], 'timeout')
        error = _isolated(corpus, case(task='invalid'), BenchmarkOptions(timeout_seconds=30))
        self.assertEqual(error['status'], 'error')

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_classification_worker(self):
        corpus = fixture()
        report = run_benchmarks(corpus, [case('classifier','classification',config(corpus))],
                                BenchmarkOptions(warmups=0, repetitions=1, timeout_seconds=60, threads=1))
        result = report['results'][0]
        self.assertEqual(result['status'], 'ok', result.get('error'))
        self.assertEqual(result['thread_limit_applied'], 1)

    def test_route(self):
        corpus = fixture()
        with create_server(corpus=corpus) as server:
            request = {'corpus_sha256':corpus.corpus_sha256, 'cases':[case()],
                       'options':{'warmups':0,'repetitions':1,'timeout_seconds':30}}
            report = handle_experiment(server, '/api/experiments/benchmark', request)
            self.assertEqual(report['results'][0]['status'], 'ok')
            with self.assertRaises(ContractError):
                handle_experiment(server, '/api/experiments/benchmark', {**request,'corpus_sha256':'stale'})


if __name__ == '__main__':
    unittest.main()
