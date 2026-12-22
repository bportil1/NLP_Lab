"""Loopback experiment planning and replay routes."""
from .contracts import ContractError
from .experiment_archive import build_bundle, validate_bundle, compare_bundle
from .benchmarks import parse_benchmark_options, run_benchmarks
from .experiments import prepare_experiment, validate_experiment, run_experiment
from .comparative_experiments import run_comparative_experiment
from .method_comparison import prepare_llm_request, compare_methods
from .split_audit import (audit_splits, parse_split_policy, propose_grouped_splits, run_guarded_modeling, run_audited_folds)

ROUTES = frozenset(('/api/experiments/prepare', '/api/experiments/validate', '/api/experiments/run', '/api/experiments/compare', '/api/experiments/llm-request', '/api/experiments/compare-methods', '/api/experiments/audit-split',
                    '/api/experiments/propose-split', '/api/experiments/run-guarded', '/api/experiments/run-folds', '/api/experiments/benchmark', '/api/experiments/archive-build', '/api/experiments/archive-validate', '/api/experiments/archive-compare'))


def handle_experiment(server, path, data):
    # Archive inspection is independent of the currently open corpus.
    if path == '/api/experiments/archive-validate' and isinstance(data, dict) and set(data) == {'bundle'}:
        return validate_bundle(data['bundle'])
    if path == '/api/experiments/archive-build' and isinstance(data, dict) and set(data) == {'artifacts'}:
        return build_bundle(data['artifacts'])
    if path == '/api/experiments/archive-compare' and isinstance(data, dict) and set(data) == {'bundle', 'baseline', 'directions'}:
        return compare_bundle(data['bundle'], baseline=data['baseline'], directions=data['directions'])
    with server.corpus_lock:
        view, source = server.corpus_view, server.ml_transfer
    if view is None or not isinstance(data, dict) or data.get('corpus_sha256') != view.corpus.corpus_sha256:
        raise ContractError('Corpus missing or revision changed')
    corpus = view.corpus
    if path == '/api/experiments/benchmark' and set(data) == {'corpus_sha256', 'cases', 'options'}:
        result = run_benchmarks(corpus, data['cases'], parse_benchmark_options(data['options']))
    elif path == '/api/experiments/audit-split' and set(data) == {
            'corpus_sha256', 'splits', 'policy', 'groups', 'timestamps'}:
        result = audit_splits(corpus, data['splits'], parse_split_policy(data['policy']),
                              groups=data['groups'], timestamps=data['timestamps'])
    elif path == '/api/experiments/propose-split' and set(data) == {
            'corpus_sha256', 'policy', 'groups', 'train_fraction', 'validation_fraction', 'seed'}:
        result = propose_grouped_splits(corpus, policy=parse_split_policy(data['policy']), groups=data['groups'],
            train_fraction=data['train_fraction'], validation_fraction=data['validation_fraction'], seed=data['seed'])
    elif path == '/api/experiments/run-folds' and set(data) == {'corpus_sha256', 'config', 'audit', 'folds'}:
        result = run_audited_folds(corpus, data['config'], data['audit'], data['folds'])
    elif path == '/api/experiments/run-guarded' and set(data) == {'corpus_sha256', 'config', 'audit'}:
        result = run_guarded_modeling(corpus, source, data['config'], data['audit'])
    elif path == '/api/experiments/llm-request' and set(data) == {'corpus_sha256', 'config', 'example_ids'}:
        result = prepare_llm_request(corpus, data['config'], example_ids=data['example_ids'])
    elif path == '/api/experiments/compare-methods' and set(data) == {
            'corpus_sha256', 'config', 'neural', 'example_ids', 'llm_response', 'unavailable'}:
        result = compare_methods(corpus, data['config'], data['neural'], llm_response=data['llm_response'],
                                 example_ids=data['example_ids'], unavailable=data['unavailable'])
    elif path == '/api/experiments/compare' and set(data) == {'corpus_sha256', 'config', 'variants'}:
        result = run_comparative_experiment(corpus, data['config'], data['variants'])
    elif path == '/api/experiments/prepare' and set(data) == {'corpus_sha256', 'experiment_id', 'description', 'config'}:
        result = prepare_experiment(corpus, source, experiment_id=data['experiment_id'],
                                    description=data['description'], config=data['config'])
    elif (path in ('/api/experiments/validate', '/api/experiments/run')
          and set(data) == {'corpus_sha256', 'plan', 'strict_runtime'}):
        fn = validate_experiment if path.endswith('/validate') else run_experiment
        result = fn(data['plan'], corpus, source, strict_runtime=data['strict_runtime'])
    else:
        raise ContractError('Invalid experiment request')
    with server.corpus_lock:
        if server.corpus_view is not view or server.ml_transfer is not source:
            raise ContractError('Corpus or matrix source changed during experiment')
    return result
