"""Loopback experiment planning and replay routes."""
from .contracts import ContractError
from .experiments import prepare_experiment, validate_experiment, run_experiment
from .comparative_experiments import run_comparative_experiment

ROUTES = frozenset(('/api/experiments/prepare', '/api/experiments/validate', '/api/experiments/run', '/api/experiments/compare'))


def handle_experiment(server, path, data):
    with server.corpus_lock:
        view, source = server.corpus_view, server.ml_transfer
    if view is None or not isinstance(data, dict) or data.get('corpus_sha256') != view.corpus.corpus_sha256:
        raise ContractError('Corpus missing or revision changed')
    corpus = view.corpus
    if path == '/api/experiments/compare' and set(data) == {'corpus_sha256', 'config', 'variants'}:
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
