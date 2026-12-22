"""Same-origin native shell routes for explicit modeling runs."""
from .contracts import ContractError
from .ml_exchange import build_ml_exchange, import_ml_result
from .scientific_context import bind_scientific_artifact
from .modeling_workbench import modeling_catalog, modeling_summary, run_modeling_workbench

ROUTES = frozenset(('/api/modeling/catalog', '/api/modeling/run', '/api/modeling/ml-exchange', '/api/modeling/import-ml-result', '/api/modeling/bind-context'))


def handle_modeling(server, path, data):
    with server.corpus_lock:
        view = server.corpus_view
        source = server.ml_transfer
    if view is None or not isinstance(data, dict):
        raise ContractError('Open a corpus first')
    corpus = view.corpus
    if data.get('corpus_sha256') != corpus.corpus_sha256:
        raise ContractError('Corpus revision changed')
    if path == '/api/modeling/catalog' and set(data) == {'corpus_sha256', 'offset'}:
        result = modeling_catalog(corpus, source, offset=data['offset'])
    elif path == '/api/modeling/bind-context' and set(data) == {'corpus_sha256', 'artifact'}:
        result = bind_scientific_artifact(server.scientific_context, view, data['artifact'])
    elif path == '/api/modeling/ml-exchange' and set(data) == {'corpus_sha256', 'include_text'}:
        result = build_ml_exchange(corpus, include_text=data['include_text']).bundle()
    elif path == '/api/modeling/import-ml-result' and set(data) == {'corpus_sha256', 'result'}:
        result = import_ml_result(corpus, data['result'])
    elif path == '/api/modeling/run' and set(data) == {'corpus_sha256', 'config'}:
        bundle = run_modeling_workbench(corpus, source, data['config'])
        result = {'summary': modeling_summary(bundle), 'bundle': bundle}
    else:
        raise ContractError('Invalid modeling request')
    with server.corpus_lock:
        if server.corpus_view is not view or server.ml_transfer is not source:
            raise ContractError('Corpus or matrix source changed during modeling')
    return result
