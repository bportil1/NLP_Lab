"""Loopback native shell; matrix selection previews are read-only and stateless."""
from __future__ import annotations

from collections import Counter
from threading import RLock
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from urllib.parse import urlsplit

from . import __version__
from .workflow_rail import workflow_projection
from .reference_routes import ROUTES as REFERENCE_ROUTES, handle_reference
from .experiment_routes import ROUTES as EXPERIMENT_ROUTES, handle_experiment
from .modeling_routes import ROUTES as MODELING_ROUTES, handle_modeling
from .procedural_routes import ROUTES as PROCEDURAL_ROUTES, handle_procedural
from .runtime import policy_status, shared_ui_compatible
from .contracts import ContractError
from .ingestion import _strict_json
from .matrix_selection import MatrixTextWorkspace
from .corpus_workspace import open_corpus_workspace
from .profiling import profile_corpus, inspect_records
from .corpus_export import build_corpus_export
from .corpus import TextCorpus
from .contracts import NativeTextRef, TextCellRef, TextSelection
from .linguistic_providers import analyze_linguistic_corpus
from .linguistic_graph import project_linguistic_graph
from .linguistic_review import build_linguistic_review
from .pos_tagging import LocalRulePOSTagger, POS_CAPABILITY
from .dependency_parsing import LocalRuleDependencyParser, DEPENDENCY_CAPABILITY
from .phrase_structures import LocalRulePhraseExtractor, PHRASE_CAPABILITY
from .named_entities import LocalRuleNERProvider, NER_CAPABILITY
from .context_expressions import LocalContextExpressionProvider, CONTEXT_CAPABILITY

from .workbench_catalog import WORKBENCHES
from .computation_config import ComputationConfig, parse_computation_config
from .scientific_context import parse_scientific_context, context_status
SHARED_ASSETS = ('lab_workflow_rail.mjs', 'lab_workflow_rail.css', 'interactive_graph_view.mjs', 'interactive_graph_view.css', 'table_component.mjs',
                 'table_view.mjs', 'table_exports.mjs', 'table.css', 'matrix_inspector.mjs', 'matrix.css')
OWN_ASSETS = ('index.html', 'app.mjs', 'app.css', 'linguistic_review.mjs', 'procedural_workbench.mjs', 'modeling_workbench.mjs', 'experiment_workbench.mjs', 'reference_workbench.mjs', 'workflow_rail.mjs')
MIME = {'.html': 'text/html; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
        '.css': 'text/css; charset=utf-8'}


def shared_readiness() -> dict:
    """Inspect explicit local assets; never acquire, install or substitute them."""
    try:
        import pah_shared
        version = pah_shared.__version__
        missing = []
        for name in SHARED_ASSETS:
            try:
                if not pah_shared.static_asset(name).is_file():
                    missing.append(name)
            except (ValueError, OSError, AttributeError):
                missing.append(name)
        compatible = shared_ui_compatible(version)
        return {'ready': compatible and not missing, 'version': version, 'missing': missing,
                'message': ('Shared assets available' if compatible and not missing else
                            'Install the local PAH_Shared checkout with LCF-01 (0.4.2) or a compatible successor.')}
    except (ImportError, AttributeError) as exc:
        return {'ready': False, 'version': None, 'missing': list(SHARED_ASSETS),
                'message': f'PAH_Shared unavailable: {exc}. Install the compatible local checkout explicitly.'}


def shell_state(matrix_workspace=None, corpus_view=None, computation_config=None) -> dict:
    config = parse_computation_config(computation_config)
    workbenches = config.workbenches()
    return {'application': 'NLP_Lab', 'version': __version__, 'shared': shared_readiness(),
            'computation': config.to_dict(), 'computation_sha256': config.sha256,
            'active_dataset': None, 'matrix_open': matrix_workspace is not None,
            'analysis_ready': False, 'policy': policy_status(),
            'workflow': workflow_projection(workbenches,
                corpus_sha256=corpus_view.corpus.corpus_sha256 if corpus_view else None,
                matrix_open=matrix_workspace is not None),
            'workbenches': [{'id': key, 'label': label, 'description': description,
                             'sprint': sprint, 'status': 'Available' if key in ('corpus', 'linguistic', 'procedural', 'modeling', 'experiments') else 'Planned'}
                            for key, label, description, sprint in workbenches]}


_LOCAL_LINGUISTIC_PROVIDERS = {
    'pos': (LocalRulePOSTagger, POS_CAPABILITY),
    'dependency': (LocalRuleDependencyParser, DEPENDENCY_CAPABILITY),
    'phrase': (LocalRulePhraseExtractor, PHRASE_CAPABILITY),
    'entities': (LocalRuleNERProvider, NER_CAPABILITY),
    'context': (LocalContextExpressionProvider, CONTEXT_CAPABILITY),
}


def linguistic_graph_for_record(corpus: TextCorpus, *, record_id: str, analysis: str) -> dict:
    """Explicit single-record local analysis; no automatic jobs or model lookup."""
    if not isinstance(corpus, TextCorpus) or not isinstance(analysis, str) or analysis not in _LOCAL_LINGUISTIC_PROVIDERS:
        raise ContractError('Unknown local linguistic analysis')
    matches = [record for record in corpus.records if record.record_id == record_id]
    if len(matches) != 1:
        raise ContractError('Requested record is outside the selected corpus')
    record = matches[0]
    if isinstance(record.reference, TextCellRef):
        ref = record.reference
        selection = TextSelection(ref.binding, (ref.column_id,), (ref.row_id,))
    elif isinstance(record.reference, NativeTextRef):
        selection = None
    else:
        raise ContractError('Unsupported text source identity')
    isolated = TextCorpus.create(corpus.corpus_id, (record,), selection=selection)
    provider_type, capability = _LOCAL_LINGUISTIC_PROVIDERS[analysis]
    result = analyze_linguistic_corpus(isolated, provider_type(), capability=capability)
    projection = project_linguistic_graph(isolated, result, record_id)
    projection['view_corpus_sha256'] = corpus.corpus_sha256
    projection['source_original_text'] = record.original_text
    projection['analysis_kind'] = analysis
    # The wrapper checksum binds selection/view identity as well as the graph.
    from .contracts import _json_digest
    projection['projection_sha256'] = _json_digest({k: v for k, v in projection.items() if k != 'projection_sha256'})
    return projection


class ShellHandler(BaseHTTPRequestHandler):
    def _respond(self, status: int, mime: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

    def _json(self, status, value):
        self._respond(status, 'application/json; charset=utf-8', json.dumps(value).encode('utf-8'))

    def _get(self):
        # Reject DNS-rebinding hostnames, cross-origin embedding and arbitrary paths.
        port = self.server.server_port
        if self.headers.get('Host') not in {f'127.0.0.1:{port}', f'localhost:{port}'}:
            self._json(403, {'error': 'Local host required'})
            return
        if self.server.instance_scope and self.path.startswith('/api/') and self.headers.get('Sec-Fetch-Site') in ('cross-site', 'same-site'):
            self._json(403, {'error': 'Same-origin instance request required'})
            return
        path = urlsplit(self.path).path
        if path == '/api/manifest':
            from .pah_integration import module_manifest
            self._json(200, module_manifest())
            return
        if path == '/api/instance':
            scope = self.server.instance_scope
            self._json(200, scope.public() if scope else None)
            return
        if path == '/api/scientific-context':
            with self.server.corpus_lock:
                status = context_status(self.server.scientific_context, self.server.corpus_view)
            self._json(200, status)
            return
        if path == '/api/computation/config':
            config = self.server.computation_config
            self._json(200, {'config':config.to_dict(), 'sha256':config.sha256})
            return
        if path == '/api/workflow/rail':
            with self.server.corpus_lock:
                view = self.server.corpus_view
                projection = workflow_projection(self.server.computation_config.workbenches(),
                    corpus_sha256=view.corpus.corpus_sha256 if view else None,
                    matrix_open=self.server.matrix_workspace is not None)
            self._json(200, projection)
            return
        if path == '/api/shell':
            with self.server.corpus_lock:
                view = self.server.corpus_view
            state = shell_state(self.server.matrix_workspace, view, self.server.computation_config)
            scope = self.server.instance_scope
            state['instance'] = scope.public() if scope else None
            state['instance_token'] = scope.request_token if scope else None
            self._json(200, state)
            return
        if path in ('/api/corpus/profile', '/api/corpus/records', '/api/corpus/export'):
            with self.server.corpus_lock:
                view = self.server.corpus_view
                if view is None:
                    self._json(404, {'error': 'No corpus opened; supply --native-file or select matrix text columns'})
                    return
                try:
                    if path == '/api/corpus/profile':
                        self._json(200, profile_corpus(view.corpus, metadata=view.metadata))
                    elif path == '/api/corpus/records':
                        from urllib.parse import parse_qs
                        params = parse_qs(urlsplit(self.path).query)
                        offset = int(params.get('offset', ['0'])[0]); page_size = int(params.get('page_size', ['25'])[0])
                        if page_size > 500:
                            raise ContractError('Choose a page size up to 500 for the browser; the corpus has no size ceiling')
                        self._json(200, inspect_records(view.corpus, offset=offset, page_size=page_size,
                                                       include_text=True, metadata=view.metadata))
                    else:
                        from urllib.parse import parse_qs
                        fmt = parse_qs(urlsplit(self.path).query).get('format', ['json'])[0]
                        export = build_corpus_export(view, format=fmt)
                        self._json(200, {'filename': export.filename, 'data_utf8': export.data.decode('utf-8'),
                                         'manifest': json.loads(export.manifest_json)})
                except (ValueError, ContractError) as exc:
                    self._json(400, {'error': str(exc)})
            return
        if path == '/api/matrix/profile':
            workspace = self.server.matrix_workspace
            if workspace is None:
                self._json(404, {'error': 'No explicit matrix export opened'})
            else:
                self._json(200, {'profile': workspace.profile(),
                                 'binding': asdict(workspace.available.binding)})
            return
        if path == '/health':
            shared = shared_readiness()
            self._json(200 if shared['ready'] else 503,
                       {'shell_ready': shared['ready'], 'analysis_ready': False, 'shared': shared,
                        'policy': policy_status()})
            return
        if path == '/':
            name = 'index.html'
        elif path.startswith('/static/') and path[len('/static/'):] in OWN_ASSETS:
            name = path[len('/static/'):]
        elif path.startswith('/shared/') and path[len('/shared/'):] in SHARED_ASSETS:
            name = path[len('/shared/'):]
            try:
                from pah_shared import static_asset
                data = static_asset(name).read_bytes()
            except (ImportError, ValueError, OSError, AttributeError):
                self._json(503, {'error': 'Required local Shared asset unavailable', 'asset': name})
                return
            self._respond(200, MIME['.' + name.rsplit('.', 1)[1]], data)
            return
        else:
            self._json(404, {'error': 'Unknown route'})
            return
        data = files('nlp_lab').joinpath('static', name).read_bytes()
        self._respond(200, MIME['.' + name.rsplit('.', 1)[1]], data)

    def do_POST(self):
        # Only a stateless, read-only selection operation is implemented.
        if self.path not in ('/api/matrix/selection', '/api/corpus/project', '/api/linguistic/graph', '/api/linguistic/review') and self.path not in PROCEDURAL_ROUTES and self.path not in MODELING_ROUTES and self.path not in EXPERIMENT_ROUTES and self.path not in REFERENCE_ROUTES:
            self.send_error(501, 'Unsupported method')
            return
        port = self.server.server_port
        host = self.headers.get('Host')
        if (host not in {f'127.0.0.1:{port}', f'localhost:{port}'}
                or self.headers.get('Origin') != f'http://{host}'):
            self._json(403, {'error': 'Same-origin local request required'})
            return
        scope = self.server.instance_scope
        if scope and not scope.accepts(self.headers.get('X-NLP-Instance-Token')):
            self._json(403, {'error': 'Instance token missing or belongs to another instance; reload this workspace'})
            return
        workspace = self.server.matrix_workspace
        if self.path == '/api/matrix/selection' and workspace is None:
            self._json(404, {'error': 'No explicit matrix export opened'})
            return
        length = self.headers.get('Content-Length', '')
        if (self.headers.get_content_type() != 'application/json'
                or self.headers.get('Transfer-Encoding') is not None
                or not length.isascii() or not length.isdigit()):
            self._json(400, {'error': 'Expected a length-delimited JSON proposal'})
            return
        try:
            body = self.rfile.read(int(length))
            if len(body) != int(length):
                raise ContractError('Incomplete request body')
            proposal = _strict_json(body.decode('utf-8'))
            if self.path in REFERENCE_ROUTES:
                self._json(200, handle_reference(self.server, self.path, proposal))
                return
            if self.path in EXPERIMENT_ROUTES:
                self._json(200, handle_experiment(self.server, self.path, proposal))
                return
            if self.path in MODELING_ROUTES:
                self._json(200, handle_modeling(self.server, self.path, proposal))
                return
            if self.path in PROCEDURAL_ROUTES:
                self._json(200, handle_procedural(self.server, self.path, proposal))
                return
            if self.path == '/api/linguistic/review':
                if (not isinstance(proposal, dict) or set(proposal) !=
                        {'corpus_sha256', 'record_id', 'analysis', 'projection_sha256', 'decisions'}):
                    raise ContractError('Expected source revision, record, analysis, projection and decisions')
                with self.server.corpus_lock:
                    view = self.server.corpus_view
                    if view is None or proposal['corpus_sha256'] != view.corpus.corpus_sha256:
                        raise ContractError('Selected corpus is missing or its revision changed')
                    source = view.corpus
                # Rebuild trusted candidates: the browser cannot inject text,
                # annotations, paths, model identities or review source data.
                projection = linguistic_graph_for_record(
                    source, record_id=proposal['record_id'], analysis=proposal['analysis'])
                if projection['projection_sha256'] != proposal['projection_sha256']:
                    raise ContractError('Linguistic candidates or selected graph revision changed')
                artifact = build_linguistic_review(source, projection, proposal['decisions'])
                with self.server.corpus_lock:
                    if self.server.corpus_view is not view:
                        raise ContractError('Corpus selection changed during review; retry')
                self._json(200, artifact)
                return
            if self.path == '/api/linguistic/graph':
                if (not isinstance(proposal, dict) or set(proposal) !=
                        {'corpus_sha256', 'record_id', 'analysis'}):
                    raise ContractError('Expected revision, record ID, and analysis type')
                with self.server.corpus_lock:
                    view = self.server.corpus_view
                    if view is None or proposal['corpus_sha256'] != view.corpus.corpus_sha256:
                        raise ContractError('Selected corpus is missing or its revision changed')
                    source = view.corpus
                # CPU work runs outside the corpus lock; no blocking of corpus UI.
                graph = linguistic_graph_for_record(
                    source, record_id=proposal['record_id'], analysis=proposal['analysis'])
                with self.server.corpus_lock:
                    if self.server.corpus_view is not view:
                        raise ContractError('Corpus selection changed during analysis; retry')
                self._json(200, graph)
                return
            if self.path == '/api/corpus/project':
                if not isinstance(proposal, dict) or set(proposal) != {'source_sha256', 'contains'} or not isinstance(proposal['contains'], str):
                    raise ContractError('Expected original corpus SHA-256 and literal substring')
                with self.server.corpus_lock:
                    original = self.server.corpus_workspace
                    if original is None or proposal['source_sha256'] != original.corpus.corpus_sha256:
                        raise ContractError('Original corpus missing or revision changed')
                    full = original.full_view()
                    view = (full if not proposal['contains'] else
                            full.filter_matrix_rows(full.corpus.selection.column_ids[0], contains=proposal['contains'])
                            if full.corpus.selection is not None else full.filter_records(contains=proposal['contains']))
                    self.server.corpus_view = view
                    self._json(200, {'record_count': len(view.corpus.records), 'corpus_sha256': view.corpus.corpus_sha256})
                return
            # The browser can submit only a layout for the already opened
            # source. No paths, raw rows, arbitrary corpus ID or owner data.
            corpus = workspace.materialize(proposal, corpus_id='matrix-selection')
            with self.server.corpus_lock:
                self.server.corpus_workspace = open_corpus_workspace(corpus)
                self.server.corpus_view = self.server.corpus_workspace.full_view()
            states = Counter(record.status.value for record in corpus.records)
            self._json(200, {'selection_sha256': corpus.selection.selection_sha256,
                             'corpus_sha256': corpus.corpus_sha256,
                             'column_ids': list(corpus.selection.column_ids),
                             'row_count': len(corpus.selection.row_ids),
                             'record_count': len(corpus.records),
                             'states': dict(states)})
        except (ValueError, OverflowError) as exc:
            self._json(400, {'error': str(exc) if isinstance(exc, ContractError)
                             else 'Invalid JSON proposal'})

    do_GET = _get
    do_HEAD = _get


def create_server(port: int = 0, *, matrix_workspace: MatrixTextWorkspace | None = None, corpus: TextCorpus | None = None, ml_transfer=None, computation_config=None, scientific_context=None, instance_scope=None) -> ThreadingHTTPServer:
    """Explicitly create a local server. Importing the package starts nothing."""
    if matrix_workspace is not None and not isinstance(matrix_workspace, MatrixTextWorkspace):
        raise TypeError('An explicitly opened MatrixTextWorkspace is required')
    config = parse_computation_config(computation_config)
    science = parse_scientific_context(scientific_context)
    server = ThreadingHTTPServer(('127.0.0.1', port), ShellHandler)
    if corpus is not None and not isinstance(corpus, TextCorpus):
        raise TypeError('An explicit canonical TextCorpus is required')
    server.instance_scope = instance_scope
    server.computation_config = config
    server.scientific_context = science
    server.ml_transfer = ml_transfer
    server.procedural_session = None
    server.matrix_workspace = matrix_workspace
    server.corpus_lock = RLock()
    server.corpus_workspace = open_corpus_workspace(corpus) if corpus is not None else None
    server.corpus_view = server.corpus_workspace.full_view() if server.corpus_workspace else None
    return server
