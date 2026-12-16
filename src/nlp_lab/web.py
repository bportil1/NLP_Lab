"""Read-only, loopback-only native shell. No PAH process or analysis required."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from urllib.parse import urlsplit

from . import __version__
from .runtime import policy_status, shared_ui_compatible

# Domain configuration, not a reusable navigation implementation.
WORKBENCHES = (
    ('corpus', 'Data & Corpus', 'Import and inspect text, selected matrix columns and document collections.', 'NLP-01'),
    ('preprocessing', 'Preprocessing', 'Clean text, tokenize, segment irregular descriptions and review boundaries.', 'NLP-02'),
    ('representation', 'Representation', 'Text statistics, vocabulary, sparse vectors and embeddings.', 'NLP-03'),
    ('linguistic', 'Linguistic Analysis', 'Linguistic structure, entities and source-linked annotations.', 'NLP-04'),
    ('procedural', 'Procedural Analysis', 'Extract, normalize and review actions; analyze documented sequences.', 'NLP-07'),
    ('semantic', 'Semantic Analysis', 'Compare descriptions, actions and procedures; retrieve related text.', 'NLP-08'),
    ('modeling', 'Modeling', 'Topics, clustering, classification and associated dataset variables.', 'NLP-05 / NLP-06'),
    ('experiments', 'Experiments', 'Evaluate methods, reference annotations and reproducible pipelines.', 'NLP-09'),
)
SHARED_ASSETS = ('lab_workflow_rail.mjs', 'lab_workflow_rail.css', 'table_component.mjs',
                 'table_view.mjs', 'table_exports.mjs', 'table.css')
OWN_ASSETS = ('index.html', 'app.mjs', 'app.css')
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


def shell_state() -> dict:
    return {'application': 'NLP_Lab', 'version': __version__, 'shared': shared_readiness(),
            'active_dataset': None, 'analysis_ready': False, 'policy': policy_status(),
            'workbenches': [{'id': key, 'label': label, 'description': description,
                             'sprint': sprint, 'status': 'Planned'}
                            for key, label, description, sprint in WORKBENCHES]}


class ShellHandler(BaseHTTPRequestHandler):
    def _respond(self, status: int, mime: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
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
        path = urlsplit(self.path).path
        if path == '/api/shell':
            self._json(200, shell_state())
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

    do_GET = _get
    do_HEAD = _get


def create_server(port: int = 0) -> ThreadingHTTPServer:
    """Explicitly create a local server. Importing the package starts nothing."""
    return ThreadingHTTPServer(('127.0.0.1', port), ShellHandler)
