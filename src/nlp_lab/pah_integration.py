"""Thin PAH discovery and native UI adapter. Importing starts nothing.

The host owns supervision and workspace selection. NLP_Lab owns its UI and
scientific APIs. No host package, network access or directory scanning is needed.
"""
from collections.abc import Mapping
import json
import sys
from .computation_config import config_from_composition
from .scientific_context import parse_scientific_context
from .launch_sources import parse_launch_sources, sources_sha256
from .instance_scope import optional_identity
from threading import RLock, Thread

from . import __version__
from .contracts import ContractError

MODULE_ID = 'nlp_lab'

# Stable capability IDs describe native functionality. Optional integrations are
# declared separately and are never imported during discovery.
CAPABILITIES = (
    ('text_corpus', 'Data & Corpus', 'nlp_lab.corpus'),
    ('matrix_text_selection', 'Data & Corpus', 'nlp_lab.matrix_selection'),
    ('text_preprocessing', 'Preprocessing', 'nlp_lab.pipeline'),
    ('text_representation', 'Representation', 'nlp_lab.representations'),
    ('linguistic_analysis', 'Linguistic Analysis', 'nlp_lab.linguistic_providers'),
    ('procedural_analysis', 'Procedural Analysis', 'nlp_lab.procedural_workbench'),
    ('semantic_analysis', 'Semantic Analysis', 'nlp_lab.equivalence_evaluation'),
    ('text_classification', 'Modeling', 'nlp_lab.text_classification'),
    ('text_clustering', 'Modeling', 'nlp_lab.document_clustering'),
    ('structured_text_modeling', 'Modeling', 'nlp_lab.modeling_workbench'),
    ('experiment_evaluation', 'Experiments', 'nlp_lab.model_evaluation'),
    ('experiment_comparison', 'Experiments', 'nlp_lab.comparative_experiments'),
    ('resource_benchmarking', 'Experiments', 'nlp_lab.benchmarks'),
    ('experiment_archives', 'Experiments', 'nlp_lab.experiment_archive'),
)


def capability_descriptors():
    """Return detached, JSON-compatible declarations of native API ownership."""
    return [{'id':key, 'label':label, 'python_module':module, 'execution':'local',
             'ui_owner':MODULE_ID} for key,label,module in CAPABILITIES]


def module_manifest():
    """PAH entry point. Pure declaration; does not inspect or start a workspace."""
    return {
        'module_id':MODULE_ID, 'display_name':'NLP Lab', 'version':__version__,
        'description':'Local scientific text, procedural analysis and experiments.',
        'collections':['nlp_lab'],
        'capabilities':[key for key,_,_ in CAPABILITIES],
        'interfaces':['callable_api', 'standalone_ui', 'detachable_ui'],
        'metadata':{'ui_owner':MODULE_ID, 'local_first':True,
                    'capability_contract':'nlp-lab.capabilities@1',
                    'capability_descriptors':capability_descriptors(),
                    'optional_integrations':['pah_shared', 'ml_lab'],
                    'process_launch':True, 'embedded_ui':False,
                    'computation_config_contract':'nlp-lab.computation-config@1'},
    }


def _value(context, name, default=None):
    if isinstance(context, Mapping):
        return context.get(name, default)
    return getattr(context, name, default) if context is not None else default


def _json_sources(context):
    from .contracts import _json
    return _json(parse_launch_sources(_value(context, 'nlp_lab_sources')))


def _binding(context):
    host = _value(context, 'host', '127.0.0.1') or '127.0.0.1'
    if host not in ('127.0.0.1', 'localhost'):
        raise ContractError('NLP Lab UI binds to loopback only')
    ports = _value(context, 'ports', {})
    if ports is None:
        ports = {}
    if not isinstance(ports, Mapping):
        raise ContractError('ports must be a mapping')
    port = ports.get(MODULE_ID, 0)
    if type(port) is not int or not 0 <= port <= 65535:
        raise ContractError('NLP Lab port must be an integer from 0 through 65535')
    # Project identity scopes the adapter. No implicit filesystem access.
    project = _value(context, 'project_root')
    return (port, str(project) if project is not None else None,
            config_from_composition(_value(context, 'computation_lab')),
            parse_scientific_context(_value(context, 'scientific_context')),
            _json_sources(context),
            optional_identity(_value(context, 'instance_id'), 'instance ID'),
            optional_identity(_value(context, 'workspace_id'), 'workspace ID'))


class NLPLabRuntimeAdapter:
    """One independently owned native UI per adapter instance."""
    module_id = MODULE_ID

    def __init__(self):
        self._lock = RLock()
        self._server = self._thread = self._binding = self._url = None

    def _running(self):
        return self._thread is not None and self._thread.is_alive()

    def status(self, *, context=None):
        from .web import shared_readiness
        binding = _binding(context)
        shared = shared_readiness()
        with self._lock:
            running = self._running() and self._binding == binding
            other = self._running() and not running
            return {'module_id':MODULE_ID, 'available':True, 'launchable':shared['ready'] and not other,
                    'running':running, 'url':self._url if running else None,
                    'presentation':'module_ui',
                    'message':('Adapter is bound to another context; shut it down before reuse.'
                               if other else None if shared['ready'] else shared['message']),
                    'metadata':{'project_root':binding[1], 'shared':shared,
                                'computation_sha256':binding[2].sha256,
                                'scientific_context_sha256':binding[3].sha256 if binding[3] else None,
                                'sources_sha256':sources_sha256(json.loads(binding[4])),
                                'instance_id':binding[5], 'workspace_id':binding[6],
                                'active_scope':self._server.instance_scope.public() if running else None}}

    def process_launch_spec(self, *, context=None):
        """The supervisor supplies PAH_MODULE_* variables to the child."""
        _, project, config, science, sources, instance_id, workspace_id = _binding(context)
        return {'command':[sys.executable, '-m', 'nlp_lab.process_ui'],
                'env':{'NLP_LAB_PROJECT_ROOT':project or '',
                       'NLP_LAB_SOURCES':sources if sources != 'null' else '',
                       'NLP_LAB_EXPECTED_INSTANCE_ID':instance_id or '',
                       'NLP_LAB_WORKSPACE_ID':workspace_id or '',
                       'NLP_LAB_COMPUTATION_CONFIG':json.dumps(config.to_dict(), sort_keys=True),
                       'NLP_LAB_SCIENTIFIC_CONTEXT':json.dumps(science.to_dict(), sort_keys=True) if science else ''},
                'requested_port':0, 'ui_path':'/'}

    def launch(self, *, context=None, detached=False):
        from .web import shared_readiness
        from .launch_sources import launch_native_server
        binding = _binding(context)
        with self._lock:
            if self._running() and self._binding != binding:
                raise ContractError('Adapter already serves another context')
            if not self._running():
                readiness = shared_readiness()
                if not readiness['ready']:
                    raise RuntimeError(readiness['message'])
                server = launch_native_server(binding[0], computation_config=binding[2],
                    scientific_context=binding[3], sources=json.loads(binding[4]),
                    instance_id=binding[5], workspace_id=binding[6], project_root=binding[1])
                server.nlp_project_root = binding[1]
                thread = Thread(target=server.serve_forever, name='nlp-lab-ui', daemon=True)
                try:
                    thread.start()
                except BaseException:
                    server.server_close()
                    raise
                self._server, self._thread, self._binding = server, thread, binding
                self._url = f'http://127.0.0.1:{server.server_port}/'
            return {'module_id':MODULE_ID, 'launched':True, 'presentation':'module_ui',
                    'surface':MODULE_ID, 'url':self._url,
                    'metadata':{'detached':bool(detached), **self._server.instance_scope.public()}}

    def artifacts(self, *, context=None):
        # Archives are explicit exports; no workspace discovery is implemented yet.
        return ()

    def shutdown(self, *, context=None):
        with self._lock:
            if context is not None and self._binding is not None and _binding(context) != self._binding:
                raise ContractError('Cannot shut down an instance belonging to another context')
            server, thread = self._server, self._thread
            self._server = self._thread = self._binding = self._url = None
            if server is not None:
                if thread is not None and thread.is_alive():
                    server.shutdown()
                server.server_close()
            if thread is not None:
                thread.join(timeout=2)


def runtime_adapter():
    return NLPLabRuntimeAdapter()
