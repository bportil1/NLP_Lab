"""Independent loopback UI process for a generic PAH supervisor."""
import os

from .launch_sources import launch_native_server, parse_sources_json
from .computation_config import parse_config_json, ComputationConfig
from .scientific_context import parse_context_json
from .instance_scope import optional_identity


def configuration_from_environment(environment):
    instance = environment.get('PAH_MODULE_INSTANCE_ID', '').strip()
    runtime = environment.get('PAH_MODULE_RUNTIME_DIR', '').strip()
    try:
        port = int(environment.get('PAH_MODULE_PORT', ''))
    except (ValueError, TypeError) as exc:
        raise ValueError('PAH_MODULE_PORT must be an integer') from exc
    if not instance or not runtime or not 1 <= port <= 65535:
        raise ValueError('Instance ID, runtime directory and a port from 1 to 65535 are required')
    expected = environment.get('NLP_LAB_EXPECTED_INSTANCE_ID') or None
    if expected is not None and expected != instance:
        raise ValueError('Supervisor instance ID differs from requested NLP instance ID')
    workspace = optional_identity(environment.get('NLP_LAB_WORKSPACE_ID') or None, 'workspace ID')
    from pathlib import Path
    if not Path(runtime).expanduser().is_dir():
        raise ValueError('PAH_MODULE_RUNTIME_DIR must be an existing directory')
    return {'instance_id':instance, 'workspace_id':workspace, 'runtime_dir':runtime, 'port':port,
            'project_root':environment.get('NLP_LAB_PROJECT_ROOT') or None,
            'sources':parse_sources_json(environment['NLP_LAB_SOURCES']) if environment.get('NLP_LAB_SOURCES') else None,
            'scientific_context':(parse_context_json(environment['NLP_LAB_SCIENTIFIC_CONTEXT'])
                if environment.get('NLP_LAB_SCIENTIFIC_CONTEXT') else None),
            'computation_config':(parse_config_json(environment['NLP_LAB_COMPUTATION_CONFIG'])
                if 'NLP_LAB_COMPUTATION_CONFIG' in environment else ComputationConfig())}


def main():
    config = configuration_from_environment(os.environ)
    with launch_native_server(config['port'], sources=config['sources'],
            computation_config=config['computation_config'],
            scientific_context=config['scientific_context'], instance_id=config['instance_id'],
            workspace_id=config['workspace_id'], project_root=config['project_root']) as server:
        server.nlp_instance_id = config['instance_id']
        server.nlp_runtime_dir = config['runtime_dir']
        server.nlp_project_root = config['project_root']
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
