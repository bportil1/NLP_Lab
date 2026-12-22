"""NLP-09A: source-pinned, locally replayable experiment configurations.

Plans describe requests and environment metadata. They do not authenticate
sources or guarantee bitwise reproducibility across hardware and libraries.
"""
from dataclasses import asdict
from hashlib import sha256
from importlib import metadata
from importlib.resources import files
import json
import platform
import re

from . import __version__
from .contracts import ContractError, _id, _json, _json_digest
from .modeling_workbench import validate_modeling_configuration, run_modeling_workbench

SCHEMA = 'nlp-lab.experiment-plan@1'
DEFAULT_PACKAGES = ('ml-lab', 'numpy', 'pandas', 'pah-shared', 'scikit-learn', 'scipy')
_PACKAGE = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*\Z')


def _source_fingerprint():
    entries = []
    def visit(directory, prefix=''):
        for item in sorted(directory.iterdir(), key=lambda p: p.name):
            name = prefix + item.name
            if item.is_dir() and item.name != '__pycache__':
                visit(item, name + '/')
            elif item.is_file() and item.name.endswith('.py'):
                entries.append([name, sha256(item.read_bytes()).hexdigest()])
    visit(files('nlp_lab'))
    return _json_digest(entries)


def runtime_snapshot(packages=DEFAULT_PACKAGES):
    """Inspect installed distribution metadata locally without importing providers."""
    if (not isinstance(packages, tuple) or any(type(p) is not str or not _PACKAGE.fullmatch(p)
            for p in packages) or len(set(packages)) != len(packages)):
        raise ContractError('Packages must be distinct lowercase distribution names')
    versions = {}
    for name in sorted(packages):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {'nlp_lab_version': __version__, 'nlp_lab_source_sha256': _source_fingerprint(),
            'python': platform.python_version(),
            'implementation': platform.python_implementation(), 'system': platform.system(),
            'machine': platform.machine(), 'packages': versions}


def _inputs(corpus, source, combined):
    return {'corpus_id': corpus.corpus_id, 'corpus_sha256': corpus.corpus_sha256,
            'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
            'matrix_binding': asdict(source.binding) if combined else None}


def prepare_experiment(corpus, source, *, experiment_id, config, description='',
                       packages=DEFAULT_PACKAGES):
    """Validate and detach a modeling configuration without executing a model."""
    _id(experiment_id, 'experiment ID')
    if type(description) is not str:
        raise ContractError('Description must be text')
    config = json.loads(_json(config))
    validate_modeling_configuration(corpus, source, config)
    combined = config['predictors'] is not None
    body = {'schema': SCHEMA, 'experiment_id': experiment_id, 'description': description,
            'adapter': 'modeling-workbench@1', 'inputs': _inputs(corpus, source, combined),
            'config': config, 'config_sha256': _json_digest(config),
            'runtime': runtime_snapshot(packages)}
    return {**body, 'plan_sha256': _json_digest(body)}


def validate_experiment(plan, corpus, source=None, *, strict_runtime=True):
    """Check plan integrity, input identity and optionally exact runtime metadata."""
    fields = {'schema', 'experiment_id', 'description', 'adapter', 'inputs', 'config',
              'config_sha256', 'runtime', 'plan_sha256'}
    if type(strict_runtime) is not bool or not isinstance(plan, dict) or set(plan) != fields:
        raise ContractError('Invalid experiment plan')
    if (plan['schema'] != SCHEMA or plan['adapter'] != 'modeling-workbench@1'
            or plan['plan_sha256'] != _json_digest({k: v for k, v in plan.items() if k != 'plan_sha256'})
            or plan['config_sha256'] != _json_digest(plan['config'])):
        raise ContractError('Experiment plan checksum or schema mismatch')
    _id(plan['experiment_id'], 'experiment ID')
    if type(plan['description']) is not str:
        raise ContractError('Invalid experiment description')
    validate_modeling_configuration(corpus, source, plan['config'])
    if plan['inputs'] != _inputs(corpus, source, plan['config']['predictors'] is not None):
        raise ContractError('Experiment source revision changed')
    runtime = plan['runtime']
    if not isinstance(runtime, dict) or not isinstance(runtime.get('packages'), dict):
        raise ContractError('Invalid runtime snapshot')
    current = runtime_snapshot(tuple(runtime['packages']))
    matches = runtime == current
    if strict_runtime and not matches:
        raise ContractError('Local runtime differs from the experiment plan')
    return {'runtime_matches': matches, 'current_runtime': current, 'plan_sha256': plan['plan_sha256']}


def run_experiment(plan, corpus, source=None, *, strict_runtime=True):
    """Replay a validated plan locally. No files or datasets are registered."""
    check = validate_experiment(plan, corpus, source, strict_runtime=strict_runtime)
    result = run_modeling_workbench(corpus, source, plan['config'])
    body = {'schema': 'nlp-lab.experiment-run@1', 'experiment_id': plan['experiment_id'],
            'plan_sha256': plan['plan_sha256'], 'runtime_check': check, 'result': result}
    return {**body, 'result_sha256': _json_digest(body)}
