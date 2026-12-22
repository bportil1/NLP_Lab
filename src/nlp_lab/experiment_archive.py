"""Local, integrity-pinned experiment archives and descriptive comparisons."""
import io
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

from .contracts import ContractError, _digest, _id, _json, _json_digest

BUNDLE = 'nlp-lab.experiment-bundle@1'
COMPARISON = 'nlp-lab.archive-comparison@1'
KEYS = {
    'nlp-lab.experiment-plan@1': 'plan_sha256',
    'nlp-lab.experiment-run@1': 'result_sha256',
    'nlp-lab.modeling-workbench@1': 'result_sha256',
    'nlp-lab.comparative-experiment@1': 'result_sha256',
    'nlp-lab.method-comparison@1': 'result_sha256',
    'nlp-lab.guarded-modeling@1': 'result_sha256',
    'nlp-lab.audited-folds@1': 'result_sha256',
    'nlp-lab.resource-benchmark@1': 'result_sha256',
    'nlp-lab.model-evaluation@1': 'result_sha256',
}
DEFAULT_DIRECTIONS = {
    'accuracy':'higher', 'balanced_accuracy':'higher', 'f1':'higher',
    'micro_f1':'higher', 'macro_f1':'higher', 'precision':'higher', 'recall':'higher',
    'r2':'higher', 'mae':'lower', 'mse':'lower', 'rmse':'lower',
    'wall_median_seconds':'lower', 'cpu_median_seconds':'lower',
    'process_peak_rss_bytes':'lower', 'python_peak_bytes':'lower',
    'source_records_per_second':'higher',
}
DEFAULT_MAX_BYTES = 256 * 1024 * 1024


def _seal(body, key='result_sha256'):
    return {**body, key:_json_digest(body)}


def validate_artifact(value):
    if not isinstance(value, dict) or not isinstance(value.get('schema'), str):
        raise ContractError('Expected a supported experiment artifact')
    key = KEYS.get(value['schema'])
    if not key or value.get(key) != _json_digest({k:v for k,v in value.items() if k != key}):
        raise ContractError('Unsupported artifact schema or checksum mismatch')
    return value


def _parse(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ContractError('Duplicate JSON key')
            result[key] = value
        return result
    try:
        value = json.loads(data, object_pairs_hook=unique)
        _json(value)
        return value
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ContractError('Invalid archive JSON') from exc


def build_bundle(artifacts):
    if not isinstance(artifacts, dict) or not artifacts:
        raise ContractError('Provide named artifacts')
    entries = []
    detached = {}
    for name in artifacts:
        _id(name, 'artifact name')
    for name in sorted(artifacts):
        value = validate_artifact(artifacts[name])
        detached[name] = json.loads(_json(value))
        entries.append({'id':name, 'schema':value['schema'], 'sha256':_json_digest(value)})
    return _seal({'schema':BUNDLE, 'manifest':entries, 'artifacts':detached}, 'bundle_sha256')


def validate_bundle(bundle):
    if not isinstance(bundle, dict) or bundle.get('schema') != BUNDLE:
        raise ContractError('Expected experiment bundle')
    rebuilt = build_bundle(bundle.get('artifacts'))
    if rebuilt != bundle:
        raise ContractError('Bundle manifest or checksum mismatch')
    return bundle


def bundle_zip_bytes(bundle):
    validate_bundle(bundle)
    header = {k:v for k,v in bundle.items() if k != 'artifacts'}
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        files = [('manifest.json', header)]
        files.extend((f'artifacts/{i:06d}.json', bundle['artifacts'][entry['id']])
                     for i,entry in enumerate(bundle['manifest']))
        for name, value in files:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, _json(value).encode('ascii'))
    return output.getvalue()


def read_bundle_bytes(data, *, max_bytes=DEFAULT_MAX_BYTES):
    if type(max_bytes) is not int or max_bytes < 1 or len(data) > max_bytes:
        raise ContractError('Archive exceeds configured byte limit')
    stream = io.BytesIO(data)
    if not zipfile.is_zipfile(stream):
        return validate_bundle(_parse(data))
    try:
        with zipfile.ZipFile(stream) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(set(names)) != len(names) or sum(i.file_size for i in infos) > max_bytes:
                raise ContractError('Duplicate ZIP entries or expanded archive too large')
            if 'manifest.json' not in names:
                raise ContractError('Missing archive manifest')
            header = _parse(archive.read('manifest.json'))
            if not isinstance(header, dict) or not isinstance(header.get('manifest'), list):
                raise ContractError('Invalid archive manifest')
            entries = header['manifest']
            expected = ['manifest.json'] + [f'artifacts/{i:06d}.json' for i in range(len(entries))]
            if set(names) != set(expected):
                raise ContractError('Unexpected ZIP entries')
            artifacts = {}
            for entry, name in zip(entries, expected[1:]):
                if not isinstance(entry, dict) or not isinstance(entry.get('id'), str) or entry['id'] in artifacts:
                    raise ContractError('Invalid or duplicate manifest ID')
                artifacts[entry['id']] = _parse(archive.read(name))
            return validate_bundle({**header, 'artifacts':artifacts})
    except (zipfile.BadZipFile, RuntimeError, OSError, NotImplementedError) as exc:
        raise ContractError('Invalid ZIP archive') from exc


def save_bundle(path, bundle, *, format='json', overwrite=False):
    """Explicit atomic local write. Parent directory must already exist."""
    validate_bundle(bundle)
    if format not in ('json', 'zip') or type(overwrite) is not bool:
        raise ContractError('Invalid archive format or overwrite flag')
    data = bundle_zip_bytes(bundle) if format == 'zip' else _json(bundle).encode('ascii')
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_bundle(path, *, max_bytes=DEFAULT_MAX_BYTES):
    if type(max_bytes) is not int or max_bytes < 1:
        raise ContractError('Invalid archive byte limit')
    with Path(path).open('rb') as stream:
        data = stream.read(max_bytes + 1)
    return read_bundle_bytes(data, max_bytes=max_bytes)


def _context(corpus, config, task, *, extra=None):
    options = config.get('options', {}) if isinstance(config, dict) else {}
    target = config.get('target') if isinstance(config, dict) else None
    train, test = options.get('train_ids'), options.get('test_ids')
    split = _json_digest({'train':sorted(train), 'test':sorted(test)}) if (
        isinstance(train, list) and isinstance(test, list) and
        all(isinstance(x, str) for x in train + test)) else None
    return {'corpus':corpus, 'task':task, 'split':split,
            'target':_json_digest(target) if target is not None else None, 'extra':extra}


def _series(artifact):
    schema = artifact['schema']
    a = artifact
    if schema == 'nlp-lab.experiment-plan@1':
        return []
    if schema == 'nlp-lab.experiment-run@1':
        a = validate_artifact(a.get('result'))
        schema = a['schema']
    if schema == 'nlp-lab.guarded-modeling@1':
        a = validate_artifact(a.get('result'))
        schema = a['schema']
    corpus = a.get('corpus_sha256')
    if corpus is not None:
        _digest(corpus, 'corpus checksum')
    config = a.get('config', a.get('modeling_config', {}))
    task = config.get('task', a.get('task', a.get('kind'))) if isinstance(config, dict) else None
    context = _context(corpus, config, task)
    if schema == 'nlp-lab.resource-benchmark@1':
        cases = {c['name']:c for c in a.get('cases', [])}
        return [(r['name'], _context(corpus, {}, 'benchmark:' + cases[r['name']]['task'],
                 extra=_json_digest(a.get('options'))), r.get('summary', {}) if r.get('status') == 'ok' else {})
                for r in a.get('results', []) if r.get('name') in cases]
    if schema == 'nlp-lab.comparative-experiment@1':
        return [(r['name'], context, r.get('metrics', {})) for r in a.get('results', [])]
    if schema == 'nlp-lab.method-comparison@1':
        return [(name, context, metrics) for name,metrics in a.get('metrics', {}).items()]
    if schema == 'nlp-lab.modeling-workbench@1':
        report = a.get('report', {})
        if task == 'classification':
            report = report.get('classification', report)
        report = report.get('classification', report)
        return [('', context, report.get('metrics', {}))]
    if schema == 'nlp-lab.audited-folds@1':
        # Fold metrics cannot be directly compared with a single holdout.
        context['extra'] = a.get('result_sha256')
        return [('', context, a.get('metrics', {}))]
    if schema == 'nlp-lab.model-evaluation@1':
        context['extra'] = _json_digest([a.get('reference_sha256'), a.get('config')])
        return [('', context, a.get('metrics', {}))]
    return []


def compare_bundle(bundle, *, baseline=None, directions=None):
    """Compare finite scalar metrics only for matching known evaluation contexts."""
    validate_bundle(bundle)
    direction = dict(DEFAULT_DIRECTIONS)
    if directions is not None:
        if not isinstance(directions, dict) or any(v not in ('higher','lower') for v in directions.values()):
            raise ContractError('Metric directions must be higher or lower')
        direction.update(directions)
    rows = []
    for name, artifact in bundle['artifacts'].items():
        for label, context, metrics in _series(artifact):
            if not isinstance(metrics, dict):
                continue
            values = {k:v for k,v in metrics.items() if type(v) in (int,float) and math.isfinite(v)}
            rows.append({'artifact':name, 'series':label, 'context':context, 'metrics':values})
    if not rows:
        raise ContractError('Bundle contains no comparable result series')
    if baseline is None:
        baseline = [rows[0]['artifact'], rows[0]['series']]
    if not isinstance(baseline, list) or len(baseline) != 2:
        raise ContractError('Baseline must be [artifact ID, series name]')
    matches = [r for r in rows if [r['artifact'],r['series']] == baseline]
    if len(matches) != 1:
        raise ContractError('Baseline series not found or ambiguous')
    base = matches[0]
    for row in rows:
        ctx = row['context']
        # Benchmarks have no target/split; supervised comparisons require both.
        benchmark = isinstance(ctx['task'], str) and ctx['task'].startswith('benchmark:')
        known = bool(ctx['corpus'] and ctx['task'] and (benchmark or (ctx['split'] and ctx['target'])))
        comparable = known and ctx == base['context']
        row['comparable_to_baseline'] = comparable
        row['deltas'] = {k:v-base['metrics'][k] for k,v in row['metrics'].items()
                         if comparable and k in base['metrics']}
        row['directional_change'] = {
            k:('unchanged' if d == 0 else 'improved' if (d > 0) == (direction[k] == 'higher') else 'worsened')
            for k,d in row['deltas'].items() if k in direction}
    return _seal({'schema':COMPARISON, 'bundle_sha256':bundle['bundle_sha256'],
                  'baseline':baseline, 'directions':direction, 'rows':rows,
                  'scope':'Descriptive differences only. Unknown or mismatched contexts are not compared.'})
