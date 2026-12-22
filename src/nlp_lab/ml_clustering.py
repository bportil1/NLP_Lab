"""NLP-06A: explicit, local ML_Lab clustering over source-bound text vectors.

ML_Lab owns estimators, search and metrics. Its current evaluation expects
dense arrays, so execution requires a caller-selected dense allocation budget.
No ML_Lab imports occur until the caller requests capabilities or execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib import metadata
import json

from .contracts import ContractError, _id, _json, _json_digest
from .corpus import TextCorpus
from .feature_transfer import _numeric_features

SCHEMA = 'nlp-lab.ml-clustering@1'


class ClusteringUnavailable(ContractError):
    """The explicitly requested local ML_Lab clustering API is unavailable."""


def _owner():
    try:
        from ml_lab.clustering import (ClusteringSearchConfig, get_estimator_spec,
                                       list_estimators, run_cluster_selection)
    except ImportError as exc:
        raise ClusteringUnavailable('Install a compatible local ML_Lab and its clustering dependencies explicitly') from exc
    return ClusteringSearchConfig, get_estimator_spec, list_estimators, run_cluster_selection


def clustering_capabilities():
    """Read the actual local registry without fitting or acquiring anything."""
    _, _, listing, _ = _owner()
    try:
        version = metadata.version('ml-lab')
    except metadata.PackageNotFoundError:
        version = None
    return {'owner': 'ml_lab', 'distribution_version': version,
            'estimators': [{'id': s.id, 'name': s.name, 'task': s.task,
                            'preprocess': s.preprocess, 'notes': s.notes,
                            'parameter_grid': s.param_grid} for s in listing()]}


@dataclass(frozen=True)
class ClusteringOptions:
    estimator_id: str
    max_dense_cells: int
    missing: str = 'reject'
    zero: str = 'keep'
    scaling: str = 'none'
    repeats: int = 1
    random_state: int = 42
    selection_metric: str = 'silhouette'
    stability_analysis: bool = False

    def __post_init__(self):
        _id(self.estimator_id, 'estimator_id')
        if type(self.max_dense_cells) is not int or self.max_dense_cells < 0:
            raise ContractError('max_dense_cells must be a nonnegative integer')
        if self.missing not in ('reject', 'drop') or self.zero not in ('keep', 'reject', 'drop'):
            raise ContractError('Invalid missing or zero row policy')
        if self.scaling not in ('none', 'auto', 'standard', 'minmax', 'robust'):
            raise ContractError('Invalid scaling mode')
        if type(self.repeats) is not int or self.repeats < 1:
            raise ContractError('repeats must be positive')
        if type(self.random_state) is not int or not 0 <= self.random_state <= 2**32 - self.repeats:
            raise ContractError('Seed sequence must fit unsigned 32-bit integers')
        if self.selection_metric not in ('silhouette', 'calinski_harabasz', 'davies_bouldin', 'stability'):
            raise ContractError('Invalid selection metric')
        if self.selection_metric == 'stability' and self.repeats < 2:
            raise ContractError('Stability selection requires at least two repeats')
        if type(self.stability_analysis) is not bool:
            raise ContractError('stability_analysis must be boolean')


def prepare_clustering_input(corpus: TextCorpus, representation: dict, options: ClusteringOptions):
    """Validate source identities and apply explicit missing/zero policies.

    Returns a portable sparse projection; no estimator or dense array is created.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(options, ClusteringOptions):
        raise ContractError('Expected TextCorpus and ClusteringOptions')
    width, entries_for = _numeric_features(representation)
    if (representation.get('corpus_id') != corpus.corpus_id
            or representation.get('corpus_sha256') != corpus.corpus_sha256
            or representation.get('selection_sha256') != (
                corpus.selection.selection_sha256 if corpus.selection else None)):
        raise ContractError('Representation is not pinned to this corpus and selection')
    rows = representation['rows']
    by_id = {r['record_id']: r for r in rows}
    if len(by_id) != len(corpus.records) or set(by_id) != {r.record_id for r in corpus.records}:
        raise ContractError('Representation record IDs differ from the corpus')
    selected, excluded = [], []
    for record in corpus.records:
        row = by_id[record.record_id]
        if row.get('text_sha256') != record.text_sha256 or row.get('status') != record.status.value:
            raise ContractError('Representation text or missingness differs from the corpus')
        entries, state = entries_for(row)
        reason = None
        if entries is None:
            if options.missing == 'reject':
                raise ContractError(f'Unavailable vector for record {record.record_id}')
            reason = state
        else:
            entries = [[i, v] for i, v in entries if v != 0]
            if not entries and options.zero != 'keep':
                if options.zero == 'reject':
                    raise ContractError(f'Zero vector for record {record.record_id}')
                reason = 'zero'
        if reason is not None:
            excluded.append({'record_id': record.record_id, 'reason': reason})
        else:
            selected.append({'record_id': record.record_id, 'entries': entries})
    if len(selected) * width > options.max_dense_cells:
        raise ContractError('Dense clustering input exceeds caller-selected cell budget')
    return {'corpus_sha256': corpus.corpus_sha256,
            'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
            'representation_sha256': representation['result_sha256'],
            'representation_schema': representation['schema'], 'width': width,
            'rows': selected, 'excluded': excluded}


def run_ml_clustering(corpus: TextCorpus, representation: dict, options: ClusteringOptions, *,
                      parameter_grid: dict | list[dict]) -> dict:
    """Run the actual ML_Lab search using an explicitly supplied parameter grid.

    Grid values are estimator parameters, not pipeline parameters. The ML_Lab
    result is projected to JSON; fitted Python objects are never serialized.
    """
    prepared = prepare_clustering_input(corpus, representation, options)
    if len(prepared['rows']) < 2:
        raise ContractError('Clustering requires at least two retained records')
    grid = json.loads(_json(parameter_grid))
    grids = [grid] if isinstance(grid, dict) else grid
    if (not isinstance(grids, list) or not grids or any(not isinstance(g, dict) for g in grids)
            or any(not isinstance(v, list) or not v for g in grids for v in g.values())):
        raise ContractError('Provide an explicit sklearn-style parameter grid')
    Config, get_spec, _, run = _owner()
    import numpy as np
    from sklearn.model_selection import ParameterGrid
    try:
        spec = get_spec(options.estimator_id)
        if spec.task != 'clustering':
            raise ContractError('Expected a clustering estimator')
        valid_params = spec.factory(options.random_state).get_params(deep=True)
        if any(k not in valid_params for g in grids for k in g):
            raise ContractError('Grid contains unknown estimator parameters')
        ParameterGrid(grid)  # Validate without materializing the search space.
        spec = replace(spec, param_grid=grid)
        config = Config(selection_metric=options.selection_metric, repeats=options.repeats,
                        random_state=options.random_state, scaling=options.scaling,
                        stability_analysis=options.stability_analysis)
        X = np.zeros((len(prepared['rows']), prepared['width']), dtype=float)
        for i, row in enumerate(prepared['rows']):
            for j, value in row['entries']:
                X[i, j] = value
        result = run(spec, X, config)
    except (KeyError, ValueError, TypeError, RuntimeError, OverflowError) as exc:
        raise ContractError(f'ML_Lab clustering failed: {exc}') from exc
    labels = result.labels.tolist()
    if len(labels) != len(prepared['rows']) or any(type(v) is not int for v in labels):
        raise ContractError('ML_Lab returned invalid cluster labels')
    record = result.to_record()
    record.pop('labels')
    body = {'schema': SCHEMA, **{k:v for k,v in prepared.items() if k != 'rows'},
            'options': asdict(options), 'parameter_grid': grid,
            'assignments': [{'record_id': r['record_id'], 'cluster': label, 'noise': label == -1}
                            for r, label in zip(prepared['rows'], labels)],
            'owner_result': record}
    body['result_sha256'] = _json_digest(body)
    return body


def validate_ml_clustering(result: dict, corpus: TextCorpus, representation: dict,
                           options: ClusteringOptions) -> dict:
    """Check source alignment and result integrity without refitting the owner model.

    This checks consistency, not authenticity or scientific validity of labels.
    """
    if (not isinstance(result, dict) or result.get('schema') != SCHEMA
            or result.get('result_sha256') != _json_digest(
                {k:v for k,v in result.items() if k != 'result_sha256'})):
        raise ContractError('Clustering result checksum or schema mismatch')
    prepared = prepare_clustering_input(corpus, representation, options)
    for key in ('corpus_sha256', 'selection_sha256', 'representation_sha256',
                'representation_schema', 'width', 'excluded'):
        if result.get(key) != prepared[key]:
            raise ContractError('Clustering result source or row policy changed')
    if result.get('options') != asdict(options):
        raise ContractError('Clustering options changed')
    assignments = result.get('assignments')
    if (not isinstance(assignments, list) or len(assignments) != len(prepared['rows'])
            or any(not isinstance(a, dict) or set(a) != {'record_id', 'cluster', 'noise'}
                   or a['record_id'] != row['record_id'] or type(a['cluster']) is not int
                   or type(a['noise']) is not bool or a['noise'] != (a['cluster'] == -1)
                   for a, row in zip(assignments, prepared['rows']))):
        raise ContractError('Invalid source-bound cluster assignments')
    owner = result.get('owner_result')
    if not isinstance(owner, dict) or owner.get('estimator_id') != options.estimator_id:
        raise ContractError('Clustering owner estimator changed')
    return result
