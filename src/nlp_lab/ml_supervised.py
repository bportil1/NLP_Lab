"""NLP-05B: explicit local ML_Lab supervised classification bridge."""
from dataclasses import asdict, dataclass, replace
import json
from math import isfinite

from .classification_targets import validate_target_annotations
from .contracts import ContractError, _json, _json_digest
from .feature_transfer import _numeric_features


@dataclass(frozen=True)
class SupervisedOptions:
    estimator_id: str
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    max_dense_cells: int
    cv_folds: int = 2
    random_state: int = 42
    n_jobs: int = 1
    scaling: str = 'none'

    def __post_init__(self):
        if (not isinstance(self.estimator_id, str) or not self.estimator_id
                or any(not isinstance(ids, tuple) or not ids or any(type(i) is not str or not i for i in ids)
                       or len(set(ids)) != len(ids) for ids in (self.train_ids, self.test_ids))
                or set(self.train_ids) & set(self.test_ids)):
            raise ContractError('Provide disjoint nonempty train and test record IDs')
        if (type(self.max_dense_cells) is not int or self.max_dense_cells < 0
                or type(self.cv_folds) is not int or self.cv_folds < 2
                or type(self.random_state) is not int or not 0 <= self.random_state < 2**32
                or type(self.n_jobs) is not int or self.n_jobs == 0
                or self.scaling not in ('none', 'auto', 'standard', 'minmax', 'robust')):
            raise ContractError('Invalid supervised options')


def prepare_supervised(corpus, vectors, annotations, spec, decisions, options):
    if not isinstance(options, SupervisedOptions):
        raise ContractError('Expected SupervisedOptions')
    validate_target_annotations(annotations, corpus, spec, decisions)
    if spec.mode != 'single':
        raise ContractError('ML_Lab classification bridge currently supports single-label targets')
    width, entries = _numeric_features(vectors)
    if (vectors.get('corpus_id') != corpus.corpus_id or vectors.get('corpus_sha256') != corpus.corpus_sha256
            or vectors.get('selection_sha256') != (corpus.selection.selection_sha256 if corpus.selection else None)):
        raise ContractError('Features are not pinned to this corpus')
    rows = {r['record_id']: r for r in vectors['rows']}
    if set(rows) != {r.record_id for r in corpus.records}:
        raise ContractError('Feature record IDs differ')
    for record in corpus.records:
        if rows[record.record_id].get('text_sha256') != record.text_sha256 or rows[record.record_id].get('status') != record.status.value:
            raise ContractError('Feature source identity differs')
    targets = {r['record_id']: r for r in annotations['rows']}
    if (set(options.train_ids) | set(options.test_ids)) - rows.keys():
        raise ContractError('Unknown split record')
    if (len(options.train_ids) + len(options.test_ids)) * width > options.max_dense_cells:
        raise ContractError('Supervised input exceeds caller-selected dense budget')
    result = {}
    for name, ids in (('train', options.train_ids), ('test', options.test_ids)):
        prepared = []
        for rid in ids:
            values, _ = entries(rows[rid])
            target = targets[rid]
            if values is None or target['state'] != 'labeled':
                raise ContractError('Selected split contains missing features or unresolved targets')
            prepared.append({'record_id': rid, 'entries': values, 'label': target['labels'][0]})
        result[name] = prepared
    if len({r['label'] for r in result['train']}) < 2:
        raise ContractError('Training requires at least two classes')
    if {r['label'] for r in result['test']} - {r['label'] for r in result['train']}:
        raise ContractError('Test contains classes absent from training')
    return {'width': width, **result}


def run_ml_supervised(corpus, vectors, annotations, spec, decisions, options, *, parameter_grid,
                      _return_fitted=False):
    """Use ML_Lab selection with explicit splits and an explicit search grid."""
    prepared = prepare_supervised(corpus, vectors, annotations, spec, decisions, options)
    grid = json.loads(_json(parameter_grid))
    grids = [grid] if isinstance(grid, dict) else grid
    if (not isinstance(grids, list) or not grids or any(not isinstance(g, dict) for g in grids)
            or any(not isinstance(v, list) or not v for g in grids for v in g.values())):
        raise ContractError('Expected explicit parameter grid')
    try:
        import numpy as np
        import pandas as pd
        from ml_lab.classification import ClassificationDataset, ClassificationSearchConfig, get_estimator_spec, run_model_selection
    except ImportError as exc:
        raise ContractError('Compatible local ML_Lab classification dependencies required') from exc
    def frame(rows):
        x = np.zeros((len(rows), prepared['width']))
        for i, row in enumerate(rows):
            for j, value in row['entries']:
                x[i, j] = value
        return pd.DataFrame(x), pd.Series([r['label'] for r in rows])
    try:
        estimator = get_estimator_spec(options.estimator_id)
        valid = estimator.factory(options.random_state).get_params(deep=True)
        if any(k not in valid for g in grids for k in g):
            raise ContractError('Unknown estimator parameter')
        estimator = replace(estimator, param_grid=grids)
        xt, yt = frame(prepared['train'])
        xe, ye = frame(prepared['test'])
        dataset = ClassificationDataset(xt, xe, yt, ye, list(map(str, xt.columns)), spec.id)
        config = ClassificationSearchConfig(cv_folds=options.cv_folds, n_jobs=options.n_jobs,
            random_state=options.random_state, scaling=options.scaling)
        result = run_model_selection(estimator, dataset, config)
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise ContractError(f'ML_Lab classification failed: {exc}') from exc
    candidates = [{k: (None if type(v) is float and not isfinite(v) else v)
                   for k,v in c.items()} for c in result.candidates]
    body = {'schema': 'nlp-lab.supervised-result@1', 'corpus_sha256': corpus.corpus_sha256,
            'vectors_sha256': vectors['result_sha256'], 'annotations_sha256': annotations['result_sha256'],
            'options': {**asdict(options), 'train_ids': list(options.train_ids), 'test_ids': list(options.test_ids)},
            'parameter_grid': grid, 'estimator_id': result.estimator_id,
            'best_params': result.best_params, 'cv_folds_used': result.cv_folds_used,
            'best_cv_score': result.best_cv_score, 'metrics': result.metrics,
            'candidates': candidates, 'preprocessing': result.preprocessing,
            'failed_candidates': result.failed_candidates,
            'test_predictions': [{'record_id': row['record_id'], 'label': str(label)}
                for row, label in zip(prepared['test'], result.fitted_model.predict(xe))]}
    report = {**body, 'result_sha256': _json_digest(body)}
    return (report, result.fitted_model) if _return_fitted else report
