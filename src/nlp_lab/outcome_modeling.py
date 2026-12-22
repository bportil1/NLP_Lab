"""NLP-05I: local ML_Lab regression on combined features and explicit targets."""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from math import isfinite
import json

from .combined_classification import PredictorColumns, prepare_combined_features, _number
from .contracts import ContractError, _id, _json, _json_digest
from .feature_transfer import _numeric_features
from .ingestion import _decode_matrix_payload
from .ml_supervised import SupervisedOptions
from .text_classification import TextClassificationConfig


@dataclass(frozen=True)
class RegressionTarget:
    """Select one numeric outcome or derive a duration from aware timestamps."""
    column_id: str | None = None
    start_column_id: str | None = None
    end_column_id: str | None = None
    unit: str = 'seconds'

    def __post_init__(self):
        numeric = self.column_id is not None
        duration = self.start_column_id is not None and self.end_column_id is not None
        if (numeric == duration or self.unit not in ('seconds', 'minutes', 'hours')
                or (numeric and (self.start_column_id is not None or self.end_column_id is not None
                                 or self.unit != 'seconds'))):
            raise ContractError('Select one numeric column or a start/end timestamp pair')
        for col in self.columns:
            _id(col, 'target column')
        if len(set(self.columns)) != len(self.columns):
            raise ContractError('Duration requires distinct timestamp columns')

    @property
    def columns(self):
        return ((self.column_id,) if self.column_id is not None else
                tuple(c for c in (self.start_column_id, self.end_column_id) if c is not None))


def _timestamp(value):
    if type(value) is not str:
        raise ContractError('Duration requires ISO timestamps with time zones')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError('Missing time zone')
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ContractError('Duration requires valid ISO timestamps with time zones') from exc


def _target_value(values, target):
    if target.column_id is not None:
        value = values.get(target.column_id)
        if not _number(value):
            raise ContractError('Outcome must be a finite representable number')
        return float(value)
    start = _timestamp(values.get(target.start_column_id))
    end = _timestamp(values.get(target.end_column_id))
    seconds = (end - start).total_seconds()
    if seconds < 0:
        raise ContractError('Duration cannot be negative')
    return seconds / {'seconds': 1, 'minutes': 60, 'hours': 3600}[target.unit]


def _finite_json(value):
    if isinstance(value, dict):
        return {str(k): _finite_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_finite_json(v) for v in value]
    if type(value) is float and not isfinite(value):
        return None
    return value


def model_outcome(source, corpus, options, *, target, predictors, text_column_id,
                  parameter_grid, text_config=TextClassificationConfig(), _return_fitted=False):
    """Fit an ML_Lab regressor with explicit train/test IDs and one target.

    SupervisedOptions carries the regression estimator ID and split settings.
    Targets must be present for every selected record. Duration is elapsed time
    between explicitly chosen timezone-aware timestamps.
    """
    if (not isinstance(target, RegressionTarget) or not isinstance(options, SupervisedOptions)
            or not isinstance(predictors, PredictorColumns)):
        raise ContractError('Expected regression target and supervised options')
    # Check the target before fitting any feature transformations.
    if set(target.columns) & set(predictors.numeric + predictors.categorical + (text_column_id,)):
        raise ContractError('Target columns cannot be predictors')
    grid = json.loads(_json(parameter_grid))
    grids = [grid] if isinstance(grid, dict) else grid
    if (not isinstance(grids, list) or not grids or any(not isinstance(g, dict) for g in grids)
            or any(not isinstance(v, list) or not v for g in grids for v in g.values())):
        raise ContractError('Expected explicit parameter grid')
    prepared = prepare_combined_features(source, corpus, options, predictors=predictors,
        text_column_id=text_column_id, text_config=text_config)
    decoded = _decode_matrix_payload(source.payload())
    columns = {c['id'] for c in decoded['columns']}
    if set(target.columns) - columns:
        raise ContractError('Unknown target column')
    rows = {r['id']: r['values'] for r in decoded['rows']}
    records = {r.record_id: r for r in corpus.records}
    width, entries = _numeric_features(prepared['vectors'])
    if (len(options.train_ids) + len(options.test_ids)) * width > options.max_dense_cells:
        raise ContractError('Regression input exceeds caller-selected dense budget')
    vectors = {r['record_id']: r for r in prepared['vectors']['rows']}
    try:
        import numpy as np
        import pandas as pd
        from ml_lab.regression import (RegressionDataset, RegressionSearchConfig,
                                       get_estimator_spec, run_model_selection)
    except ImportError as exc:
        raise ContractError('Compatible local ML_Lab regression dependencies required') from exc
    def frame(ids):
        x, y = np.zeros((len(ids), width)), []
        for i, rid in enumerate(ids):
            record = records[rid]
            raw, _ = entries(vectors[rid])
            if raw is None:
                raise ContractError('Missing selected predictor')
            for j, value in raw:
                x[i, j] = value
            y.append(_target_value(rows[record.reference.row_id], target))
        return pd.DataFrame(x), pd.Series(y, name='target')
    xt, yt = frame(options.train_ids)
    xe, ye = frame(options.test_ids)
    try:
        estimator = get_estimator_spec(options.estimator_id)
        valid = estimator.factory(options.random_state).get_params(deep=True)
        if any(k not in valid for g in grids for k in g):
            raise ContractError('Unknown regression estimator parameter')
        estimator = replace(estimator, param_grid=grids)
        dataset = RegressionDataset(xt, xe, yt, ye, list(map(str, xt.columns)), ['target'])
        config = RegressionSearchConfig(cv_folds=options.cv_folds, n_jobs=options.n_jobs,
            random_state=options.random_state, scaling=options.scaling)
        result = run_model_selection(estimator, dataset, config)
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise ContractError(f'ML_Lab regression failed: {exc}') from exc
    body = {'schema': 'nlp-lab.outcome-modeling@1', 'features_sha256': prepared['result_sha256'],
            'corpus_sha256': corpus.corpus_sha256, 'target': asdict(target),
            'options': {**asdict(options), 'train_ids': list(options.train_ids),
                        'test_ids': list(options.test_ids)},
            'parameter_grid': grid, 'estimator_id': result.estimator_id,
            'best_params': result.best_params, 'best_cv_score': _finite_json(result.best_cv_score),
            'cv_folds_used': result.cv_folds_used, 'preprocessing': result.preprocessing,
            'metrics': _finite_json(result.metrics), 'candidates': _finite_json(result.candidates),
            'failed_candidates': result.failed_candidates,
            'predictions': [{'record_id': rid, 'source_row_id': records[rid].reference.row_id,
                             'observed': float(y), 'predicted': float(pred)}
                            for rid, y, pred in zip(options.test_ids, result.y_true, result.y_pred)]}
    report = {**body, 'result_sha256': _json_digest(body)}
    return (report, result.fitted_model, prepared) if _return_fitted else report
