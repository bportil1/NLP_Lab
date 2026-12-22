"""Explicit local modeling runs for the native workbench. No persistence."""
from .classification_targets import TargetLabel, TargetSpec, TargetDecision, build_target_annotations
from .combined_classification import PredictorColumns, classify_combined
from .contracts import ContractError, _json, _json_digest
import json
from .ingestion import _decode_matrix_payload
from .ml_supervised import SupervisedOptions
from .outcome_modeling import RegressionTarget, model_outcome
from .prediction_interpretation import interpret_classification, interpret_outcome
from .text_classification import TextClassificationConfig, classify_text


def _object(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ContractError(f'Expected {name} fields: {", ".join(keys)}')
    return value


def _tuple(value, name):
    if not isinstance(value, list) or any(type(v) is not str or not v for v in value):
        raise ContractError(f'{name} must be an array of nonempty strings')
    return tuple(value)


def modeling_catalog(corpus, source=None, *, offset=0, limit=50):
    if corpus is None:
        raise ContractError('Open or select a corpus first')
    if (type(offset) is not int or not 0 <= offset <= len(corpus.records)
            or type(limit) is not int or not 1 <= limit <= 100):
        raise ContractError('Invalid catalog page')
    columns = []
    if source is not None and corpus.selection and source.binding == corpus.selection.binding:
        columns = _decode_matrix_payload(source.payload())['columns']
    page = corpus.records[offset:offset + limit]
    return {'corpus_sha256': corpus.corpus_sha256, 'total': len(corpus.records),
            'offset': offset, 'next_offset': offset + len(page) if offset + len(page) < len(corpus.records) else None,
            'text_column_ids': list(corpus.selection.column_ids) if corpus.selection else [],
            'matrix_columns': columns, 'records': [
                {'record_id': r.record_id, 'status': r.status.value,
                 'preview': (r.original_text or '')[:160]} for r in page]}


def validate_modeling_configuration(corpus, source, config):
    """Validate a modeling request without fitting features or invoking ML_Lab."""
    _object(config, ('task', 'options', 'text_config', 'predictors', 'text_column_id',
                     'target', 'parameter_grid', 'interpret'), 'workbench')
    try:
        task = config['task']
        if task not in ('classification', 'regression'):
            raise ContractError('Choose classification or regression')
        opts = _object(config['options'], ('estimator_id', 'train_ids', 'test_ids', 'max_dense_cells',
                                           'cv_folds', 'random_state', 'n_jobs', 'scaling'), 'options')
        options = SupervisedOptions(**{**opts, 'train_ids': _tuple(opts['train_ids'], 'train_ids'),
                                      'test_ids': _tuple(opts['test_ids'], 'test_ids')})
        if corpus is None:
            raise ContractError('Open a corpus first')
        records = {r.record_id: r for r in corpus.records}
        if any(r not in records or records[r].original_text is None
               for r in options.train_ids + options.test_ids):
            raise ContractError('Split contains unknown or missing text records')
        text = TextClassificationConfig(**_object(config['text_config'],
            ('representation', 'min_document_frequency'), 'text_config'))
        predictors = config['predictors']
        if predictors is not None:
            _object(predictors, ('numeric', 'categorical', 'excluded_targets', 'missing'), 'predictors')
            predictors = PredictorColumns(*(_tuple(predictors[k], k) for k in
                ('numeric', 'categorical', 'excluded_targets')), missing=predictors['missing'])
        interpret = config['interpret']
        if type(interpret) is not bool:
            raise ContractError('interpret must be boolean')
        column = config['text_column_id']
        columns = set()
        if predictors is None:
            if column is not None or task != 'classification' or interpret:
                raise ContractError('Text-only mode supports classification without attribution')
        else:
            if (source is None or corpus.selection is None or source.binding != corpus.selection.binding
                    or corpus.selection.column_ids != (column,)):
                raise ContractError('Combined modeling requires a matching ML_Lab transfer and text column')
            columns = {c['id'] for c in _decode_matrix_payload(source.payload())['columns']}
            selected = predictors.numeric + predictors.categorical + predictors.excluded_targets
            if set(selected) - columns or column in selected:
                raise ContractError('Unknown or overlapping predictor columns')
        grid = json.loads(_json(config['parameter_grid']))
        grids = [grid] if isinstance(grid, dict) else grid
        if (not isinstance(grids, list) or not grids or any(not isinstance(g, dict) for g in grids)
                or any(not isinstance(v, list) or not v for g in grids for v in g.values())):
            raise ContractError('Expected explicit parameter grid')
        spec = decisions = target = None
        if task == 'classification':
            raw = _object(config['target'], ('id', 'mode', 'labels', 'decisions', 'reviewer'), 'classification target')
            if not isinstance(raw['labels'], list) or not isinstance(raw['decisions'], dict):
                raise ContractError('Provide label definitions and record-ID decisions')
            labels = []
            for item in raw['labels']:
                _object(item, ('id', 'name', 'parents'), 'label')
                labels.append(TargetLabel(item['id'], item['name'], _tuple(item['parents'], 'parents')))
            spec = TargetSpec(raw['id'], tuple(labels), raw['mode'])
            decisions = tuple(TargetDecision(rid, None if values is None else _tuple(values, 'labels'),
                                             raw['reviewer']) for rid, values in raw['decisions'].items())
            build_target_annotations(corpus, spec, decisions)
            known = {d.record_id for d in decisions if d.labels is not None}
            if set(options.train_ids + options.test_ids) - known:
                raise ContractError('Selected records require target decisions')
            if spec.mode != 'single' and (predictors is None or interpret):
                raise ContractError('This mode requires single-label classification')
        else:
            target = RegressionTarget(**_object(config['target'],
                ('column_id', 'start_column_id', 'end_column_id', 'unit'), 'regression target'))
            if set(target.columns) - columns:
                raise ContractError('Unknown regression target column')
            if set(target.columns) & set(predictors.numeric + predictors.categorical + (column,)):
                raise ContractError('Target columns cannot be predictors')
        return task, options, text, predictors, column, interpret, spec, decisions, target
    except ContractError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        raise ContractError(f'Invalid modeling configuration: {exc}') from exc


def run_modeling_workbench(corpus, source, config):
    """Run only the explicitly supplied task, split, targets and predictors."""
    task, options, text, predictors, column, interpret, spec, decisions, target = (
        validate_modeling_configuration(corpus, source, config))
    if task == 'classification':
        annotations = build_target_annotations(corpus, spec, decisions)
        if predictors is None:
            report = classify_text(corpus, annotations, spec, decisions, options,
                                   parameter_grid=config['parameter_grid'], text_config=text)
        else:
            kwargs = dict(predictors=predictors, text_column_id=column,
                          parameter_grid=config['parameter_grid'], text_config=text)
            report = (interpret_classification(source, corpus, spec, decisions, options, **kwargs)
                      if interpret else classify_combined(source, corpus, spec, decisions, options, **kwargs))
    else:
        kwargs = dict(target=target, predictors=predictors, text_column_id=column,
                      parameter_grid=config['parameter_grid'], text_config=text)
        report = (interpret_outcome(source, corpus, options, **kwargs) if interpret else
                  model_outcome(source, corpus, options, **kwargs))
    body = {'schema': 'nlp-lab.modeling-workbench@1', 'corpus_sha256': corpus.corpus_sha256,
            'task': task, 'config': json.loads(_json(config)), 'report': report}
    return {**body, 'result_sha256': _json_digest(body)}


def modeling_summary(bundle):
    report = bundle['report']
    if 'model_report' in report:
        report = report['model_report']
    if 'classification' in report:
        report = report['classification']
    return {'result_sha256': bundle['result_sha256'], 'task': bundle['task'],
            'metrics': report.get('metrics', {'micro_f1': report['micro_f1']} if 'micro_f1' in report else None),
            'best_params': report.get('best_params'),
            'predictions': report.get('test_predictions', report.get('predictions', [])),
            'has_interpretation': 'interpretation' in bundle['report']}
