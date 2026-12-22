"""Explicit local modeling runs for the native workbench. No persistence."""
from .classification_targets import TargetLabel, TargetSpec, TargetDecision, build_target_annotations
from .combined_classification import PredictorColumns, classify_combined
from .contracts import ContractError, _json_digest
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


def run_modeling_workbench(corpus, source, config):
    """Run only the explicitly supplied task, split, targets and predictors."""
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
        if predictors is None:
            if column is not None or task != 'classification' or interpret:
                raise ContractError('Text-only mode supports classification without attribution')
        elif source is None or column is None:
            raise ContractError('Combined modeling requires an explicitly opened ML_Lab transfer and text column')
        if task == 'classification':
            target = _object(config['target'], ('id', 'mode', 'labels', 'decisions', 'reviewer'), 'classification target')
            if not isinstance(target['labels'], list) or not isinstance(target['decisions'], dict):
                raise ContractError('Provide label definitions and record-ID decisions')
            labels = []
            for item in target['labels']:
                _object(item, ('id', 'name', 'parents'), 'label')
                labels.append(TargetLabel(item['id'], item['name'], _tuple(item['parents'], 'parents')))
            spec = TargetSpec(target['id'], tuple(labels), target['mode'])
            decisions = tuple(TargetDecision(rid, None if values is None else _tuple(values, 'labels'),
                                             target['reviewer']) for rid, values in target['decisions'].items())
            annotations = build_target_annotations(corpus, spec, decisions)
            if predictors is None:
                if spec.mode != 'single':
                    raise ContractError('Text-only workbench currently requires single-label targets')
                report = classify_text(corpus, annotations, spec, decisions, options,
                                       parameter_grid=config['parameter_grid'], text_config=text)
            else:
                kwargs = dict(predictors=predictors, text_column_id=column,
                              parameter_grid=config['parameter_grid'], text_config=text)
                if interpret:
                    if spec.mode != 'single':
                        raise ContractError('Attribution currently requires single-label classification')
                    report = interpret_classification(source, corpus, spec, decisions, options, **kwargs)
                else:
                    report = classify_combined(source, corpus, spec, decisions, options, **kwargs)
        else:
            target = _object(config['target'], ('column_id', 'start_column_id', 'end_column_id', 'unit'),
                             'regression target')
            target = RegressionTarget(**target)
            kwargs = dict(target=target, predictors=predictors, text_column_id=column,
                          parameter_grid=config['parameter_grid'], text_config=text)
            report = (interpret_outcome(source, corpus, options, **kwargs) if interpret else
                      model_outcome(source, corpus, options, **kwargs))
    except ContractError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        raise ContractError(f'Invalid modeling configuration: {exc}') from exc
    body = {'schema': 'nlp-lab.modeling-workbench@1', 'corpus_sha256': corpus.corpus_sha256,
            'task': task, 'config': config, 'report': report}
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
