"""NLP-05J: held-out feature masking with original source-text spans.

Attribution is the change in a fixed prediction score after zeroing one
text feature. It is model-dependent and is not a causal explanation.
"""
from math import isfinite

from .classification_targets import build_target_annotations
from .combined_classification import prepare_combined_features
from .contracts import ContractError, _json_digest
from .ml_supervised import run_ml_supervised
from .outcome_modeling import model_outcome
from .text_classification import TextClassificationConfig
from .tokenization import TokenizationConfig, tokenize_text


def _score(model, frame, task, label=None):
    import numpy as np
    if task == 'regression':
        values = np.asarray(model.predict(frame))
        if values.shape != (len(frame),):
            raise ContractError('Only single-output regression is supported')
        scores = values
    else:
        classes = list(model.classes_)
        if label not in classes:
            raise ContractError('Predicted class is absent from fitted model')
        index = classes.index(label)
        if hasattr(model, 'predict_proba'):
            values = np.asarray(model.predict_proba(frame))
            if values.shape != (len(frame), len(classes)):
                raise ContractError('Unsupported probability shape')
            scores = values[:, index]
        elif hasattr(model, 'decision_function'):
            values = np.asarray(model.decision_function(frame))
            if len(classes) == 2 and values.shape == (len(frame),):
                scores = values if index == 1 else -values
            elif values.shape == (len(frame), len(classes)):
                scores = values[:, index]
            else:
                raise ContractError('Unsupported decision score shape')
        else:
            raise ContractError('Classifier exposes no probability or decision score')
    if not np.isfinite(scores).all():
        raise ContractError('Model returned a nonfinite score')
    return scores


def _explain(model, prepared, corpus, test_ids, task, report_sha256, max_features_per_record):
    import numpy as np
    import pandas as pd
    if max_features_per_record is not None and (
            type(max_features_per_record) is not int or max_features_per_record < 0):
        raise ContractError('Feature budget must be a nonnegative integer or null')
    records = {r.record_id: r for r in corpus.records}
    vectors = {r['record_id']: r for r in prepared['vectors']['rows']}
    text_model = prepared['text_model']
    terms = {t['term_id']: t['term'] for t in text_model['terms']}
    config = text_model['config']
    lookup = {term: index for index, term in terms.items()}
    width = prepared['vectors']['shape'][1]
    rows = []
    for rid in test_ids:
        record = records[rid]
        entries = vectors[rid]['entries']
        if entries is None or record.original_text is None:
            raise ContractError('Cannot explain missing text')
        active = [(i, v) for i, v in entries if i < prepared['text_width'] and v != 0]
        if max_features_per_record is not None and len(active) > max_features_per_record:
            raise ContractError('Text features exceed caller-selected attribution budget')
        x = np.zeros((1, width))
        for index, value in entries:
            x[0, index] = value
        frame = pd.DataFrame(x)
        prediction = model.predict(frame)[0]
        label = prediction if task == 'classification' else None
        baseline = float(_score(model, frame, task, label)[0])
        spans = {}
        for token in tokenize_text(record.original_text, TokenizationConfig(
                level='word', include_punctuation=config['include_punctuation'])):
            term = token['text'].casefold() if config['casefold'] else token['text']
            index = lookup.get(term)
            if index is not None:
                spans.setdefault(index, []).append({'start': token['start'], 'end': token['end'],
                                                    'text': token['text']})
        attributions = []
        for index, value in active:
            if index not in spans:
                raise ContractError('Active text feature has no matching source span')
            masked = frame.copy()
            masked.iloc[0, index] = 0
            masked_score = float(_score(model, masked, task, label)[0])
            delta = baseline - masked_score
            if not isfinite(delta):
                raise ContractError('Attribution score overflow')
            attributions.append({'term_id': index, 'term': terms[index], 'value': value,
                                 'spans': spans[index], 'masked_score': masked_score,
                                 'score_change': delta})
        attributions.sort(key=lambda a: (-abs(a['score_change']), a['term_id']))
        rows.append({'record_id': rid, 'text_sha256': record.text_sha256,
                     'prediction': str(prediction) if task == 'classification' else float(prediction),
                     'baseline_score': baseline, 'text_attributions': attributions})
    body = {'schema': 'nlp-lab.prediction-interpretation@1', 'task': task,
            'corpus_sha256': corpus.corpus_sha256, 'features_sha256': prepared['result_sha256'],
            'model_report_sha256': report_sha256, 'method': 'single_feature_zero_mask',
            'max_features_per_record': max_features_per_record, 'records': rows}
    return {**body, 'result_sha256': _json_digest(body)}


def interpret_classification(source, corpus, spec, decisions, options, *, predictors,
                             text_column_id, parameter_grid, text_config=TextClassificationConfig(),
                             max_features_per_record=None):
    """Fit and explain a single-label combined classifier on held-out records."""
    prepared = prepare_combined_features(source, corpus, options, predictors=predictors,
        text_column_id=text_column_id, text_config=text_config)
    annotations = build_target_annotations(corpus, spec, decisions)
    report, model = run_ml_supervised(corpus, prepared['vectors'], annotations, spec, decisions,
                                       options, parameter_grid=parameter_grid, _return_fitted=True)
    explanation = _explain(model, prepared, corpus, options.test_ids, 'classification',
                           report['result_sha256'], max_features_per_record)
    return {'model_report': report, 'interpretation': explanation}


def interpret_outcome(source, corpus, options, *, target, predictors, text_column_id,
                      parameter_grid, text_config=TextClassificationConfig(),
                      max_features_per_record=None):
    """Fit and explain a numeric outcome or duration regressor."""
    report, model, prepared = model_outcome(source, corpus, options, target=target,
        predictors=predictors, text_column_id=text_column_id, parameter_grid=parameter_grid,
        text_config=text_config, _return_fitted=True)
    explanation = _explain(model, prepared, corpus, options.test_ids, 'regression',
                           report['result_sha256'], max_features_per_record)
    return {'model_report': report, 'interpretation': explanation}
