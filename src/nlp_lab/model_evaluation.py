"""NLP-09G: source-bound evaluation using the local ML_Lab metric APIs."""
from dataclasses import asdict, dataclass, fields
import json
from math import isfinite

from .contracts import ContractError, _id, _json, _json_digest
from .reference_datasets import validate_reference_dataset

SCHEMA = 'nlp-lab.model-evaluation-predictions@1'


@dataclass(frozen=True)
class ModelEvaluationConfig:
    missing: str = 'error'
    noise: str = 'include'

    def __post_init__(self):
        if self.missing not in ('error', 'exclude') or self.noise not in ('include', 'exclude', 'error'):
            raise ContractError('Invalid model evaluation policy')


def parse_model_evaluation_config(value):
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(ModelEvaluationConfig)}:
        raise ContractError('Invalid model evaluation options')
    return ModelEvaluationConfig(**value)


def build_evaluation_predictions(corpus, kind, rows, *, provenance):
    """Bind explicit predictions to original records. Missing rows remain absent."""
    if kind not in ('single', 'multi', 'cluster') or not isinstance(rows, list) or not isinstance(provenance, dict):
        raise ContractError('Invalid prediction kind, rows or provenance')
    known = {r.record_id: r for r in corpus.records}
    seen, output = set(), []
    for row in rows:
        field = 'cluster' if kind == 'cluster' else 'labels'
        if not isinstance(row, dict) or set(row) != {'record_id', field}:
            raise ContractError('Invalid prediction row')
        rid, value = row['record_id'], row[field]
        if type(rid) is not str or rid not in known or rid in seen:
            raise ContractError('Unknown or duplicate prediction record')
        seen.add(rid)
        if kind == 'cluster':
            if type(value) is not int or value < -1:
                raise ContractError('Cluster must be an integer at least -1')
        else:
            if (not isinstance(value, list) or any(type(v) is not str or not v.strip() for v in value)
                    or len(set(value)) != len(value) or (kind == 'single' and len(value) != 1)):
                raise ContractError('Invalid predicted labels')
            value = sorted(value)
        output.append({'record_id': rid, 'text_sha256': known[rid].text_sha256, field: value})
    body = {'schema': SCHEMA, 'kind': kind, 'corpus_id': corpus.corpus_id,
            'corpus_sha256': corpus.corpus_sha256,
            'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
            'provenance': json.loads(_json(provenance)), 'rows': output}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_evaluation_predictions(result, corpus):
    if not isinstance(result, dict) or result.get('schema') != SCHEMA:
        raise ContractError('Expected model evaluation predictions')
    try:
        field = 'cluster' if result['kind'] == 'cluster' else 'labels'
        rows = [{'record_id': r['record_id'], field: r[field]} for r in result['rows']]
        expected = build_evaluation_predictions(corpus, result['kind'], rows, provenance=result['provenance'])
    except (KeyError, TypeError) as exc:
        raise ContractError('Invalid prediction artifact') from exc
    if result != expected:
        raise ContractError('Prediction artifact differs from source or checksum')
    return result


def import_ml_predictions(corpus, result):
    """Adapt source-bound NLP_Lab projections of ML_Lab results without refitting."""
    if not isinstance(result, dict) or result.get('result_sha256') != _json_digest(
            {k:v for k,v in result.items() if k != 'result_sha256'}):
        raise ContractError('ML result checksum mismatch')
    if result.get('corpus_sha256') != corpus.corpus_sha256:
        raise ContractError('ML result belongs to another corpus')
    schema = result.get('schema')
    if schema == 'nlp-lab.text-classification@1':
        return import_ml_predictions(corpus, result.get('classification'))
    try:
        if schema == 'nlp-lab.supervised-result@1':
            kind = 'single'
            rows = [{'record_id':p['record_id'], 'labels':[p['label']]} for p in result['test_predictions']]
        elif schema == 'nlp-lab.structured-classification@1':
            kind = 'multi'
            rows = [{'record_id':p['record_id'], 'labels':p['labels']} for p in result['predictions']]
        elif schema == 'nlp-lab.ml-clustering@1':
            kind = 'cluster'
            rows = [{'record_id':p['record_id'], 'cluster':p['cluster']} for p in result['assignments']]
            if any(p.get('noise') is not (p['cluster'] == -1) for p in result['assignments']):
                raise ContractError('Inconsistent cluster noise flag')
        else:
            raise ContractError('Unsupported ML result schema')
    except (KeyError, TypeError) as exc:
        raise ContractError('Invalid ML result rows') from exc
    return build_evaluation_predictions(corpus, kind, rows, provenance={
        'schema': schema, 'result_sha256': result['result_sha256']})


def _owner_metrics(kind, truth, predicted, labels):
    try:
        if kind == 'cluster':
            from ml_lab.clustering.evaluation import external_metrics
            return external_metrics(truth, predicted)
        from ml_lab.classification.evaluation import classification_metrics
    except ImportError as exc:
        raise ContractError('Compatible local ML_Lab evaluation dependencies are required') from exc

    # ML_Lab selects binary averaging from y_true alone. A third predicted
    # class makes that binary call invalid, so aggregate its binary metrics
    # one-vs-rest using the same weighted convention as its multiclass path.
    if len(set(truth)) == 2 and len(set(truth) | set(predicted)) > 2:
        from sklearn.metrics import cohen_kappa_score, matthews_corrcoef
        pieces = []
        for label in sorted(set(truth)):
            actual = [int(v == label) for v in truth]
            guessed = [int(v == label) for v in predicted]
            class BinaryPredictions:
                classes_ = [0, 1]
                def predict(self, _):
                    return guessed
            pieces.append((sum(actual), classification_metrics(BinaryPredictions(), None, actual)))
        size = len(truth)
        accuracy = sum(a == b for a,b in zip(truth, predicted)) / size
        metrics = {key: sum(n * m[key] for n,m in pieces) / size
                   for key in ('precision', 'recall', 'f1', 'f2', 'jaccard')}
        metrics.update(accuracy=accuracy, balanced_accuracy=sum(m['recall'] for _,m in pieces)/len(pieces),
                       matthews_corrcoef=float(matthews_corrcoef(truth, predicted)),
                       cohen_kappa=float(cohen_kappa_score(truth, predicted)),
                       hamming_loss=1-accuracy, zero_one_loss=1-accuracy, roc_auc=None)
        return {k: None if v is not None and not isfinite(v) else v for k,v in metrics.items()}

    class FixedPredictions:
        classes_ = sorted(set(truth) | set(predicted))
        def predict(self, _):
            return predicted

    metrics = classification_metrics(FixedPredictions(), None, truth)
    return {k: None if v is not None and not isfinite(v) else v for k,v in metrics.items()}


def evaluate_model(corpus, reference, predictions, config=ModelEvaluationConfig()):
    """Evaluate only reference-selected records. No model is trained or selected."""
    if not isinstance(config, ModelEvaluationConfig):
        raise ContractError('Expected model evaluation configuration')
    validate_reference_dataset(reference, corpus)
    validate_evaluation_predictions(predictions, corpus)
    kind = predictions['kind']
    expected_task = 'multi_label' if kind == 'multi' else 'single_label'
    if reference['spec']['task'] != expected_task:
        raise ContractError('Reference task does not match prediction kind')
    allowed = set(reference['spec']['labels'])
    by_id = {r['record_id']: r for r in predictions['rows']}
    records, excluded = [], []
    for gold in reference['rows']:
        rid = gold['record_id']
        pred = by_id.get(rid)
        reason = None
        if gold['status'] != 'annotated':
            reason = 'reference:' + gold['status']
        elif pred is None:
            reason = 'prediction:missing'
        elif kind == 'cluster' and pred['cluster'] == -1 and config.noise != 'include':
            if config.noise == 'error':
                raise ContractError(f'{rid}: noise assignment')
            reason = 'prediction:noise'
        if reason:
            if config.missing == 'error' and reason != 'prediction:noise':
                raise ContractError(f'{rid}: {reason}')
            excluded.append({'record_id': rid, 'reason': reason})
            continue
        if kind != 'cluster' and set(pred['labels']) - allowed:
            raise ContractError('Prediction contains labels outside the reference taxonomy')
        records.append({'record_id': rid, 'truth': gold['value'],
                        'prediction': pred['cluster'] if kind == 'cluster' else pred['labels']})
    metrics, per_label, confusion = {}, {}, []
    if records and kind != 'multi':
        truth = [r['truth'] for r in records]
        predicted = [r['prediction'] if kind == 'cluster' else r['prediction'][0] for r in records]
        metrics = _owner_metrics(kind, truth, predicted, allowed)
        if kind == 'single':
            for label in sorted(allowed):
                tp = sum(a == label and b == label for a,b in zip(truth, predicted))
                fp = sum(a != label and b == label for a,b in zip(truth, predicted))
                fn = sum(a == label and b != label for a,b in zip(truth, predicted))
                per_label[label] = {'tp':tp, 'fp':fp, 'fn':fn,
                    'precision':tp/(tp+fp) if tp+fp else None,
                    'recall':tp/(tp+fn) if tp+fn else None,
                    'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
            from collections import Counter
            confusion = [{'truth':a, 'prediction':b, 'count':n}
                         for (a,b),n in sorted(Counter(zip(truth, predicted)).items())]
    elif records:
        tp = fp = fn = 0
        for label in sorted(allowed):
            a = [int(label in r['truth']) for r in records]
            b = [int(label in r['prediction']) for r in records]
            t = sum(x and y for x,y in zip(a,b))
            f = sum(not x and y for x,y in zip(a,b))
            n = sum(x and not y for x,y in zip(a,b))
            tp, fp, fn = tp+t, fp+f, fn+n
            per_label[label] = {'tp':t, 'fp':f, 'fn':n, 'metrics':_owner_metrics(kind, a, b, allowed)}
        metrics = {'micro_precision':tp/(tp+fp) if tp+fp else None,
                   'micro_recall':tp/(tp+fn) if tp+fn else None,
                   'micro_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                   'subset_accuracy':sum(r['truth'] == r['prediction'] for r in records)/len(records)}
    body = {'schema': 'nlp-lab.model-evaluation@1', 'kind': kind, 'metric_owner': 'ml_lab',
            'corpus_sha256': corpus.corpus_sha256, 'reference_sha256': reference['result_sha256'],
            'predictions_sha256': predictions['result_sha256'], 'config': asdict(config),
            'records': records, 'excluded': excluded, 'metrics': metrics, 'per_label': per_label,
            'confusion': confusion, 'prediction_provenance': predictions['provenance'],
            'unused_prediction_ids': sorted(set(by_id) - {r['record_id'] for r in reference['rows']})}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_model_evaluation(report, corpus, reference, predictions, config=ModelEvaluationConfig()):
    if report != evaluate_model(corpus, reference, predictions, config):
        raise ContractError('Model evaluation differs from source or configuration')
    return report
