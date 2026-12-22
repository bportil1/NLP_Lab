"""NLP-05D: multilabel binary relevance and explicit hierarchical targets."""
from .classification_targets import TargetLabel, TargetSpec, TargetDecision, validate_target_annotations
from .contracts import ContractError, _json_digest
from .ml_supervised import SupervisedOptions, run_ml_supervised
from .feature_transfer import _numeric_features


def classify_targets(corpus, vectors, annotations, spec, decisions, options, *,
                     parameter_grid, include_ancestors=False):
    """Run single-label classification or independent binary models per label.

    Hierarchical expansion applies to target annotations only. Predictions
    remain independent and may violate the hierarchy; violations are reported.
    """
    if type(include_ancestors) is not bool:
        raise ContractError('include_ancestors must be boolean')
    if not isinstance(options, SupervisedOptions):
        raise ContractError('Expected SupervisedOptions')
    validate_target_annotations(annotations, corpus, spec, decisions)
    if spec.mode == 'single':
        if include_ancestors:
            raise ContractError('Ancestor expansion requires multilabel targets')
        return run_ml_supervised(corpus, vectors, annotations, spec, decisions, options,
                                 parameter_grid=parameter_grid)
    width, get_entries = _numeric_features(vectors)
    if (vectors.get('corpus_id') != corpus.corpus_id
            or vectors.get('corpus_sha256') != corpus.corpus_sha256
            or vectors.get('selection_sha256') != (corpus.selection.selection_sha256 if corpus.selection else None)):
        raise ContractError('Features are not pinned to this corpus')
    rows = {r['record_id']: r for r in vectors['rows']}
    if set(rows) != {r.record_id for r in corpus.records}:
        raise ContractError('Feature record IDs differ')
    for record in corpus.records:
        if (rows[record.record_id].get('text_sha256') != record.text_sha256
                or rows[record.record_id].get('status') != record.status.value):
            raise ContractError('Feature source identity differs')
    selected_ids = options.train_ids + options.test_ids
    if len(selected_ids) * width > options.max_dense_cells:
        raise ContractError('Structured input exceeds caller-selected dense budget')
    if any(rid not in rows or get_entries(rows[rid])[0] is None for rid in selected_ids):
        raise ContractError('Selected split contains missing features')
    parents = {label.id:set(label.parents) for label in spec.labels}
    def closure(labels):
        found = set(labels)
        pending = list(labels)
        while pending:
            for parent in parents[pending.pop()]:
                if parent not in found:
                    found.add(parent); pending.append(parent)
        return found
    selected = set(options.train_ids) | set(options.test_ids)
    known = {d.record_id:d for d in decisions}
    if any(rid not in known or known[rid].labels is None for rid in selected):
        raise ContractError('Selected records require reviewed multilabel targets')
    truth = {rid: (closure(d.labels) if include_ancestors else set(d.labels))
             for rid,d in known.items() if d.labels is not None}
    binary_spec = TargetSpec(spec.id + ':binary', (TargetLabel('negative', 'Negative'),
                                                  TargetLabel('positive', 'Positive')))
    models, predicted = [], {rid:set() for rid in options.test_ids}
    for label in spec.labels:
        binary = tuple(TargetDecision(d.record_id,
            None if d.labels is None else ('positive' if label.id in truth[d.record_id] else 'negative',),
            d.reviewer, d.note) for d in decisions)
        train_values = {label.id in truth[rid] for rid in options.train_ids}
        if len(train_values) == 1:
            constant = next(iter(train_values))
            predictions = {rid: constant for rid in options.test_ids}
            model = {'kind': 'constant', 'positive': constant}
        else:
            from .classification_targets import build_target_annotations
            target = build_target_annotations(corpus, binary_spec, binary)
            result = run_ml_supervised(corpus, vectors, target, binary_spec, binary, options,
                                       parameter_grid=parameter_grid)
            predictions = {p['record_id']: p['label'] == 'positive' for p in result['test_predictions']}
            model = {'kind': 'binary', 'result': result}
        for rid, positive in predictions.items():
            if positive:
                predicted[rid].add(label.id)
        tp = sum(predictions[r] and label.id in truth[r] for r in options.test_ids)
        fp = sum(predictions[r] and label.id not in truth[r] for r in options.test_ids)
        fn = sum(not predictions[r] and label.id in truth[r] for r in options.test_ids)
        models.append({'label': label.id, 'model': model, 'tp': tp, 'fp': fp, 'fn': fn,
                       'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None})
    violations = [{'record_id': rid, 'child': child, 'parent': parent}
                  for rid, labels in predicted.items() for child in sorted(labels)
                  for parent in sorted(parents[child] - labels)]
    tp, fp, fn = (sum(m[k] for m in models) for k in ('tp','fp','fn'))
    body = {'schema': 'nlp-lab.structured-classification@1', 'corpus_sha256': corpus.corpus_sha256,
            'vectors_sha256': vectors['result_sha256'], 'annotations_sha256': annotations['result_sha256'],
            'include_ancestors': include_ancestors, 'models': models, 'hierarchy_violations': violations,
            'predictions': [{'record_id': rid, 'labels': sorted(predicted[rid]),
                             'truth': sorted(truth[rid])} for rid in options.test_ids],
            'micro_f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    return {**body, 'result_sha256': _json_digest(body)}
