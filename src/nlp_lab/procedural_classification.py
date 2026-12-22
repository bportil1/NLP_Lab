"""NLP-05F: classify source-linked action occurrences or whole procedures."""
from dataclasses import replace

from .classification_targets import TargetDecision, build_target_annotations
from .contracts import ContractError, NativeTextRef, _json_digest
from .corpus import TextCorpus, TextRecord
from .procedures import validate_procedural_artifact
from .structured_classification import classify_targets
from .text_classification import TextClassificationConfig
from .count_vectorization import CountVectorizerConfig, fit_count_vectorizer, transform_count_corpus
from .tfidf import TfidfConfig, fit_tfidf, transform_tfidf
from .ml_supervised import SupervisedOptions


def project_classification_units(corpus, procedural, *, unit, review_statuses=('accepted',),
                                 include_ambiguous=False):
    """Project eligible original spans into independent, source-linked text units."""
    validate_procedural_artifact(procedural, corpus)
    if (unit not in ('action', 'procedure') or type(include_ambiguous) is not bool
            or not isinstance(review_statuses, tuple) or not review_statuses
            or any(s not in ('accepted', 'candidate') for s in review_statuses)
            or len(set(review_statuses)) != len(review_statuses)):
        raise ContractError('Invalid procedural classification policy')
    records, links, excluded = [], [], []
    for record, row in zip(corpus.records, procedural['records']):
        if row['analysis_status'] == 'ambiguous' and not include_ambiguous:
            excluded.append({'source_record_id': record.record_id, 'reason': 'ambiguous'})
            continue
        if unit == 'action':
            items = [(a['id'], a['start'], a['end'], a['review_status']) for a in row['actions']
                     if a['review_status'] in review_statuses]
        else:
            items = ([(record.record_id, 0, len(record.original_text), None)]
                     if record.original_text and row['analysis_status'] in ('ok', 'no_match', 'ambiguous')
                     else [])
        if not items:
            excluded.append({'source_record_id': record.record_id, 'reason': 'no_eligible_units'})
        for unit_id, start, end, status in items:
            ref = NativeTextRef('nlp-classification-' + unit, procedural['result_sha256'], unit_id)
            projected = TextRecord.from_text(ref, record.original_text[start:end])
            records.append(projected)
            links.append({'record_id': projected.record_id, 'unit_id': unit_id,
                          'source_record_id': record.record_id, 'source_text_sha256': record.text_sha256,
                          'start': start, 'end': end, 'review_status': status})
    projected = TextCorpus.create('procedural-classification-' + unit, records)
    return projected, links, excluded


def classify_procedural(corpus, procedural, spec, decisions, options, *, unit,
                        parameter_grid, text_config=TextClassificationConfig(),
                        review_statuses=('accepted',), include_ambiguous=False,
                        include_ancestors=False):
    """Train on explicit unit IDs. Decisions and splits use original unit IDs.

    For actions these IDs are action IDs; for procedures they are source
    record IDs. Vocabulary and IDF are fitted only on training units.
    """
    if not isinstance(options, SupervisedOptions) or not isinstance(text_config, TextClassificationConfig):
        raise ContractError('Expected supervised and text classification options')
    projected, links, excluded = project_classification_units(
        corpus, procedural, unit=unit, review_statuses=review_statuses,
        include_ambiguous=include_ambiguous)
    index = {link['unit_id']: link['record_id'] for link in links}
    if len(index) != len(links):
        raise ContractError('Duplicate classification unit IDs')
    if not isinstance(decisions, tuple) or any(not isinstance(d, TargetDecision) for d in decisions):
        raise ContractError('Expected unit target decisions')
    if any(d.record_id not in index for d in decisions):
        raise ContractError('Decision references an ineligible unit')
    if any(rid not in index for rid in options.train_ids + options.test_ids):
        raise ContractError('Split references an ineligible unit')
    source_for = {link['unit_id']: link['source_record_id'] for link in links}
    if {source_for[r] for r in options.train_ids} & {source_for[r] for r in options.test_ids}:
        raise ContractError('Training and test units share a source record')
    mapped = tuple(TargetDecision(index[d.record_id], d.labels, d.reviewer, d.note) for d in decisions)
    annotations = build_target_annotations(projected, spec, mapped)
    mapped_options = replace(options, train_ids=tuple(index[r] for r in options.train_ids),
                             test_ids=tuple(index[r] for r in options.test_ids))
    by_id = {r.record_id: r for r in projected.records}
    train = TextCorpus.create('procedural-classification-training',
                              [by_id[r] for r in mapped_options.train_ids])
    if text_config.representation == 'count':
        model = fit_count_vectorizer(train, CountVectorizerConfig(
            min_document_frequency=text_config.min_document_frequency))
        vectors = transform_count_corpus(projected, model)
    else:
        model = fit_tfidf(train, TfidfConfig(min_document_frequency=text_config.min_document_frequency))
        vectors = transform_tfidf(projected, model)
    result = classify_targets(projected, vectors, annotations, spec, mapped, mapped_options,
                              parameter_grid=parameter_grid, include_ancestors=include_ancestors)
    reverse = {link['record_id']: link for link in links}
    predictions = result.get('predictions', result.get('test_predictions', []))
    body = {'schema': 'nlp-lab.procedural-classification@1', 'unit': unit,
            'corpus_sha256': corpus.corpus_sha256, 'procedural_sha256': procedural['result_sha256'],
            'projected_corpus_sha256': projected.corpus_sha256,
            'training_corpus_sha256': train.corpus_sha256,
            'policy': {'review_statuses': list(review_statuses), 'include_ambiguous': include_ambiguous,
                       'include_ancestors': include_ancestors,
                       'representation': text_config.representation,
                       'min_document_frequency': text_config.min_document_frequency},
            'links': links, 'excluded': excluded, 'text_model': model, 'classification': result,
            'predictions': [{**reverse[p['record_id']], 'prediction': p} for p in predictions]}
    return {**body, 'result_sha256': _json_digest(body)}
