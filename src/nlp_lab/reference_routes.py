"""Local reference dataset operations. The browser retains the draft."""
from .contracts import ContractError
from .reference_datasets import (parse_reference_spec, create_reference_dataset,
    validate_reference_dataset, append_reference_event, reference_record_details, reference_projection)
from .segmentation_evaluation import (SegmentationEvaluationConfig, parse_candidate_config,
                                      run_segmentation_evaluation)

ROUTES = frozenset('/api/references/' + op for op in ('create', 'validate', 'append', 'inspect', 'project', 'evaluate'))


def handle_reference(server, path, data):
    with server.corpus_lock:
        view = server.corpus_view
    if view is None or not isinstance(data, dict) or data.get('corpus_sha256') != view.corpus.corpus_sha256:
        raise ContractError('Corpus missing or revision changed')
    corpus = view.corpus
    keys = set(data)
    base = {'corpus_sha256'}
    if path == '/api/references/create' and keys == base | {'spec', 'record_ids'}:
        ids = data['record_ids']
        if ids == 'all':
            ids = tuple(r.record_id for r in corpus.records)
        result = create_reference_dataset(corpus, parse_reference_spec(data['spec']), ids)
    elif path == '/api/references/validate' and keys == base | {'dataset'}:
        dataset = validate_reference_dataset(data['dataset'], corpus)
        result = {'result_sha256': dataset['result_sha256'], 'record_count': len(dataset['rows'])}
    elif path == '/api/references/append' and keys == base | {'dataset', 'event'}:
        event = data['event']
        if (not isinstance(event, dict) or set(event) != {
                'record_id', 'reviewer', 'role', 'state', 'value', 'note', 'supersedes', 'evidence_event_ids'}
                or not isinstance(event['evidence_event_ids'], list)):
            raise ContractError('Invalid reference event')
        result = append_reference_event(data['dataset'], corpus, **{
            **event, 'evidence_event_ids': tuple(event['evidence_event_ids'])})
    elif path == '/api/references/inspect' and keys == base | {'dataset', 'record_id'}:
        result = reference_record_details(data['dataset'], corpus, data['record_id'])
    elif path == '/api/references/project' and keys == base | {'dataset', 'require_complete'}:
        result = reference_projection(data['dataset'], corpus, require_complete=data['require_complete'])
    elif path == '/api/references/evaluate' and keys == base | {'dataset', 'candidate', 'options'}:
        options = data['options']
        if not isinstance(options, dict) or set(options) != {'reference_label', 'boundary_tolerance', 'incomplete'}:
            raise ContractError('Invalid segmentation evaluation options')
        result = run_segmentation_evaluation(corpus, data['dataset'], parse_candidate_config(data['candidate']),
                                             SegmentationEvaluationConfig(**options))
    else:
        raise ContractError('Invalid reference dataset request')
    with server.corpus_lock:
        if server.corpus_view is not view:
            raise ContractError('Corpus changed during reference operation')
    return result
