"""Local reference dataset operations. The browser retains the draft."""
from dataclasses import fields
from .contracts import ContractError
from .model_evaluation import (parse_model_evaluation_config, import_ml_predictions,
    validate_evaluation_predictions, evaluate_model, SCHEMA as PREDICTION_SCHEMA)
from .procedure_evaluation import parse_procedure_evaluation_config, evaluate_procedure
from .equivalence_evaluation import (parse_normalization_config, parse_equivalence_config,
    evaluate_normalization, build_equivalence_reference, evaluate_equivalence)
from .embeddings import LocalWordEmbeddingProvider
from .extraction_evaluation import (ExtractionEvaluationConfig, evaluate_entity_extraction,
                                    evaluate_action_extraction)
from .named_entities import LocalRuleNERProvider, recognize_entities
from .action_extraction import ActionExtractionConfig, extract_action_candidates
from .reference_datasets import (parse_reference_spec, create_reference_dataset,
    validate_reference_dataset, append_reference_event, reference_record_details, reference_projection)
from .segmentation_evaluation import (SegmentationEvaluationConfig, parse_candidate_config,
                                      run_segmentation_evaluation)

ROUTES = frozenset('/api/references/' + op for op in ('create', 'validate', 'append', 'inspect', 'project', 'evaluate', 'evaluate-extraction', 'evaluate-normalization', 'evaluate-equivalence', 'evaluate-procedure', 'evaluate-model'))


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
    elif path == '/api/references/evaluate-model' and keys == base | {'dataset', 'predictions', 'config'}:
        predictions = data['predictions']
        if isinstance(predictions, dict) and predictions.get('schema') == PREDICTION_SCHEMA:
            validate_evaluation_predictions(predictions, corpus)
        else:
            predictions = import_ml_predictions(corpus, predictions)
        result = evaluate_model(corpus, data['dataset'], predictions, parse_model_evaluation_config(data['config']))
    elif path == '/api/references/evaluate-procedure' and keys == base | {'reference', 'candidate', 'config'}:
        result = evaluate_procedure(corpus, data['reference'], data['candidate'],
                                    parse_procedure_evaluation_config(data['config']))
    elif path == '/api/references/evaluate-normalization' and keys == base | {'dataset', 'config', 'incomplete'}:
        result = evaluate_normalization(corpus, data['dataset'], parse_normalization_config(data['config']),
                                        incomplete=data['incomplete'])
    elif path == '/api/references/evaluate-equivalence' and keys == base | {'pairs', 'config', 'vectors'}:
        config = parse_equivalence_config(data['config'])
        provider = LocalWordEmbeddingProvider(data['vectors']) if data['vectors'] is not None else None
        result = evaluate_equivalence(corpus, build_equivalence_reference(corpus, data['pairs']),
                                      config, provider=provider)
    elif path == '/api/references/evaluate-extraction' and keys == base | {'dataset', 'candidate', 'options'}:
        candidate, options = data['candidate'], data['options']
        if (not isinstance(candidate, dict) or set(candidate) != {'kind', 'options'}
                or not isinstance(candidate['options'], dict) or not isinstance(options, dict)
                or set(options) - {f.name for f in fields(ExtractionEvaluationConfig)}):
            raise ContractError('Invalid extraction evaluation request')
        try:
            config = ExtractionEvaluationConfig(**options)
            settings = candidate['options']
            if candidate['kind'] == 'entities':
                if set(settings) - {'gazetteer', 'case_sensitive', 'pattern_labels', 'language'}:
                    raise ContractError('Invalid entity candidate settings')
                provider = LocalRuleNERProvider(gazetteer=settings.get('gazetteer'),
                                                case_sensitive=settings.get('case_sensitive', False))
                candidate_result = recognize_entities(corpus, provider, settings={
                    k: v for k, v in settings.items() if k in ('pattern_labels', 'language')})
                result = evaluate_entity_extraction(corpus, data['dataset'], candidate_result, config)
            elif candidate['kind'] == 'actions':
                if set(settings) - {f.name for f in fields(ActionExtractionConfig)}:
                    raise ContractError('Invalid action candidate settings')
                settings = dict(settings)
                if not isinstance(settings.get('action_verbs'), list):
                    raise ContractError('action_verbs must be an array')
                settings['action_verbs'] = tuple(settings['action_verbs'])
                candidate_result = extract_action_candidates(corpus, ActionExtractionConfig(**settings))
                result = evaluate_action_extraction(corpus, data['dataset'], candidate_result, config)
            else:
                raise ContractError('Unknown extraction candidate kind')
        except (TypeError, ValueError) as exc:
            raise ContractError(f'Invalid extraction settings: {exc}') from exc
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
