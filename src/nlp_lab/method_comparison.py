"""NLP-09I: fixed-holdout comparison of conventional, neural and local LLM classifiers."""
from dataclasses import asdict
import json
from typing import Protocol

from .contracts import (ContractError, EvidenceKind, ProviderDescriptor, _json, _json_digest)
from .experiments import runtime_snapshot
from .modeling_workbench import validate_modeling_configuration, run_modeling_workbench
from .model_evaluation import _owner_metrics
from .runtime import require_local_provider

CAPABILITY = 'nlp-lab.text-classification@1'
REQUEST = 'nlp-lab.llm-classification-request@1'
RESPONSE = 'nlp-lab.llm-classification-response@1'


class LocalClassificationProvider(Protocol):
    """Explicitly supplied local adapter. No discovery or model acquisition is performed."""
    def describe(self) -> ProviderDescriptor: ...
    def classify(self, request: dict) -> dict: ...


def _setup(corpus, config):
    task, options, _, predictors, _, _, spec, decisions, _ = validate_modeling_configuration(corpus, None, config)
    if task != 'classification' or predictors is not None or spec.mode != 'single':
        raise ContractError('Method comparison requires text-only single-label classification')
    return options, spec, {d.record_id: d.labels[0] for d in decisions if d.labels is not None}


def prepare_llm_request(corpus, config, *, example_ids=()):
    """Prepare test inputs and optional explicitly selected training examples without test labels."""
    options, spec, truth = _setup(corpus, config)
    if (not isinstance(example_ids, (tuple, list)) or any(type(i) is not str for i in example_ids)
            or len(set(example_ids)) != len(example_ids) or set(example_ids) - set(options.train_ids)):
        raise ContractError('LLM examples must be distinct training record IDs')
    records = {r.record_id:r for r in corpus.records}
    body = {'schema': REQUEST, 'corpus_sha256': corpus.corpus_sha256,
            'labels': [{'id':l.id, 'name':l.name} for l in spec.labels],
            'examples': [{'record_id':rid, 'text':records[rid].original_text, 'label':truth[rid]}
                         for rid in example_ids],
            'inputs': [{'record_id':rid, 'text':records[rid].original_text,
                        'text_sha256':records[rid].text_sha256} for rid in options.test_ids]}
    return {**body, 'request_sha256': _json_digest(body)}


def _descriptor_data(desc):
    return {**asdict(desc), 'capabilities': list(desc.capabilities), 'evidence_kind': desc.evidence_kind.value}


def _descriptor(value):
    if not isinstance(value, dict) or set(value) != {
            'provider_id', 'provider_version', 'capabilities', 'evidence_kind', 'execution',
            'model_id', 'model_revision', 'model_sha256'} or not isinstance(value['capabilities'], list):
        raise ContractError('Invalid local LLM descriptor')
    try:
        desc = ProviderDescriptor(**{**value, 'capabilities':tuple(value['capabilities']),
                                     'evidence_kind':EvidenceKind(value['evidence_kind'])})
        require_local_provider(desc, CAPABILITY)
    except (ValueError, TypeError, PermissionError) as exc:
        raise ContractError(f'Invalid local LLM descriptor: {exc}') from exc
    if desc.evidence_kind != EvidenceKind.MODEL_INTERPRETATION:
        raise ContractError('LLM descriptor must declare model interpretation evidence')
    if not desc.model_id or not desc.model_revision:
        raise ContractError('Local LLM model identity and revision are required')
    return desc


def validate_llm_response(response, request):
    if (not isinstance(request, dict) or request.get('schema') != REQUEST
            or request.get('request_sha256') != _json_digest({k:v for k,v in request.items()
                                                               if k != 'request_sha256'})):
        raise ContractError('Invalid LLM request checksum')
    if (not isinstance(response, dict) or set(response) != {
            'schema', 'request_sha256', 'provider', 'settings', 'rows'}
            or response['schema'] != RESPONSE or response['request_sha256'] != request['request_sha256']
            or not isinstance(response['settings'], dict) or not isinstance(response['rows'], list)):
        raise ContractError('Invalid or stale LLM response')
    _descriptor(response['provider'])
    _json(response['settings'])
    expected = [r['record_id'] for r in request['inputs']]
    labels = {v['id'] for v in request['labels']}
    if len(response['rows']) != len(expected):
        raise ContractError('LLM response must cover every requested record')
    for row, rid in zip(response['rows'], expected):
        if (not isinstance(row, dict) or set(row) != {'record_id', 'status', 'label'}
                or row['record_id'] != rid or row['status'] not in ('ok', 'abstained', 'failed')
                or (row['status'] == 'ok' and (type(row['label']) is not str or row['label'] not in labels))
                or (row['status'] != 'ok' and row['label'] is not None)):
            raise ContractError('Invalid LLM classification row')
    return response


def run_local_llm(corpus, config, provider: LocalClassificationProvider, *, example_ids=()):
    """Invoke an explicitly supplied trusted local adapter. No implicit provider fallback."""
    request = prepare_llm_request(corpus, config, example_ids=example_ids)
    desc = provider.describe()
    require_local_provider(desc, CAPABILITY)
    _descriptor(_descriptor_data(desc))
    response = provider.classify(json.loads(_json(request)))
    if provider.describe() != desc:
        raise ContractError('Local LLM descriptor changed during inference')
    validate_llm_response(response, request)
    if response['provider'] != _descriptor_data(desc):
        raise ContractError('Local LLM response provider differs from its descriptor')
    return json.loads(_json(response))


def compare_methods(corpus, config, neural, *, llm_response=None, example_ids=(), unavailable='error'):
    """Fit two ML_Lab classifiers and compare on the same holdout as an optional LLM result."""
    options, spec, truth = _setup(corpus, config)
    if (not isinstance(neural, dict) or set(neural) != {'estimator_id', 'parameter_grid'}
            or neural['estimator_id'] != 'mlp' or options.estimator_id == 'mlp'):
        raise ContractError('Choose a conventional baseline and the ML_Lab mlp neural estimator')
    if unavailable not in ('error', 'exclude'):
        raise ContractError('Invalid LLM unavailable policy')
    request = prepare_llm_request(corpus, config, example_ids=example_ids)
    if llm_response is not None:
        validate_llm_response(llm_response, request)
        if unavailable == 'error' and any(r['status'] != 'ok' for r in llm_response['rows']):
            raise ContractError('LLM has unavailable holdout predictions')
    neural_config = json.loads(_json(config))
    neural_config['options']['estimator_id'] = neural['estimator_id']
    neural_config['parameter_grid'] = neural['parameter_grid']
    # Validate both configurations before starting either fit.
    _setup(corpus, neural_config)
    baseline = run_modeling_workbench(corpus, None, config)
    network = run_modeling_workbench(corpus, None, neural_config)

    def predictions(bundle):
        return {p['record_id']:p['label'] for p in bundle['report']['classification']['test_predictions']}

    methods = {'conventional':predictions(baseline), 'neural':predictions(network)}
    test = list(options.test_ids)
    if any(set(p) != set(test) for p in methods.values()):
        raise ContractError('ML_Lab predictions do not cover the fixed holdout')
    excluded = []
    if llm_response is not None:
        llm = {r['record_id']:r['label'] for r in llm_response['rows'] if r['status'] == 'ok'}
        excluded = [r for r in llm_response['rows'] if r['status'] != 'ok']
        if excluded and unavailable == 'error':
            raise ContractError('LLM has unavailable holdout predictions')
        methods['llm'] = llm
        test = [rid for rid in test if rid in llm]
    labels = {l.id for l in spec.labels}
    scores = {}
    for name, mapping in methods.items():
        if set(mapping.values()) - labels:
            raise ContractError('Prediction outside the declared taxonomy')
        scores[name] = (_owner_metrics('single', [truth[r] for r in test],
                                       [mapping[r] for r in test], labels) if test else {})
    body = {'schema': 'nlp-lab.method-comparison@1', 'corpus_sha256': corpus.corpus_sha256,
            'config': config, 'neural': neural, 'example_ids': list(example_ids),
            'llm_request_sha256': request['request_sha256'], 'llm_response': llm_response,
            'unavailable': unavailable, 'excluded': excluded, 'evaluated_ids': test,
            'metrics': scores, 'predictions': methods, 'conventional_result': baseline,
            'neural_result': network, 'runtime': runtime_snapshot(),
            'llm_status': 'evaluated' if llm_response is not None else 'not_supplied'}
    # Detach caller-owned configuration and ensure portable JSON.
    body = json.loads(_json(body))
    return {**body, 'result_sha256': _json_digest(body)}


def validate_method_comparison(report, corpus, config, neural, **options):
    """Full replay explicitly refits both local ML_Lab classifiers."""
    if report != compare_methods(corpus, config, neural, **options):
        raise ContractError('Method comparison differs from replay')
    return report
