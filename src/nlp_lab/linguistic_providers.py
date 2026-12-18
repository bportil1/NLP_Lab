"""NLP-04A: replaceable, explicit local linguistic-provider execution contracts.

This is a strict boundary, not a tokenizer, parser, model loader, plugin importer,
network sandbox or endorsement of provider-generated linguistic predictions.
Providers are caller-supplied objects; this module neither discovers nor installs
any implementations. The caller is responsible for trusting local provider code.
"""
from __future__ import annotations

from math import isfinite
from typing import Any, Protocol, runtime_checkable

from .contracts import (ContractError, EvidenceKind, MethodProvenance,
                        ProviderDescriptor, ResultStatus, _id, _json, _json_digest)
from .corpus import TextCorpus
from .runtime import require_local_provider

REQUEST_SCHEMA = 'nlp-lab.linguistic-request@1'
RESPONSE_SCHEMA = 'nlp-lab.linguistic-provider-response@1'
RESULT_SCHEMA = 'nlp-lab.linguistic-analysis@1'

# Deliberate scopes, not claims that any implementation or model is installed.
CAPABILITIES = frozenset({
    'nlp-lab.pos-tag@1',
    'nlp-lab.dependency-parse@1',
    'nlp-lab.phrase-extract@1',
    'nlp-lab.ner@1',
    'nlp-lab.domain-ner@1',
    'nlp-lab.context-expression@1',
})
_DESCRIPTOR_FIELDS = frozenset({
    'provider_id', 'provider_version', 'capabilities', 'evidence_kind',
    'execution', 'model_id', 'model_revision', 'model_sha256',
})
_ANALYSIS_STATUSES = frozenset({'ok', 'no_match', 'unsupported', 'failed'})
_MISSING = frozenset({ResultStatus.ABSENT, ResultStatus.NULL})


@runtime_checkable
class LinguisticProvider(Protocol):
    """Caller-supplied *local* provider for a declared versioned capability.

    analyze receives a JSON-compatible request containing only observed records.
    It returns a JSON-compatible response; no implicit files or network access.
    Its own implementation must honor the caller's offline/security policy.
    """
    def describe(self) -> ProviderDescriptor: ...
    def analyze(self, request: dict[str, Any]) -> dict[str, Any]: ...


def _descriptor(provider: LinguisticProvider) -> ProviderDescriptor:
    if not callable(getattr(provider, 'describe', None)) or not callable(getattr(provider, 'analyze', None)):
        raise ContractError('Linguistic provider must implement describe and analyze')
    description = provider.describe()
    if not isinstance(description, ProviderDescriptor):
        raise ContractError('Provider must return a validated ProviderDescriptor')
    if not CAPABILITIES.intersection(description.capabilities):
        raise ContractError('Provider declares no supported linguistic capability')
    return description


def _descriptor_data(desc: ProviderDescriptor) -> dict[str, Any]:
    return {'provider_id': desc.provider_id, 'provider_version': desc.provider_version,
            'capabilities': list(desc.capabilities), 'evidence_kind': desc.evidence_kind.value,
            'execution': desc.execution, 'model_id': desc.model_id,
            'model_revision': desc.model_revision, 'model_sha256': desc.model_sha256}


def _read_descriptor(value: Any) -> ProviderDescriptor:
    if not isinstance(value, dict) or set(value) != _DESCRIPTOR_FIELDS:
        raise ContractError('Invalid linguistic provider descriptor fields')
    try:
        desc = ProviderDescriptor(value['provider_id'], value['provider_version'],
                                  tuple(value['capabilities']), EvidenceKind(value['evidence_kind']),
                                  execution=value['execution'], model_id=value['model_id'],
                                  model_revision=value['model_revision'], model_sha256=value['model_sha256'])
    except (ValueError, TypeError, KeyError) as exc:
        raise ContractError('Invalid linguistic provider descriptor') from exc
    return desc


class LinguisticProviderRegistry:
    """Per-caller explicit registry. No global state, fallback or auto-discovery.

    Replace a provider by creating a fresh registry, not silently overwriting
    a provider ID on the current registry. IDs are unique across versions.
    """
    def __init__(self):
        self._providers: dict[str, tuple[LinguisticProvider, ProviderDescriptor]] = {}

    def register(self, provider: LinguisticProvider) -> ProviderDescriptor:
        description = _descriptor(provider)
        if description.provider_id in self._providers:
            raise ContractError('Provider already registered; replacement must be explicit')
        # This registry is local-only; external providers need their own guarded
        # workflow and are deliberately not accepted in this first contract.
        if description.execution != 'local':
            raise ContractError('External linguistic providers cannot be registered locally')
        self._providers[description.provider_id] = (provider, description)
        return description

    def descriptors(self) -> tuple[ProviderDescriptor, ...]:
        return tuple(self._providers[key][1] for key in sorted(self._providers))

    def resolve(self, provider_id: str, capability: str) -> LinguisticProvider:
        _id(provider_id, 'provider_id')
        _capability(capability)
        if provider_id not in self._providers:
            raise ContractError('Requested linguistic provider is not registered')
        provider, pinned = self._providers[provider_id]
        if _descriptor(provider) != pinned:
            raise ContractError('Registered provider descriptor changed; explicitly re-register')
        require_local_provider(pinned, capability)
        return provider


def _capability(capability: str) -> str:
    if not isinstance(capability, str) or capability not in CAPABILITIES:
        raise ContractError('Unsupported or unversioned linguistic capability')
    return capability


def _settings(settings: Any) -> dict[str, Any]:
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise ContractError('Linguistic settings must be a JSON object')
    # Roundtrip guarantees that the returned configuration is independent of
    # user-owned mutable objects and contains no unsupported JSON values.
    import json
    return json.loads(_json(settings))


def prepare_linguistic_request(corpus: TextCorpus, capability: str, *, settings=None) -> dict[str, Any]:
    """Prepare a detached request (no provider invocation or hidden source I/O).

    Only observed text is passed to a provider. Missing records are accounted
    for by NLP_Lab during result assembly; they never become empty strings.
    """
    if not isinstance(corpus, TextCorpus):
        raise ContractError('A validated TextCorpus is required')
    _capability(capability)
    request = {
        'schema': REQUEST_SCHEMA, 'corpus_id': corpus.corpus_id,
        'corpus_sha256': corpus.corpus_sha256,
        'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
        'capability': capability, 'settings': _settings(settings),
        'records': [
            {'record_id': record.record_id, 'text_sha256': record.text_sha256,
             'source_status': record.status.value, 'text': record.original_text}
            for record in corpus.records if record.status not in _MISSING
        ],
    }
    request['request_sha256'] = _json_digest(request)
    return request


def _json_object(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise ContractError(f'{name} must be a JSON object')
    _json(value)
    return value


def _score(value: Any, name: str) -> None:
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
        raise ContractError(f'{name} must be a finite score between zero and one')


def _annotations(annotations: Any, text: str) -> set[str]:
    if not isinstance(annotations, list):
        raise ContractError('Annotations must be a list')
    seen = set()
    for item in annotations:
        _json_object(item, 'annotation')
        if set(item) - {'id', 'start', 'end', 'label', 'score', 'attributes', 'text'}:
            raise ContractError('Unexpected annotation fields')
        aid = _id(item.get('id'), 'annotation.id')
        label = _id(item.get('label'), 'annotation.label')
        if label != label.strip():
            raise ContractError('Annotation label must be trimmed')
        start, end = item.get('start'), item.get('end')
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ContractError('Annotation span is outside the original source text')
        if aid in seen:
            raise ContractError('Duplicate annotation identity in record')
        seen.add(aid)
        if 'text' in item and item['text'] != text[start:end]:
            raise ContractError('Annotation text does not match original source span')
        if 'score' in item:
            _score(item['score'], 'Annotation score')
        if 'attributes' in item:
            _json_object(item['attributes'], 'Annotation attributes')
    return seen


def _relations(relations: Any, annotations: set[str]) -> None:
    if not isinstance(relations, list):
        raise ContractError('Relations must be a list')
    for item in relations:
        _json_object(item, 'relation')
        if set(item) - {'source_id', 'target_id', 'label', 'score', 'attributes'}:
            raise ContractError('Unexpected relation fields')
        source = _id(item.get('source_id'), 'relation.source_id')
        target = item.get('target_id')
        label = _id(item.get('label'), 'relation.label')
        if source not in annotations or (target is not None and target not in annotations):
            raise ContractError('Relation references an unknown local annotation')
        if source == target:
            raise ContractError('Self-referential linguistic relation')
        if label != label.strip():
            raise ContractError('Relation label must be trimmed')
        if 'score' in item:
            _score(item['score'], 'Relation score')
        if 'attributes' in item:
            _json_object(item['attributes'], 'Relation attributes')


def _validate_response(response: Any, request: dict, corpus: TextCorpus) -> dict:
    _json_object(response, 'Linguistic provider response')
    if response.get('schema') != RESPONSE_SCHEMA or response.get('request_sha256') != request['request_sha256']:
        raise ContractError('Provider response schema or request digest mismatch')
    if set(response) != {'schema', 'request_sha256', 'records'} or not isinstance(response['records'], list):
        raise ContractError('Unexpected linguistic provider response fields')
    expected = {r.record_id: r for r in corpus.records if r.status not in _MISSING}
    if len(response['records']) != len(expected):
        raise ContractError('Provider must return exactly one result per observed source record')
    by_id = {}
    for row in response['records']:
        _json_object(row, 'Provider result row')
        if set(row) - {'record_id', 'text_sha256', 'status', 'annotations', 'relations', 'details'}:
            raise ContractError('Unexpected linguistic result row fields')
        rid = _id(row.get('record_id'), 'record_id')
        if rid not in expected or rid in by_id:
            raise ContractError('Unknown or duplicate provider result record identity')
        record = expected[rid]
        if row.get('text_sha256') != record.text_sha256:
            raise ContractError('Provider result is not bound to exact original text')
        if row.get('status') not in _ANALYSIS_STATUSES:
            raise ContractError('Unknown linguistic analysis status')
        ids = _annotations(row.get('annotations'), record.original_text)
        _relations(row.get('relations'), ids)
        if row['status'] != 'ok' and (row['annotations'] or row['relations']):
            raise ContractError('Unsuccessful provider rows cannot contain results')
        if 'details' in row and (row['status'] not in ('failed', 'unsupported')
                                 or not isinstance(row['details'], str)):
            raise ContractError('Details are only valid for failed or unsupported results')
        by_id[rid] = row
    return by_id


def analyze_linguistic_corpus(corpus: TextCorpus, provider: LinguisticProvider, *,
                              capability: str, settings=None) -> dict:
    """Explicitly invoke one already supplied local provider, without fallback.

    Structural validation proves span and source binding, *not* correctness or
    calibration of the provider's linguistic interpretation. No hidden imports,
    model discovery, installation, network access or source-file writes occur.
    """
    descriptor = _descriptor(provider)
    _capability(capability)
    require_local_provider(descriptor, capability)
    request = prepare_linguistic_request(corpus, capability, settings=settings)
    method = MethodProvenance.create(descriptor, capability, request['settings'])
    response = provider.analyze(request)
    if request['request_sha256'] != _json_digest({k: v for k, v in request.items() if k != 'request_sha256'}):
        raise ContractError('Provider mutated its pinned analysis request')
    if _descriptor(provider) != descriptor:
        raise ContractError('Provider descriptor changed during analysis')
    by_id = _validate_response(response, request, corpus)
    rows = []
    for record in corpus.records:
        if record.status in _MISSING:
            rows.append({'record_id': record.record_id, 'text_sha256': None,
                         'source_status': record.status.value,
                         'analysis_status': ResultStatus.NOT_PROCESSED.value,
                         'annotations': None, 'relations': None})
        else:
            row = by_id[record.record_id]
            output = {'record_id': record.record_id, 'text_sha256': record.text_sha256,
                      'source_status': record.status.value,
                      'analysis_status': row['status'],
                      'annotations': row['annotations'], 'relations': row['relations']}
            if 'details' in row:
                output['details'] = row['details']
            rows.append(output)
    # Roundtrip isolates provider-returned mutable dictionaries from the result.
    import json
    artifact = {'schema': RESULT_SCHEMA, 'corpus_id': corpus.corpus_id,
                'corpus_sha256': corpus.corpus_sha256,
                'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
                'method': {'provider': _descriptor_data(descriptor), 'capability': method.capability,
                           'settings_json': method.settings_json},
                'request_sha256': request['request_sha256'], 'rows': rows}
    artifact = json.loads(_json(artifact))
    artifact['result_sha256'] = _json_digest(artifact)
    return artifact


def validate_linguistic_result(result: dict, corpus: TextCorpus, *,
                               expected_provider: ProviderDescriptor | None = None,
                               expected_capability: str | None = None) -> dict:
    """Verify checksum, model declaration, source revision, statuses and spans.

    Cannot attest that an untrusted provider actually performed the stated NLP
    analysis or that its predicted labels are scientifically correct.
    """
    _json_object(result, 'Linguistic analysis result')
    if not isinstance(corpus, TextCorpus) or result.get('schema') != RESULT_SCHEMA:
        raise ContractError('Expected linguistic analysis and validated source corpus')
    if set(result) != {'schema', 'corpus_id', 'corpus_sha256', 'selection_sha256',
                       'method', 'request_sha256', 'rows', 'result_sha256'}:
        raise ContractError('Unexpected linguistic analysis artifact fields')
    if result['result_sha256'] != _json_digest({k: v for k, v in result.items() if k != 'result_sha256'}):
        raise ContractError('Linguistic analysis integrity checksum mismatch')
    if result['corpus_id'] != corpus.corpus_id or result['corpus_sha256'] != corpus.corpus_sha256 or result['selection_sha256'] != (corpus.selection.selection_sha256 if corpus.selection else None):
        raise ContractError('Linguistic result belongs to another corpus revision')
    method = result['method']
    if not isinstance(method, dict) or set(method) != {'provider', 'capability', 'settings_json'}:
        raise ContractError('Invalid linguistic method provenance')
    desc = _read_descriptor(method['provider'])
    cap = _capability(method['capability'])
    provenance = MethodProvenance(desc, cap, method['settings_json'])
    if desc.execution != 'local':
        raise ContractError('External provenance is not supported by this contract')
    if expected_provider is not None and desc != expected_provider:
        raise ContractError('Linguistic provider or model revision changed')
    if expected_capability is not None and cap != expected_capability:
        raise ContractError('Linguistic capability mismatch')
    import json
    source_request = prepare_linguistic_request(corpus, cap, settings=json.loads(provenance.settings_json))
    if source_request['request_sha256'] != result['request_sha256']:
        raise ContractError('Linguistic source request changed')
    if not isinstance(result['rows'], list) or len(result['rows']) != len(corpus.records):
        raise ContractError('Linguistic result must cover every source record')
    for row, record in zip(result['rows'], corpus.records):
        _json_object(row, 'Linguistic result row')
        if set(row) - {'record_id', 'text_sha256', 'source_status', 'analysis_status',
                       'annotations', 'relations', 'details'}:
            raise ContractError('Unexpected linguistic analysis row fields')
        if row.get('record_id') != record.record_id or row.get('text_sha256') != record.text_sha256 or row.get('source_status') != record.status.value:
            raise ContractError('Linguistic row is not bound to original record')
        if record.status in _MISSING:
            if (row.get('analysis_status') != ResultStatus.NOT_PROCESSED.value
                    or row.get('annotations') is not None or row.get('relations') is not None
                    or 'details' in row):
                raise ContractError('Missing source must remain unprocessed')
        else:
            if row.get('analysis_status') not in _ANALYSIS_STATUSES:
                raise ContractError('Invalid linguistic analysis status')
            ids = _annotations(row.get('annotations'), record.original_text)
            _relations(row.get('relations'), ids)
            if row['analysis_status'] != 'ok' and (row['annotations'] or row['relations']):
                raise ContractError('Unsuccessful rows must have no annotations')
            if 'details' in row and (row['analysis_status'] not in ('failed', 'unsupported')
                                     or not isinstance(row['details'], str)):
                raise ContractError('Invalid linguistic failure details')
    return result
