"""NLP-07A: source-bound procedural/action *representation* contracts.

No action extraction, normalization, execution-order inference, classification,
file I/O, provider invocation or graph rendering occurs in this module. All
annotations and semantic claims must be supplied explicitly by a caller.
"""
from __future__ import annotations

import json
from typing import Any

from .contracts import ContractError, EvidenceKind, ResultStatus, _id, _json, _json_digest
from .corpus import TextCorpus, TextRecord

PROCEDURE_SCHEMA = 'nlp-lab.procedures@1'
ACTION_ID_SCHEMA = 'nlp-lab.action-id@1'
ARGUMENT_ID_SCHEMA = 'nlp-lab.action-argument-id@1'
RELATION_ID_SCHEMA = 'nlp-lab.action-relation-id@1'

_INTERPRETATION = {
    'polarity': frozenset({'unknown', 'affirmed', 'negated'}),
    'activity': frozenset({'unknown', 'planned', 'attempted', 'performed', 'not_performed'}),
    'outcome': frozenset({'unknown', 'success', 'failure', 'partial'}),
    'conditionality': frozenset({'unknown', 'conditional', 'unconditional'}),
}
_REVIEW = frozenset({'candidate', 'accepted', 'rejected', 'needs_review'})
_ROLES = frozenset({'actor', 'action', 'object', 'target', 'parameter', 'quantity',
                    'unit', 'condition', 'outcome', 'location', 'time', 'other'})
_RELATIONS = frozenset({'precedes', 'follows', 'concurrent', 'unordered',
                        'alternative', 'repeats', 'conditional_on', 'references'})
_ANALYSIS = frozenset({'ok', 'ambiguous', 'no_match', 'not_processed', 'unsupported', 'failed'})
_MISSING = frozenset({ResultStatus.NULL, ResultStatus.ABSENT})


def _keys(value: Any, required: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != required:
        raise ContractError(f'{label} has unexpected or missing fields')
    return value


def _enum(value: Any, choices: frozenset[str], label: str) -> str:
    if type(value) is not str or value not in choices:
        raise ContractError(f'Invalid {label}')
    return value


def _evidence(value: Any) -> str:
    if type(value) is not str or value not in {item.value for item in EvidenceKind}:
        raise ContractError('Evidence kind must be explicitly declared')
    return value


def _span(record: TextRecord, start: Any, end: Any, text: Any, *, label: str) -> None:
    original = record.original_text
    if (original is None or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(original) or type(text) is not str
            or original[start:end] != text):
        raise ContractError(f'{label} is not an exact nonempty original-source span')


def _interpretation(value: Any) -> None:
    _keys(value, set(_INTERPRETATION), 'action interpretation')
    for key, choices in _INTERPRETATION.items():
        _enum(value[key], choices, f'action interpretation.{key}')


def _argument(record: TextRecord, value: Any) -> str:
    _keys(value, {'id', 'role', 'start', 'end', 'text', 'normalized_value', 'unit',
                  'evidence_kind'}, 'action argument')
    argument_id = _id(value['id'], 'argument.id')
    _enum(value['role'], _ROLES, 'argument.role')
    _span(record, value['start'], value['end'], value['text'], label='Argument')
    if value['normalized_value'] is not None and type(value['normalized_value']) not in (str, int, float, bool):
        raise ContractError('Normalized value must be an explicit JSON scalar or null')
    if value['unit'] is not None:
        _id(value['unit'], 'argument.unit')
    _evidence(value['evidence_kind'])
    return argument_id


def _action(record: TextRecord, value: Any) -> str:
    _keys(value, {'id', 'start', 'end', 'text', 'evidence_kind', 'review_status',
                  'canonical_id', 'interpretation', 'arguments'}, 'action')
    action_id = _id(value['id'], 'action.id')
    _span(record, value['start'], value['end'], value['text'], label='Action')
    _evidence(value['evidence_kind'])
    _enum(value['review_status'], _REVIEW, 'action.review_status')
    if value['canonical_id'] is not None:
        _id(value['canonical_id'], 'action.canonical_id')
    _interpretation(value['interpretation'])
    arguments = value['arguments']
    if not isinstance(arguments, list):
        raise ContractError('Action arguments must be an ordered list')
    seen: set[str] = set()
    for item in arguments:
        argument_id = _argument(record, item)
        if argument_id in seen:
            raise ContractError('Duplicate argument ID within an action')
        seen.add(argument_id)
    return action_id


def _relation(record: TextRecord, value: Any, action_ids: set[str]) -> str:
    _keys(value, {'id', 'source_id', 'target_id', 'kind', 'evidence_kind',
                  'review_status', 'evidence'}, 'action relation')
    relation_id = _id(value['id'], 'relation.id')
    source = _id(value['source_id'], 'relation.source_id')
    target = _id(value['target_id'], 'relation.target_id')
    if source not in action_ids or target not in action_ids or source == target:
        raise ContractError('Relation requires two distinct actions in its source record')
    _enum(value['kind'], _RELATIONS, 'relation.kind')
    _evidence(value['evidence_kind'])
    _enum(value['review_status'], _REVIEW, 'relation.review_status')
    if value['evidence'] is not None:
        _keys(value['evidence'], {'start', 'end', 'text'}, 'relation evidence')
        ev = value['evidence']
        _span(record, ev['start'], ev['end'], ev['text'], label='Relation evidence')
    return relation_id


def _validate_row(record: TextRecord, row: Any, action_ids_global: set[str],
                  relation_ids_global: set[str], argument_ids_global: set[str]) -> None:
    _keys(row, {'record_id', 'source_status', 'source_text_sha256',
                'analysis_status', 'actions', 'relations'}, 'procedure record')
    if (row['record_id'] != record.record_id
            or row['source_status'] != record.status.value
            or row['source_text_sha256'] != record.text_sha256):
        raise ContractError('Procedure record is not bound to the selected original input')
    analysis = _enum(row['analysis_status'], _ANALYSIS | frozenset({'null', 'absent', 'empty'}),
                     'analysis_status')
    actions, relations = row['actions'], row['relations']
    if not isinstance(actions, list) or not isinstance(relations, list):
        raise ContractError('Actions and relations must be ordered arrays')
    if record.status in _MISSING:
        if analysis != record.status.value or actions or relations:
            raise ContractError('Missing source records cannot contain actions')
    elif record.status == ResultStatus.EMPTY:
        if analysis != 'empty' or actions or relations:
            raise ContractError('Observed empty source cannot contain actions')
    elif (analysis in ('absent', 'null', 'empty')
          or (analysis in ('not_processed', 'unsupported', 'failed', 'no_match') and (actions or relations))
          or (analysis == 'ok' and not actions)):
        raise ContractError('Analysis status contradicts source or action presence')
    local: set[str] = set()
    for value in actions:
        action_id = _action(record, value)
        if action_id in action_ids_global or action_id in local:
            raise ContractError('Duplicate action ID across the procedural artifact')
        local.add(action_id)
        action_ids_global.add(action_id)
        for argument in value['arguments']:
            argument_id = argument['id']
            if argument_id in argument_ids_global:
                raise ContractError('Duplicate argument ID across the procedural artifact')
            argument_ids_global.add(argument_id)
    for value in relations:
        relation_id = _relation(record, value, local)
        if relation_id in relation_ids_global:
            raise ContractError('Duplicate relation ID across the procedural artifact')
        relation_ids_global.add(relation_id)


def _method(value: Any) -> None:
    _keys(value, {'producer_id', 'producer_revision', 'evidence_kind',
                  'settings', 'settings_sha256'}, 'method provenance')
    _id(value['producer_id'], 'producer_id')
    _id(value['producer_revision'], 'producer_revision')
    _evidence(value['evidence_kind'])
    if not isinstance(value['settings'], dict):
        raise ContractError('Producer settings must be a JSON object')
    if value['settings_sha256'] != _json_digest(value['settings']):
        raise ContractError('Producer settings digest mismatch')


def validate_procedural_artifact(artifact: dict, corpus: TextCorpus) -> dict:
    """Validate a detached artifact against a pinned corpus, including all rows.

    This enforces consistency, not authenticity: a digest is not a signature,
    evidence of execution or proof that a provider's interpretations are true.
    """
    if not isinstance(corpus, TextCorpus):
        raise ContractError('Expected an original TextCorpus')
    _keys(artifact, {'schema', 'corpus_id', 'corpus_sha256', 'selection_sha256',
                     'method', 'records', 'result_sha256'}, 'procedural artifact')
    if artifact['schema'] != PROCEDURE_SCHEMA:
        raise ContractError('Unknown procedural artifact schema')
    if (artifact['corpus_id'] != corpus.corpus_id
            or artifact['corpus_sha256'] != corpus.corpus_sha256
            or artifact['selection_sha256'] != (corpus.selection.selection_sha256 if corpus.selection else None)):
        raise ContractError('Procedural artifact corpus or selection revision changed')
    _method(artifact['method'])
    rows = artifact['records']
    if not isinstance(rows, list) or len(rows) != len(corpus.records):
        raise ContractError('Procedural artifact must retain every source record in order')
    action_ids: set[str] = set()
    relation_ids: set[str] = set()
    argument_ids: set[str] = set()
    for record, row in zip(corpus.records, rows):
        _validate_row(record, row, action_ids, relation_ids, argument_ids)
    body = {key: val for key, val in artifact.items() if key != 'result_sha256'}
    if artifact['result_sha256'] != _json_digest(body):
        raise ContractError('Procedural artifact checksum mismatch')
    return artifact


def build_procedural_artifact(corpus: TextCorpus, rows: list[dict], *,
                              producer_id: str, producer_revision: str,
                              evidence_kind: EvidenceKind, settings: dict | None = None) -> dict:
    """Explicitly materialize a detached, source-bound procedural record bundle.

    Pass a row for *every* original record, even absent/null/empty ones.
    This never extracts actions or infers ordering, semantics or outcomes.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(rows, list):
        raise ContractError('Expected canonical corpus and complete ordered record list')
    _id(producer_id, 'producer_id')
    _id(producer_revision, 'producer_revision')
    if not isinstance(evidence_kind, EvidenceKind):
        raise ContractError('Explicit EvidenceKind required')
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise ContractError('Settings must be an object')
    # A canonical JSON round-trip detaches from caller-owned mutable structures
    # and rejects NaN, non-string keys and unsupported containers.
    method_settings = json.loads(_json(settings))
    method = {'producer_id': producer_id, 'producer_revision': producer_revision,
              'evidence_kind': evidence_kind.value, 'settings': method_settings,
              'settings_sha256': _json_digest(method_settings)}
    bundle = {'schema': PROCEDURE_SCHEMA, 'corpus_id': corpus.corpus_id,
              'corpus_sha256': corpus.corpus_sha256,
              'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
              'method': method, 'records': json.loads(_json(rows))}
    # Validate first; do not issue a good digest for an invalid body.
    temporary = {**bundle, 'result_sha256': _json_digest(bundle)}
    return validate_procedural_artifact(temporary, corpus)


def action_for_span(record: TextRecord, start: int, end: int, *,
                    occurrence_key: str, evidence_kind: EvidenceKind,
                    interpretation: dict | None = None, arguments: list | None = None,
                    canonical_id: str | None = None) -> dict:
    """Construct an explicitly identified *candidate*, not a detected action.

    `occurrence_key` distinguishes multiple annotations of the same span. The
    source/revision-scoped ID is stable when the candidate interpretation changes.
    """
    if not isinstance(record, TextRecord):
        raise ContractError('Expected a source TextRecord')
    _id(occurrence_key, 'occurrence_key')
    if not isinstance(evidence_kind, EvidenceKind):
        raise ContractError('Explicit evidence kind required')
    if (record.original_text is None or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(record.original_text)):
        raise ContractError('Action candidate needs a valid original-source span')
    identifier = _json_digest({'schema': ACTION_ID_SCHEMA, 'record_id': record.record_id,
                               'source_text_sha256': record.text_sha256,
                               'start': start, 'end': end, 'occurrence_key': occurrence_key})
    default = {key: 'unknown' for key in _INTERPRETATION}
    action = {'id': identifier, 'start': start, 'end': end,
              'text': record.original_text[start:end], 'evidence_kind': evidence_kind.value,
              'review_status': 'candidate', 'canonical_id': canonical_id,
              'interpretation': default if interpretation is None else interpretation,
              'arguments': [] if arguments is None else arguments}
    _action(record, action)
    return json.loads(_json(action))


def argument_for_span(record: TextRecord, start: int, end: int, *,
                      occurrence_key: str, role: str, evidence_kind: EvidenceKind,
                      normalized_value=None, unit: str | None = None) -> dict:
    """Construct a typed *source-linked* attribute without inferring its role."""
    if not isinstance(record, TextRecord) or not isinstance(evidence_kind, EvidenceKind):
        raise ContractError('Source record and explicit evidence kind are required')
    _id(occurrence_key, 'occurrence_key')
    if (record.original_text is None or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(record.original_text)):
        raise ContractError('Argument needs a valid original-source span')
    item = {'id': _json_digest({'schema': ARGUMENT_ID_SCHEMA, 'record_id': record.record_id,
                               'start': start, 'end': end, 'occurrence_key': occurrence_key}),
            'role': role, 'start': start, 'end': end, 'text': record.original_text[start:end],
            'normalized_value': normalized_value, 'unit': unit,
            'evidence_kind': evidence_kind.value}
    _argument(record, item)
    return json.loads(_json(item))


def relation_between(record: TextRecord, source_id: str, target_id: str, *,
                     relation_kind: str, occurrence_key: str,
                     evidence_kind: EvidenceKind, evidence_span: tuple[int, int] | None = None) -> dict:
    """Create an explicit relation candidate; mention order is NOT automatically a relation."""
    if not isinstance(record, TextRecord) or not isinstance(evidence_kind, EvidenceKind):
        raise ContractError('Source record and explicit evidence kind are required')
    _id(occurrence_key, 'occurrence_key')
    _id(source_id, 'relation.source_id'); _id(target_id, 'relation.target_id')
    if relation_kind not in _RELATIONS or source_id == target_id:
        raise ContractError('Invalid relation kind or self-reference')
    evidence = None
    if evidence_span is not None:
        if (not isinstance(evidence_span, tuple) or len(evidence_span) != 2
                or record.original_text is None):
            raise ContractError('Evidence span must be an explicit (start, end) pair')
        start, end = evidence_span
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(record.original_text):
            raise ContractError('Invalid relation evidence span')
        evidence = {'start': start, 'end': end, 'text': record.original_text[start:end]}
    return {'id': _json_digest({'schema': RELATION_ID_SCHEMA, 'record_id': record.record_id,
                                'source_id': source_id, 'target_id': target_id,
                                'kind': relation_kind, 'occurrence_key': occurrence_key}),
            'source_id': source_id, 'target_id': target_id, 'kind': relation_kind,
            'evidence_kind': evidence_kind.value, 'review_status': 'candidate',
            'evidence': evidence}


def empty_procedure_row(record: TextRecord, *, analysis_status: str | None = None) -> dict:
    """Declare a record as unprocessed, missing, empty or analyzed with no matches."""
    if not isinstance(record, TextRecord):
        raise ContractError('Expected TextRecord')
    default = record.status.value if record.status in _MISSING or record.status == ResultStatus.EMPTY else 'not_processed'
    return {'record_id': record.record_id, 'source_status': record.status.value,
            'source_text_sha256': record.text_sha256,
            'analysis_status': default if analysis_status is None else analysis_status,
            'actions': [], 'relations': []}
