"""NLP-specific boundary contracts; no I/O, provider execution or matrix engine.

Shared remains authoritative for matrix semantics. Source bindings identify a
particular export, not a universal record ID or proof of authorization.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
import re
from typing import Protocol


class ContractError(ValueError):
    """Invalid or incompatible NLP boundary object."""


class SharedContractUnavailable(ContractError):
    """A required Shared API is absent or incompatible."""


def _id(value, name):
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ContractError(f'{name} must be nonempty text without NUL')
    return value


def _digest(value, name):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in '0123456789abcdef' for c in value)):
        raise ContractError(f'{name} must be a lowercase SHA-256 digest')
    return value


def _ids(values, name, *, allow_empty=False):
    if not isinstance(values, (list, tuple)):
        raise ContractError(f'{name} must be an ordered list or tuple')
    result = tuple(_id(v, name) for v in values)
    if (not result and not allow_empty) or len(set(result)) != len(result):
        raise ContractError(f'{name} must contain unique IDs (nonempty when required)')
    return result


def _json(value):
    # JSON serialization is for NLP provenance pins, not a generic artifact
    # interchange format. Reject silent key coercion and non-JSON containers.
    def check(v):
        if isinstance(v, dict):
            if any(not isinstance(k, str) for k in v):
                raise ContractError('JSON object keys must be strings')
            for child in v.values():
                check(child)
        elif isinstance(v, list):
            for child in v:
                check(child)
        elif v is not None and type(v) not in (str, int, float, bool):
            raise ContractError('Expected JSON-compatible data')
    try:
        check(value)
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ContractError('Invalid JSON provenance data') from exc


def _json_digest(value):
    return sha256(_json(value).encode('ascii')).hexdigest()


@dataclass(frozen=True)
class MatrixTextBinding:
    """NLP reference to a specific Shared export and its original source."""
    owner: str
    artifact_id: str
    revision: str
    text_sha256: str
    manifest_sha256: str  # canonical JSON, NOT the raw sidecar file checksum

    def __post_init__(self):
        for key in ('owner', 'artifact_id', 'revision'):
            _id(getattr(self, key), key)
        for key in ('text_sha256', 'manifest_sha256'):
            _digest(getattr(self, key), key)


@dataclass(frozen=True)
class TextSelection:
    """Ordered selection of matrix text cells; the source data is not copied."""
    binding: MatrixTextBinding
    column_ids: tuple[str, ...]
    row_ids: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.binding, MatrixTextBinding):
            raise ContractError('A matrix text binding is required')
        object.__setattr__(self, 'column_ids', _ids(self.column_ids, 'column_ids'))
        object.__setattr__(self, 'row_ids', _ids(self.row_ids, 'row_ids', allow_empty=True))

    @property
    def selection_sha256(self):
        return _json_digest({'schema': 'nlp-lab.text-selection@1',
                             'binding': vars(self.binding),
                             'column_ids': list(self.column_ids),
                             'row_ids': list(self.row_ids)})

    def cell(self, row_id: str, column_id: str) -> TextCellRef:
        if row_id not in self.row_ids or column_id not in self.column_ids:
            raise ContractError('Cell is outside the text selection')
        return TextCellRef(self.binding, row_id, column_id)


@dataclass(frozen=True)
class TextCellRef:
    binding: MatrixTextBinding
    row_id: str
    column_id: str

    def __post_init__(self):
        if not isinstance(self.binding, MatrixTextBinding):
            raise ContractError('A matrix text binding is required')
        _id(self.row_id, 'row_id')
        _id(self.column_id, 'column_id')


def bind_matrix_text_selection(payload: dict, *, column_ids, row_ids=None,
                               expected_binding: MatrixTextBinding | None = None) -> TextSelection:
    """Pin an explicit Shared export and select text columns by stable ID.

    Validates the envelope checksum, plan and selection metadata. Does NOT
    parse CSV/TSV, validate each cell, authenticate provenance, replay owner
    operations, or grant permission. Use ingestion.ingest_matrix_export for complete
    decoding with Shared's actual decoder before any scientific use. A page/preview
    or ordinary CSV without its explicit null-aware manifest is not accepted.
    """
    try:
        from pah_shared import (MATRIX_EXPORT_SCHEMA, MATRIX_TRANSFORM_PLAN_SCHEMA,
                                matrix_null_encoding, validate_snapshot, TableContractError)
    except ImportError as exc:
        raise SharedContractUnavailable('PAH_Shared matrix exchange APIs are required') from exc
    if (not isinstance(payload, dict) or payload.get('schema') != MATRIX_EXPORT_SCHEMA
            or not isinstance(payload.get('text'), str)
            or not isinstance(payload.get('manifest'), dict)):
        raise ContractError('Expected an explicit Shared matrix export')
    manifest = payload['manifest']
    if (manifest.get('schema') != MATRIX_EXPORT_SCHEMA
            or manifest.get('null_encoding') != matrix_null_encoding()
            or manifest.get('format') not in ('csv', 'tsv')
            or manifest.get('encoding') != 'utf-8'):
        raise ContractError('Unsupported matrix export manifest or encoding')
    try:
        text_hash = sha256(payload['text'].encode('utf-8')).hexdigest()
    except UnicodeError as exc:
        raise ContractError('Matrix text is not valid UTF-8') from exc
    if manifest.get('sha256') != text_hash:
        raise ContractError('Matrix text checksum mismatch')
    provenance = manifest.get('provenance')
    plan = provenance.get('plan') if isinstance(provenance, dict) else None
    if not isinstance(plan, dict) or plan.get('schema') != MATRIX_TRANSFORM_PLAN_SCHEMA:
        raise ContractError('Matrix transformation plan is required')
    source = plan.get('source')
    if not isinstance(source, dict) or not isinstance(plan.get('operations'), list):
        raise ContractError('Matrix source and operation history are required')
    columns, all_rows = manifest.get('columns'), manifest.get('row_ids')
    if not isinstance(columns, list) or not isinstance(all_rows, list):
        raise ContractError('Matrix identities are required')
    try:
        # Shared validates IDs, kinds and metadata; no fake data is exposed.
        shape = validate_snapshot({'schema_version': '1.0', 'source': source,
                                   'data_scope': 'complete', 'columns': columns,
                                   'rows': [{'id': rid, 'values': {}} for rid in all_rows]})
    except TableContractError as exc:
        raise ContractError(f'Invalid Shared matrix identities: {exc}') from exc
    if plan.get('column_ids') != [c['id'] for c in shape['columns']]:
        raise ContractError('Matrix column layout differs from transformation plan')
    if 'row_ids' not in plan or (plan['row_ids'] is not None and plan['row_ids'] != all_rows):
        raise ContractError('Matrix row layout differs from transformation plan')
    selected_columns = _ids(column_ids, 'column_ids')
    kinds = {c['id']: c['kind'] for c in shape['columns']}
    if any(kinds.get(c) != 'text' for c in selected_columns):
        raise ContractError('Every selected column must be a known text column')
    selected_rows = _ids(all_rows if row_ids is None else row_ids, 'row_ids', allow_empty=True)
    if not set(selected_rows).issubset(all_rows):
        raise ContractError('Unknown selected row identity')
    binding = MatrixTextBinding(source.get('owner'), source.get('artifact_id'),
                                source.get('revision'), text_hash, _json_digest(manifest))
    if expected_binding is not None and binding != expected_binding:
        raise ContractError('Matrix source or export changed; explicitly rebind')
    return TextSelection(binding, selected_columns, selected_rows)


@dataclass(frozen=True)
class NativeTextRef:
    """Revision-scoped native text reference; identifiers are supplied by the owner.

    Not a filesystem path or proof that a source was read. Native ingestion must
    establish stable IDs and revision provenance in its own adapter (see ingestion).
    """
    source_id: str
    revision: str
    unit_id: str

    def __post_init__(self):
        for key in ('source_id', 'revision', 'unit_id'):
            _id(getattr(self, key), key)


@dataclass(frozen=True)
class SourceSpan:
    """Half-open Unicode code-point offsets into exact original text (native or matrix)."""
    cell: TextCellRef | NativeTextRef
    start: int
    end: int
    original_text_sha256: str

    def __post_init__(self):
        if not isinstance(self.cell, (TextCellRef, NativeTextRef)):
            raise ContractError('Source span requires a text reference')
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ContractError('Invalid half-open source span')
        _digest(self.original_text_sha256, 'original_text_sha256')

    def extract(self, original_text: str) -> str:
        if not isinstance(original_text, str):
            raise ContractError('Source span requires original text')
        try:
            actual = sha256(original_text.encode('utf-8')).hexdigest()
        except UnicodeError as exc:
            raise ContractError('Original text is not valid UTF-8') from exc
        if actual != self.original_text_sha256 or self.end > len(original_text):
            raise ContractError('Source text or span changed')
        return original_text[self.start:self.end]


class ResultStatus(str, Enum):
    OK = 'ok'
    ABSENT = 'absent'
    NULL = 'null'
    EMPTY = 'empty'
    NO_MATCH = 'no_match'
    NO_TOKENS = 'no_tokens'
    AMBIGUOUS = 'ambiguous'
    FAILED = 'failed'
    UNSUPPORTED = 'unsupported'
    NOT_PROCESSED = 'not_processed'


class EvidenceKind(str, Enum):
    DETERMINISTIC = 'deterministic'
    STATISTICAL = 'statistical_prediction'
    MODEL_INTERPRETATION = 'model_interpretation'
    HUMAN_ANNOTATION = 'human_annotation'


@dataclass(frozen=True)
class ProviderDescriptor:
    """Declarative, versioned NLP provider capability; not execution authority."""
    provider_id: str
    provider_version: str
    capabilities: tuple[str, ...]
    evidence_kind: EvidenceKind
    execution: str = 'local'
    model_id: str | None = None
    model_revision: str | None = None
    model_sha256: str | None = None

    def __post_init__(self):
        _id(self.provider_id, 'provider_id')
        _id(self.provider_version, 'provider_version')
        caps = _ids(self.capabilities, 'capabilities')
        if any(re.fullmatch(r'nlp-lab\.[a-z][a-z0-9_.-]*@[1-9][0-9]*', cap) is None for cap in caps):
            raise ContractError('NLP capabilities must use versioned nlp-lab.*@ identifiers')
        object.__setattr__(self, 'capabilities', caps)
        if not isinstance(self.evidence_kind, EvidenceKind) or self.execution not in ('local', 'external'):
            raise ContractError('Invalid evidence kind or execution mode')
        if (self.model_id is None) != (self.model_revision is None):
            raise ContractError('Model ID and revision must be recorded together')
        if self.model_id is not None:
            _id(self.model_id, 'model_id')
            _id(self.model_revision, 'model_revision')
        if self.model_sha256 is not None:
            if self.model_id is None:
                raise ContractError('Model digest requires a model identity')
            _digest(self.model_sha256, 'model_sha256')

    def require_capability(self, capability: str):
        if capability not in self.capabilities:
            raise ContractError(f'Provider does not declare {capability}')


class NLPProvider(Protocol):
    """Discovery boundary only; operation-specific execution follows later."""
    def describe(self) -> ProviderDescriptor: ...


@dataclass(frozen=True)
class MethodProvenance:
    provider: ProviderDescriptor
    capability: str
    settings_json: str

    def __post_init__(self):
        if not isinstance(self.provider, ProviderDescriptor):
            raise ContractError('Provider descriptor required')
        self.provider.require_capability(self.capability)
        if not isinstance(self.settings_json, str):
            raise ContractError('Settings must be canonical JSON text')
        try:
            settings = json.loads(self.settings_json)
        except (ValueError, RecursionError) as exc:
            raise ContractError('Invalid method settings') from exc
        if not isinstance(settings, dict) or _json(settings) != self.settings_json:
            raise ContractError('Settings must be a canonical JSON object')

    @classmethod
    def create(cls, provider, capability, settings):
        if not isinstance(settings, dict):
            raise ContractError('Settings must be an object')
        return cls(provider, capability, _json(settings))


@dataclass(frozen=True)
class NLPArtifactDescriptor:
    """NLP result metadata, not a new generic matrix or artifact storage format."""
    artifact_id: str
    revision: str
    kind: str
    selection_sha256: str
    method: MethodProvenance
    payload_sha256: str

    def __post_init__(self):
        _id(self.artifact_id, 'artifact_id')
        _id(self.revision, 'revision')
        if self.kind not in ('scalar_features', 'dense_representation', 'sparse_representation',
                             'linked_annotations', 'procedures', 'analysis_report'):
            raise ContractError('Unsupported NLP artifact kind')
        _digest(self.selection_sha256, 'selection_sha256')
        _digest(self.payload_sha256, 'payload_sha256')
        if not isinstance(self.method, MethodProvenance):
            raise ContractError('Method provenance is required')

    def verify_binding(self, selection: TextSelection, payload: bytes):
        if not isinstance(selection, TextSelection) or selection.selection_sha256 != self.selection_sha256:
            raise ContractError('Artifact selection changed')
        if not isinstance(payload, bytes) or sha256(payload).hexdigest() != self.payload_sha256:
            raise ContractError('Artifact payload changed')
