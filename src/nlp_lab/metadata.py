"""Typed observational context for an NLP corpus, not a second matrix engine.

Matrix context is projected by MatrixTextWorkspace from the already decoded
Shared export. Native context is explicitly caller-declared. No implicit join,
inference, stringification, persistence, or representation of missing as zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from .contracts import ContractError, ResultStatus, _id, _ids, _digest, _json, _json_digest
from .corpus import TextCorpus

METADATA_SCHEMA = 'nlp-lab.corpus-metadata@1'
_STATES = (ResultStatus.OK, ResultStatus.EMPTY, ResultStatus.NULL, ResultStatus.ABSENT)


@dataclass(frozen=True)
class MetadataField:
    field_id: str
    title: str
    kind: str
    source_descriptor_json: str | None = None

    def __post_init__(self):
        _id(self.field_id, 'metadata field ID')
        _id(self.title, 'metadata field title')
        if self.kind not in ('text', 'integer', 'number', 'boolean'):
            raise ContractError('Unsupported associated scalar kind')
        if self.source_descriptor_json is not None:
            try:
                descriptor = json.loads(self.source_descriptor_json)
            except (ValueError, TypeError, RecursionError) as exc:
                raise ContractError('Invalid associated column descriptor') from exc
            if (not isinstance(descriptor, dict) or _json(descriptor) != self.source_descriptor_json
                    or (descriptor.get('id'), descriptor.get('title'), descriptor.get('kind'))
                    != (self.field_id, self.title, self.kind)):
                raise ContractError('Associated descriptor differs from the declared field')

    def source_descriptor(self):
        """Detached copy of the actual exported column descriptor, when present."""
        return json.loads(self.source_descriptor_json) if self.source_descriptor_json is not None else None


@dataclass(frozen=True)
class MetadataValue:
    status: ResultStatus
    value: str | int | float | bool | None = None

    def __post_init__(self):
        if not isinstance(self.status, ResultStatus) or self.status not in _STATES:
            raise ContractError('Associated value requires an original input state')
        v = self.value
        if self.status in (ResultStatus.ABSENT, ResultStatus.NULL):
            if v is not None:
                raise ContractError('Missing associated value cannot carry a scalar')
        elif self.status == ResultStatus.EMPTY:
            if type(v) is not str or v != '':
                raise ContractError('Empty associated value must be empty text')
        elif (type(v) not in (str, int, float, bool) or v == ''
              or (type(v) is float and not isfinite(v))):
            raise ContractError('Associated value must be a finite nonempty scalar')
        if isinstance(v, str):
            try:
                v.encode('utf-8')
            except UnicodeError as exc:
                raise ContractError('Associated text must be valid UTF-8') from exc

    @classmethod
    def from_mapping(cls, values, key):
        if key not in values:
            return cls(ResultStatus.ABSENT)
        value = values[key]
        if value is None:
            return cls(ResultStatus.NULL)
        if isinstance(value, str) and value == '':
            return cls(ResultStatus.EMPTY, '')
        return cls(ResultStatus.OK, value)

    def verify_kind(self, kind):
        if self.status in (ResultStatus.ABSENT, ResultStatus.NULL):
            return
        t = type(self.value)
        allowed = (t is str if kind == 'text' else t is int if kind == 'integer'
                   else t in (int, float) if kind == 'number' else t is bool)
        if not allowed:
            raise ContractError('Associated value disagrees with declared scalar kind')


@dataclass(frozen=True)
class MetadataUnit:
    """One metadata observation, keyed by source row or native record ID."""
    unit_id: str
    values: tuple[MetadataValue, ...]

    def __post_init__(self):
        _id(self.unit_id, 'metadata unit ID')
        if not isinstance(self.values, (list, tuple)) or any(
                not isinstance(v, MetadataValue) for v in self.values):
            raise ContractError('Associated values must be an ordered list of MetadataValue objects')
        object.__setattr__(self, 'values', tuple(self.values))


def _unit_ids(corpus):
    if not isinstance(corpus, TextCorpus):
        raise ContractError('An original text corpus is required')
    if corpus.selection is not None:
        return 'matrix_row', corpus.selection.row_ids
    return 'native_record', tuple(record.record_id for record in corpus.records)


@dataclass(frozen=True)
class CorpusMetadata:
    """Immutable sidecar scoped to the exact corpus and ordered source units.

    Construction validates structure and scalar kinds, not source authenticity.
    Use the workspace projection for source-verified matrix metadata, or the
    explicit native factory for caller-supplied context.
    """
    corpus_sha256: str
    unit_kind: str
    fields: tuple[MetadataField, ...]
    units: tuple[MetadataUnit, ...]
    metadata_sha256: str = field(init=False)
    _by_unit: Mapping = field(init=False, repr=False, compare=False)
    _field_index: Mapping = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _digest(self.corpus_sha256, 'corpus_sha256')
        if self.unit_kind not in ('matrix_row', 'native_record'):
            raise ContractError('Unknown associated metadata unit kind')
        if not isinstance(self.fields, (list, tuple)) or any(
                not isinstance(f, MetadataField) for f in self.fields):
            raise ContractError('Associated metadata requires explicit fields')
        fields = tuple(self.fields)
        field_ids = _ids([f.field_id for f in fields], 'metadata field IDs')
        if not isinstance(self.units, (list, tuple)) or any(
                not isinstance(u, MetadataUnit) for u in self.units):
            raise ContractError('Associated metadata requires ordered units')
        units = tuple(self.units)
        _ids([u.unit_id for u in units], 'metadata unit IDs', allow_empty=True)
        for unit in units:
            if len(unit.values) != len(fields):
                raise ContractError('Associated value count differs from declared fields')
            for f, value in zip(fields, unit.values):
                value.verify_kind(f.kind)
        object.__setattr__(self, 'fields', fields)
        object.__setattr__(self, 'units', units)
        object.__setattr__(self, '_by_unit', MappingProxyType({u.unit_id: u for u in units}))
        object.__setattr__(self, '_field_index', MappingProxyType({f: i for i, f in enumerate(field_ids)}))
        object.__setattr__(self, 'metadata_sha256', _json_digest({
            'schema': METADATA_SCHEMA, 'corpus_sha256': self.corpus_sha256, 'unit_kind': self.unit_kind,
            'fields': [asdict(f) for f in fields],
            'units': [[u.unit_id, [[v.status.value, v.value] for v in u.values]] for u in units]}))

    def verify_corpus(self, corpus: TextCorpus):
        kind, ids = _unit_ids(corpus)
        if (self.corpus_sha256 != corpus.corpus_sha256 or self.unit_kind != kind
                or tuple(u.unit_id for u in self.units) != ids):
            raise ContractError('Associated metadata does not match the exact corpus and unit order')

    def value(self, unit_id: str, field_id: str) -> MetadataValue:
        try:
            return self._by_unit[unit_id].values[self._field_index[field_id]]
        except (KeyError, TypeError) as exc:
            raise ContractError('Unknown associated metadata unit or field') from exc

    def for_unit(self, unit_id: str) -> dict[str, MetadataValue]:
        try:
            unit = self._by_unit[unit_id]
        except (KeyError, TypeError) as exc:
            raise ContractError('Unknown associated metadata unit') from exc
        return {f.field_id: v for f, v in zip(self.fields, unit.values)}


def _metadata_from_mapping(corpus, fields, by_unit):
    kind, ids = _unit_ids(corpus)
    if not isinstance(fields, (list, tuple)) or any(not isinstance(f, MetadataField) for f in fields):
        raise ContractError('Associated metadata requires explicit fields')
    fields = tuple(fields)
    field_ids = _ids([f.field_id for f in fields], 'metadata field IDs')
    allowed = set(field_ids)
    if not isinstance(by_unit, Mapping) or set(by_unit) != set(ids):
        raise ContractError('Provide exactly one metadata mapping for every corpus unit')
    units = []
    for unit_id in ids:
        values = by_unit[unit_id]
        if not isinstance(values, Mapping) or not set(values) <= allowed:
            raise ContractError('Unknown associated metadata field or invalid unit mapping')
        units.append(MetadataUnit(unit_id, tuple(MetadataValue.from_mapping(values, key)
                                                  for key in field_ids)))
    return CorpusMetadata(corpus.corpus_sha256, kind, fields, tuple(units))


def associate_native_metadata(corpus: TextCorpus, *, fields, by_record) -> CorpusMetadata:
    """Attach caller-declared scalar metadata by original native record ID.

    Every native record needs an explicit mapping, which may be empty. Missing
    fields are absent, None is explicit null, and empty text remains distinct.
    This is not metadata inferred from, or verified against, a native file.
    """
    kind, _ = _unit_ids(corpus)
    if kind != 'native_record':
        raise ContractError('Matrix metadata must be projected from the bound matrix workspace')
    return _metadata_from_mapping(corpus, fields, by_record)
