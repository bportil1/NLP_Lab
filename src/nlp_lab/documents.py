"""Non-destructive document grouping over original revision-scoped records.

Documents are ordered groups of record references, not concatenated strings.
Grouping says nothing about procedure action boundaries or execution order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from types import MappingProxyType
from typing import Mapping

from .contracts import ContractError, TextCellRef, ResultStatus, _id, _ids, _json, _json_digest
from .corpus import TextCorpus
from .metadata import CorpusMetadata

DOCUMENT_SCHEMA = 'nlp-lab.document@1'
GROUPING_SCHEMA = 'nlp-lab.grouped-corpus@1'
_MODES = ('record', 'matrix_row', 'native_source', 'explicit', 'metadata')


@dataclass(frozen=True)
class DocumentGroup:
    mode: str
    key_json: str
    record_ids: tuple[str, ...]
    document_id: str = field(init=False)

    def __post_init__(self):
        if self.mode not in _MODES or not isinstance(self.key_json, str):
            raise ContractError('Unknown document grouping mode or invalid key')
        try:
            key = json.loads(self.key_json)
        except (ValueError, RecursionError) as exc:
            raise ContractError('Invalid document key') from exc
        if not isinstance(key, dict) or _json(key) != self.key_json:
            raise ContractError('Document key must be a canonical JSON object')
        ids = _ids(self.record_ids, 'document record IDs')
        object.__setattr__(self, 'record_ids', ids)
        object.__setattr__(self, 'document_id', _json_digest({
            'schema': DOCUMENT_SCHEMA, 'mode': self.mode, 'key': key,
            'members': sorted(ids)}))

    @classmethod
    def create(cls, mode, key, record_ids):
        return cls(mode, _json(key), _ids(record_ids, 'document record IDs'))

    def key(self):
        return json.loads(self.key_json)


@dataclass(frozen=True)
class GroupedCorpus:
    """Full ordered partition of a corpus with optionally associated context.

    Document IDs bind mode, logical key and membership set, not display order.
    Grouping digest additionally binds exact corpus, metadata, group and member
    order. IDs are not universal cross-revision or ML row join keys.
    """
    corpus: TextCorpus
    mode: str
    documents: tuple[DocumentGroup, ...]
    metadata: CorpusMetadata | None = None
    settings_json: str = '{}'
    grouping_sha256: str = field(init=False)
    _records: Mapping = field(init=False, repr=False, compare=False)
    _documents: Mapping = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.corpus, TextCorpus) or self.mode not in _MODES:
            raise ContractError('A corpus and supported grouping mode are required')
        if self.metadata is not None:
            if not isinstance(self.metadata, CorpusMetadata):
                raise ContractError('Invalid associated metadata')
            self.metadata.verify_corpus(self.corpus)
        if self.mode == 'metadata' and self.metadata is None:
            raise ContractError('Metadata grouping requires pinned metadata')
        if not isinstance(self.documents, (list, tuple)) or any(
                not isinstance(d, DocumentGroup) or d.mode != self.mode for d in self.documents):
            raise ContractError('Grouping requires ordered documents of one mode')
        documents = tuple(self.documents)
        records = {r.record_id: r for r in self.corpus.records}
        members = [rid for d in documents for rid in d.record_ids]
        if len(members) != len(records) or set(members) != set(records):
            raise ContractError('Document grouping must contain each original record exactly once')
        doc_map = {d.document_id: d for d in documents}
        if len(doc_map) != len(documents):
            raise ContractError('Duplicate document identity')
        try:
            settings = json.loads(self.settings_json)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ContractError('Invalid grouping settings') from exc
        if not isinstance(settings, dict) or _json(settings) != self.settings_json:
            raise ContractError('Grouping settings must be canonical JSON')
        if self.mode == 'metadata':
            if set(settings) != {'field_ids', 'missing'}:
                raise ContractError('Metadata grouping requires explicit fields and missing-key policy')
            metadata_keys = _metadata_keys(self.metadata, settings['field_ids'], settings['missing'])
        else:
            if settings:
                raise ContractError('Unexpected grouping settings')
            metadata_keys = None
        if ((self.mode == 'matrix_row' and self.corpus.selection is None)
                or (self.mode == 'native_source' and self.corpus.selection is not None)):
            raise ContractError('Grouping mode is incompatible with the source kind')
        seen_keys = set()
        for document in documents:
            if document.key_json in seen_keys:
                raise ContractError('A logical document key cannot be split into multiple groups')
            seen_keys.add(document.key_json)
            key = document.key()
            if self.mode == 'explicit':
                if set(key) != {'label'}:
                    raise ContractError('Explicit group requires its label')
                _id(key['label'], 'group label')
            else:
                for rid in document.record_ids:
                    record = records[rid]
                    expected = (metadata_keys[_unit(record)] if self.mode == 'metadata'
                                else _record_key(self.mode, record))
                    if key != expected or document.key_json != _json(expected):
                        raise ContractError('Document key differs from original source or metadata')

        object.__setattr__(self, 'documents', documents)
        object.__setattr__(self, '_records', MappingProxyType(records))
        object.__setattr__(self, '_documents', MappingProxyType(doc_map))
        object.__setattr__(self, 'grouping_sha256', _json_digest({
            'schema': GROUPING_SCHEMA, 'corpus_sha256': self.corpus.corpus_sha256,
            'mode': self.mode, 'settings': settings, 'metadata_sha256': self.metadata.metadata_sha256 if self.metadata else None,
            'documents': [[d.document_id, list(d.record_ids)] for d in documents]}))

    def records_for(self, document_id):
        try:
            return tuple(self._records[rid] for rid in self._documents[document_id].record_ids)
        except (KeyError, TypeError) as exc:
            raise ContractError('Unknown document identity') from exc

    def metadata_for_record(self, record_id):
        if self.metadata is None:
            raise ContractError('No associated metadata was attached')
        try:
            record = self._records[record_id]
        except (KeyError, TypeError) as exc:
            raise ContractError('Unknown source record identity') from exc
        return self.metadata.for_unit(_unit(record))


def _unit(record):
    return record.reference.row_id if isinstance(record.reference, TextCellRef) else record.record_id


def _record_key(mode, record):
    if mode == 'record':
        return {'record_id': record.record_id}
    if mode == 'matrix_row':
        return {'row_id': record.reference.row_id}
    if mode == 'native_source':
        return {'source_id': record.reference.source_id, 'revision': record.reference.revision}
    raise ContractError('Mode requires an explicit key')


def _group(corpus, mode, key_for, metadata=None, settings=None):
    if not isinstance(corpus, TextCorpus):
        raise ContractError('An original corpus is required')
    groups = {}
    for record in corpus.records:
        key = key_for(record)
        token = _json(key)
        if token not in groups:
            groups[token] = []
        groups[token].append(record.record_id)
    return GroupedCorpus(corpus, mode, tuple(DocumentGroup(mode, key, tuple(ids))
                                             for key, ids in groups.items()), metadata, _json({} if settings is None else settings))


def group_by_record(corpus, *, metadata=None):
    """One document per original text record (including missing records)."""
    return _group(corpus, 'record', lambda r: _record_key('record', r), metadata)


def group_by_matrix_row(corpus, *, metadata=None):
    """All selected text cells of a source row are one document; no text join."""
    if not isinstance(corpus, TextCorpus) or corpus.selection is None:
        raise ContractError('Matrix row grouping requires a bound matrix corpus')
    return _group(corpus, 'matrix_row', lambda r: _record_key('matrix_row', r), metadata)


def group_by_native_source(corpus, *, metadata=None):
    """Group original native units by explicit source ID and revision, not filename."""
    if not isinstance(corpus, TextCorpus) or corpus.selection is not None:
        raise ContractError('Native source grouping requires a native corpus')
    return _group(corpus, 'native_source',
                  lambda r: _record_key('native_source', r), metadata)


def group_explicit(corpus, *, groups, metadata=None):
    """Explicit ordered (group label, ordered record IDs) pairs; exact partition."""
    if not isinstance(groups, (list, tuple)):
        raise ContractError('Explicit groups must be ordered label/member pairs')
    documents = []
    labels = []
    for item in groups:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ContractError('Explicit groups must be label/member pairs')
        label, ids = item
        labels.append(_id(label, 'group label'))
        documents.append(DocumentGroup.create('explicit', {'label': label},
                                               _ids(ids, 'document record IDs')))
    _ids(labels, 'group labels', allow_empty=True)
    return GroupedCorpus(corpus, 'explicit', tuple(documents), metadata)


def group_by_metadata(corpus, metadata, *, field_ids, missing='error'):
    """Group exact scalar metadata keys; never infer grouping from text punctuation.

    Absent/null key components fail by default, or keep each missing source
    unit separate with missing='separate'. Explicit empty text is a real key.
    Typed JSON keys distinguish integer, float, boolean, text and missing states.
    """
    if not isinstance(metadata, CorpusMetadata):
        raise ContractError('Pinned associated metadata is required')
    metadata.verify_corpus(corpus)
    field_ids = _ids(field_ids, 'grouping metadata field IDs')
    keys = _metadata_keys(metadata, field_ids, missing)
    return _group(corpus, 'metadata', lambda r: keys[_unit(r)], metadata,
                  {'field_ids': list(field_ids), 'missing': missing})


def _metadata_keys(metadata, field_ids, missing):
    field_ids = _ids(field_ids, 'grouping metadata field IDs')
    if not set(field_ids) <= {f.field_id for f in metadata.fields}:
        raise ContractError('Unknown grouping metadata field')
    if missing not in ('error', 'separate'):
        raise ContractError('Unknown missing-key policy')
    # Compute just once per row/record even when selecting many text columns.
    keys = {}
    for unit in metadata.units:
        values = [metadata.value(unit.unit_id, fid) for fid in field_ids]
        key = {'fields': list(field_ids), 'values': [[v.status.value, v.value] for v in values]}
        if any(v.status in (ResultStatus.ABSENT, ResultStatus.NULL) for v in values):
            if missing == 'error':
                raise ContractError('Missing grouping key; choose explicit missing-key handling')
            key['separate_unit'] = unit.unit_id
        keys[unit.unit_id] = key
    return keys
