"""Canonical, immutable NLP input records; no ingestion or transformation I/O.

Matrix identity and validation belong to Shared. These objects retain decoded
text supplied by a caller; they do not certify that a caller decoded an export.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from hashlib import sha256
from typing import Iterable

from .contracts import (ContractError, NativeTextRef, TextCellRef, TextSelection,
                        SourceSpan, ResultStatus, _json_digest, _id)

CORPUS_SCHEMA = 'nlp-lab.corpus@1'
_INPUT_STATES = frozenset((ResultStatus.OK, ResultStatus.ABSENT,
                           ResultStatus.NULL, ResultStatus.EMPTY))


@dataclass(frozen=True)
class TextRecord:
    """One original text unit, including an explicitly absent or null cell.

    Identity is revision-scoped and independent of row position or text equality.
    Content digest is separate: identical IDs must not be silently overwritten.
    """
    reference: TextCellRef | NativeTextRef
    status: ResultStatus
    original_text: str | None = None
    record_id: str = field(init=False)
    text_sha256: str | None = field(init=False)

    def __post_init__(self):
        ref = self.reference
        if not isinstance(ref, (TextCellRef, NativeTextRef)):
            raise ContractError('Text record requires a source reference')
        if not isinstance(self.status, ResultStatus) or self.status not in _INPUT_STATES:
            raise ContractError('Text record requires an original input state, not an analysis result')
        text = self.original_text
        if self.status in (ResultStatus.ABSENT, ResultStatus.NULL):
            if text is not None:
                raise ContractError('Absent/null input cannot contain text')
            digest = None
        else:
            if not isinstance(text, str) or (text == '') != (self.status == ResultStatus.EMPTY):
                raise ContractError('Text and original input state disagree')
            try:
                digest = sha256(text.encode('utf-8')).hexdigest()
            except UnicodeError as exc:
                raise ContractError('Original text must be valid UTF-8') from exc
        object.__setattr__(self, 'text_sha256', digest)
        object.__setattr__(self, 'record_id', _json_digest({
            'schema': 'nlp-lab.text-record-id@1',
            'kind': 'matrix' if isinstance(ref, TextCellRef) else 'native',
            'reference': asdict(ref)}))

    @classmethod
    def from_text(cls, reference: TextCellRef | NativeTextRef, text: str) -> TextRecord:
        if not isinstance(text, str):
            raise ContractError('Expected text; declare null or absent explicitly')
        return cls(reference, ResultStatus.EMPTY if text == '' else ResultStatus.OK, text)

    def span(self, start: int, end: int) -> SourceSpan:
        if self.text_sha256 is None:
            raise ContractError('Missing input has no source span')
        span = SourceSpan(self.reference, start, end, self.text_sha256)
        span.extract(self.original_text)
        return span

    def extract(self, span: SourceSpan) -> str:
        if not isinstance(span, SourceSpan) or span.cell != self.reference:
            raise ContractError('Source span belongs to a different record')
        return span.extract(self.original_text)


@dataclass(frozen=True)
class TextCorpus:
    """Ordered immutable collection of original input units.

    A matrix corpus must represent every cell of its explicit selection, in
    row-major selection order, including absent/null/empty cells. A native
    corpus may collect records from multiple explicitly identified sources.
    No matrix engine, decoder, storage format, or authority to access a file.
    """
    corpus_id: str
    records: tuple[TextRecord, ...]
    selection: TextSelection | None = None
    corpus_sha256: str = field(init=False)

    def __post_init__(self):
        _id(self.corpus_id, 'corpus_id')
        if not isinstance(self.records, (tuple, list)):
            raise ContractError('Corpus records must be an ordered list or tuple')
        records = tuple(self.records)
        if any(not isinstance(record, TextRecord) for record in records):
            raise ContractError('Corpus requires TextRecord objects')
        if len({record.record_id for record in records}) != len(records):
            raise ContractError('Duplicate source record identity')
        if self.selection is None:
            if any(not isinstance(record.reference, NativeTextRef) for record in records):
                raise ContractError('Matrix records require their original selection')
        else:
            selection = self.selection
            if not isinstance(selection, TextSelection):
                raise ContractError('Invalid matrix selection')
            if len(records) != len(selection.row_ids) * len(selection.column_ids):
                raise ContractError('Corpus must contain every selected matrix cell')
            expected = ((row, col) for row in selection.row_ids for col in selection.column_ids)
            for record, (row, col) in zip(records, expected):
                ref = record.reference
                if (not isinstance(ref, TextCellRef) or ref.binding != selection.binding
                        or ref.row_id != row or ref.column_id != col):
                    raise ContractError('Corpus record does not match ordered matrix selection')
        object.__setattr__(self, 'records', records)
        object.__setattr__(self, 'corpus_sha256', _json_digest({
            'schema': CORPUS_SCHEMA, 'corpus_id': self.corpus_id,
            'selection_sha256': self.selection.selection_sha256 if self.selection else None,
            'records': [[r.record_id, r.status.value, r.text_sha256] for r in records]}))

    @classmethod
    def create(cls, corpus_id: str, records: Iterable[TextRecord], *,
               selection: TextSelection | None = None) -> TextCorpus:
        """Explicitly materialize an iterable of records into an in-memory corpus."""
        return cls(corpus_id, tuple(records), selection)
