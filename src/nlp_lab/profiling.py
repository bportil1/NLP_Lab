"""Exact descriptive statistics and paged inspection of original NLP inputs.

No text normalization, tokenization, action splitting, imputation, or mutation.
Matrix generic statistics remain the responsibility of PAH_Shared.
"""
from __future__ import annotations

from dataclasses import asdict
from statistics import median

from .contracts import ContractError, ResultStatus, TextCellRef, _json_digest
from .corpus import TextCorpus
from .documents import GroupedCorpus
from .metadata import CorpusMetadata

PROFILE_SCHEMA = 'nlp-lab.corpus-profile@1'
INSPECTION_SCHEMA = 'nlp-lab.corpus-inspection@1'
_STATES = (ResultStatus.OK, ResultStatus.EMPTY, ResultStatus.NULL, ResultStatus.ABSENT)
_METRICS = ('codepoints', 'utf8_bytes', 'cr_lf_breaks')


def _inputs(source, metadata):
    grouped = source if isinstance(source, GroupedCorpus) else None
    corpus = grouped.corpus if grouped else source
    if not isinstance(corpus, TextCorpus):
        raise ContractError('An original or grouped corpus is required')
    if grouped and grouped.metadata is not None:
        if metadata is not None and (not isinstance(metadata, CorpusMetadata)
                or metadata.metadata_sha256 != grouped.metadata.metadata_sha256):
            raise ContractError('Explicit metadata conflicts with the grouped corpus')
        metadata = grouped.metadata
    if metadata is not None:
        if not isinstance(metadata, CorpusMetadata):
            raise ContractError('Expected associated corpus metadata')
        metadata.verify_corpus(corpus)
    pins = {
        'corpus_id': corpus.corpus_id,
        'corpus_sha256': corpus.corpus_sha256,
        'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
        'grouping_sha256': grouped.grouping_sha256 if grouped else None,
        'metadata_sha256': metadata.metadata_sha256 if metadata else None,
    }
    return corpus, grouped, metadata, pins


def _lengths(text):
    return (len(text), len(text.encode('utf-8')),
            text.count('\r') + text.count('\n') - text.count('\r\n'))


def _rate(n, d):
    return n / d if d else None


class _States:
    def __init__(self):
        self.counts = {s.value: 0 for s in _STATES}
        self.whitespace = 0

    def add(self, status, value):
        self.counts[status.value] += 1
        self.whitespace += int(isinstance(value, str) and value.isspace())

    def report(self):
        counts = self.counts.copy()
        total = sum(counts.values())
        missing = counts['absent'] + counts['null']
        observed = total - missing
        blank = counts['empty'] + self.whitespace
        return {
            'total_count': total, 'status_counts': counts,
            'observed_count': observed, 'missing_count': missing,
            'missing_rate': _rate(missing, total),
            'whitespace_only_count': self.whitespace,
            'blank_count': blank, 'blank_rate': _rate(blank, total),
            'missing_or_blank_count': missing + blank,
            'missing_or_blank_rate': _rate(missing + blank, total),
        }


def _distribution(values):
    n = len(values)
    total = sum(values)
    return {'count': n, 'sum': total,
            'min': min(values) if n else None,
            'max': max(values) if n else None,
            'mean': _rate(total, n), 'median': median(values) if n else None}


class _TextStats(_States):
    def __init__(self):
        super().__init__()
        self.unique = set()
        self.lengths = [[] for _ in _METRICS]

    def add_record(self, record, lengths):
        super().add(record.status, record.original_text)
        if lengths is not None:
            self.unique.add(record.original_text)
            for values, length in zip(self.lengths, lengths):
                values.append(length)

    def report(self):
        result = super().report()
        distinct = len(self.unique)
        result.update({
            'nonblank_text_count': result['observed_count'] - result['blank_count'],
            'distinct_observed_text_count': distinct,
            'duplicate_observation_count': result['observed_count'] - distinct,
            'lengths': {metric: _distribution(values)
                        for metric, values in zip(_METRICS, self.lengths)},
        })
        return result


def _unit(record):
    ref = record.reference
    return ref.row_id if isinstance(ref, TextCellRef) else record.record_id


def _coverage(groups):
    """Categorize independently by original missingness and usable text."""
    result = {'total_units': 0, 'no_missing': 0, 'partially_missing': 0,
              'all_missing': 0, 'no_nonblank_text': 0}
    for stats in groups:
        counts = stats.counts
        total = sum(counts.values())
        missing = counts['absent'] + counts['null']
        result['total_units'] += 1
        key = 'no_missing' if missing == 0 else (
            'all_missing' if missing == total else 'partially_missing')
        result[key] += 1
        result['no_nonblank_text'] += int(counts['ok'] == stats.whitespace)
    return result


def profile_corpus(source, *, metadata=None):
    """Return detached JSON-compatible exact corpus, source and group statistics.

    All original cells count; lengths/distinctness include empty and whitespace
    strings but exclude absent and null. Row/document coverage is a separate unit
    of observation, and attached metadata is counted once per metadata unit.
    """
    corpus, grouped, metadata, pins = _inputs(source, metadata)
    overall = _TextStats()
    columns = {cid: _TextStats() for cid in corpus.selection.column_ids} if corpus.selection else {}
    rows = {rid: _States() for rid in corpus.selection.row_ids} if corpus.selection else {}
    sources = {}
    documents = {d.document_id: _TextStats() for d in grouped.documents} if grouped else {}
    membership = {rid: d.document_id for d in grouped.documents for rid in d.record_ids} if grouped else {}
    for record in corpus.records:
        ref = record.reference
        lengths = None if record.original_text is None else _lengths(record.original_text)
        overall.add_record(record, lengths)
        if isinstance(ref, TextCellRef):
            columns[ref.column_id].add_record(record, lengths)
            rows[ref.row_id].add(record.status, record.original_text)
        else:
            key = (ref.source_id, ref.revision)
            if key not in sources:
                sources[key] = _TextStats()
            sources[key].add_record(record, lengths)
        if grouped:
            documents[membership[record.record_id]].add_record(record, lengths)
    metadata_report = None
    if metadata is not None:
        fields = [_States() for _ in metadata.fields]
        for unit in metadata.units:
            for stats, value in zip(fields, unit.values):
                stats.add(value.status, value.value)
        metadata_report = {
            'unit_kind': metadata.unit_kind, 'unit_count': len(metadata.units),
            'fields': [{'field_id': f.field_id, 'title': f.title, 'kind': f.kind,
                        'counts': stats.report()}
                       for f, stats in zip(metadata.fields, fields)],
        }
    result = {
        'schema': PROFILE_SCHEMA, **pins,
        'methodology': {
            'missing': 'absent or null; denominator is all inputs in the scope',
            'blank': 'empty or nonempty Python str.isspace(); denominator is all inputs in the scope',
            'lengths_and_distinctness': 'all observed strings including empty; no normalization',
            'duplicate_observations': 'observed strings minus distinct exact strings',
            'codepoints': 'Python Unicode code points, not grapheme clusters',
            'cr_lf_breaks': 'CRLF counts once; standalone CR and LF count once each',
            'median': 'middle value or mean of the two middle values',
            'zero_denominator': 'null; length sum is zero when no strings are observed',
        },
        'overall': overall.report(),
        'by_matrix_column': [{'column_id': cid, 'profile': p.report()} for cid, p in columns.items()],
        'by_native_source': [{'source_id': sid, 'revision': rev, 'profile': p.report()}
                             for (sid, rev), p in sources.items()],
        'matrix_row_coverage': _coverage(rows.values()) if corpus.selection else None,
        'by_document': [{'document_id': d.document_id, 'profile': documents[d.document_id].report()}
                        for d in grouped.documents] if grouped else [],
        'document_coverage': _coverage(documents.values()) if grouped else None,
        'metadata': metadata_report,
    }
    return {**result, 'profile_sha256': _json_digest(result)}


def inspect_records(source, *, offset=0, page_size=50, statuses=None,
                    column_id=None, document_id=None, metadata=None,
                    include_text=False, include_metadata=False):
    """Inspect ordered source records with exact filtering and offset pagination.

    Defaults omit raw text and metadata values. Selecting a document preserves
    its explicit member order; otherwise order is the original corpus order.
    Page size controls this response only and is not a corpus ceiling.
    """
    corpus, grouped, metadata, pins = _inputs(source, metadata)
    if type(offset) is not int or offset < 0 or type(page_size) is not int or page_size < 1:
        raise ContractError('Inspection requires a nonnegative integer offset and positive page size')
    if type(include_text) is not bool or type(include_metadata) is not bool:
        raise ContractError('Inspection inclusion options must be boolean')
    if include_metadata and metadata is None:
        raise ContractError('No associated metadata was attached')
    wanted = None
    if statuses is not None:
        if not isinstance(statuses, (list, tuple)) or not statuses or any(
                not isinstance(s, ResultStatus) or s not in _STATES for s in statuses):
            raise ContractError('Inspection statuses must be a nonempty list of original input states')
        if len(set(statuses)) != len(statuses):
            raise ContractError('Duplicate inspection status')
        wanted = set(statuses)
    if column_id is not None and (not isinstance(column_id, str) or
            corpus.selection is None or column_id not in corpus.selection.column_ids):
        raise ContractError('Unknown selected text column')
    if document_id is not None:
        if grouped is None:
            raise ContractError('Document filter requires a grouped corpus')
        candidates = grouped.records_for(document_id)
    else:
        candidates = corpus.records
    matched = 0
    items = []
    for record in candidates:
        ref = record.reference
        if wanted is not None and record.status not in wanted:
            continue
        if column_id is not None and ref.column_id != column_id:
            continue
        if offset <= matched < offset + page_size:
            value = record.original_text
            row = {'record_id': record.record_id,
                   'source_kind': 'matrix' if isinstance(ref, TextCellRef) else 'native',
                   'reference': asdict(ref), 'status': record.status.value,
                   'text_sha256': record.text_sha256,
                   'whitespace_only': value is not None and value.isspace(),
                   'lengths': dict(zip(_METRICS, _lengths(value))) if value is not None else None}
            if include_text:
                row['original_text'] = value
            if include_metadata:
                row['metadata'] = {fid: {'status': v.status.value, 'value': v.value}
                                   for fid, v in metadata.for_unit(_unit(record)).items()}
            items.append(row)
        matched += 1
    return {'schema': INSPECTION_SCHEMA, **pins,
            'filters': {'statuses': [s.value for s in _STATES if s in wanted] if wanted is not None else None,
                        'column_id': column_id, 'document_id': document_id},
            'offset': offset, 'page_size': page_size, 'total_matched': matched,
            'next_offset': offset + len(items) if offset + len(items) < matched else None,
            'records': items}
