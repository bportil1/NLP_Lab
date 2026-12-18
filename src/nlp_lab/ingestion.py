"""Explicit, read-only local ingestion into the canonical NLP corpus.

Native delimited inputs are not matrix exports. Only an explicit Shared
envelope (or an explicitly paired export and manifest) uses Shared's decoder.
No discovery, normalization, segmentation, registration, persistence or network.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from threading import RLock

from .contracts import (ContractError, MatrixTextBinding, NativeTextRef,
                        ResultStatus, SharedContractUnavailable, TextCellRef,
                        bind_matrix_text_selection, _id, _ids, _json, _json_digest)
from .corpus import TextCorpus, TextRecord

NATIVE_INGEST_SCHEMA = 'nlp-lab.native-ingestion@1'
_CSV_LOCK = RLock()


@dataclass(frozen=True)
class NativeIngestion:
    """A corpus plus the explicit import recipe and original raw-byte pin.

    Source identity originates with the caller; positional unit IDs are valid
    only within the fingerprinted revision. This is not a storage format.
    """
    corpus: TextCorpus
    source_id: str
    revision: str
    raw_sha256: str
    byte_count: int
    format: str
    encoding: str
    columns: tuple[str, ...] | None


def _utf8(data: bytes, encoding: str) -> str:
    if not isinstance(data, bytes):
        raise ContractError('Ingestion requires original bytes')
    if encoding not in ('utf-8', 'utf-8-sig'):
        raise ContractError('Choose utf-8 or explicit utf-8-sig encoding')
    try:
        return data.decode(encoding, errors='strict')
    except UnicodeError as exc:
        raise ContractError('Input is not valid UTF-8') from exc


def _read_file(path: str | Path) -> bytes:
    # Only a caller-selected regular file; no directory walking or URL handling.
    try:
        path = Path(path)
        if not path.is_file():
            raise ContractError('Input must be an explicitly selected regular file')
        return path.read_bytes()
    except ContractError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise ContractError('Cannot read selected local file') from exc


@contextmanager
def _delimited(text: str, fmt: str):
    """Use the standard parser without its small default field-size ceiling.

    csv.field_size_limit is process-global. Serialize our own parsing calls and
    restore the previous setting even on failure; unrelated CSV callers in the
    same process do not share this lock. Never change it on module import.
    """
    with _CSV_LOCK:
        previous = csv.field_size_limit()
        limit = sys.maxsize
        # C long can be narrower than Py_ssize_t on some platforms.
        while True:
            try:
                csv.field_size_limit(limit)
                break
            except OverflowError:
                limit //= 10
        try:
            yield csv.reader(StringIO(text, newline=''),
                             delimiter=',' if fmt == 'csv' else '\t',
                             strict=True)
        except csv.Error as exc:
            raise ContractError('Malformed delimited input') from exc
        finally:
            csv.field_size_limit(previous)


def _strict_json(text: str):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ContractError('Duplicate JSON object key')
            obj[key] = value
        return obj

    def reject_constant(_):
        raise ContractError('Nonstandard JSON numeric constant')

    try:
        return json.loads(text, object_pairs_hook=unique, parse_constant=reject_constant)
    except ContractError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ContractError('Malformed or unsupported JSON input') from exc


def _record(ref, values, key):
    if key not in values:
        return TextRecord(ref, ResultStatus.ABSENT)
    value = values[key]
    if value is None:
        return TextRecord(ref, ResultStatus.NULL)
    if not isinstance(value, str):
        raise ContractError('Selected text value must be a string or null; no coercion')
    return TextRecord.from_text(ref, value)


def ingest_native_bytes(data: bytes, *, corpus_id: str, source_id: str,
                        format: str, columns=None, encoding: str = 'utf-8') -> NativeIngestion:
    """Read one native file's bytes using an explicit format and selection.

    csv/tsv: header present, unique nonempty titles, selected exact titles.
    json: array of objects with explicit selected keys, or array of strings/null
    when columns is None. Missing keys and nulls are distinct in object mode.
    text: one whole document, even if empty; columns must be None.
    """
    _id(corpus_id, 'corpus_id')
    _id(source_id, 'source_id')
    if format not in ('csv', 'tsv', 'json', 'text'):
        raise ContractError('Choose native csv, tsv, json or text format')
    if format in ('csv', 'tsv') or columns is not None:
        if format == 'text':
            raise ContractError('Plain text does not have selectable columns')
        columns = _ids(columns, 'columns')
    text = _utf8(data, encoding)
    raw_hash = sha256(data).hexdigest()
    layout = ('object-array' if columns is not None else 'text-array') if format == 'json' else (
        'header-present' if format in ('csv', 'tsv') else 'whole-document')
    revision = _json_digest({'schema': NATIVE_INGEST_SCHEMA, 'raw_sha256': raw_hash,
                             'format': format, 'encoding': encoding, 'layout': layout})

    def ref(*parts):
        return NativeTextRef(source_id, revision, _json(list(parts)))

    records = []
    if format in ('csv', 'tsv'):
        with _delimited(text, format) as reader:
            header = _ids(next(reader, []), 'header')
            indices = {name: i for i, name in enumerate(header)}
            if any(col not in indices for col in columns):
                raise ContractError('Unknown selected delimited column')
            for i, row in enumerate(reader):
                if len(row) != len(header):
                    raise ContractError(f'Delimited data record {i + 1} has incorrect width')
                for col in columns:
                    records.append(TextRecord.from_text(ref('row', i, 'field', col),
                                                        row[indices[col]]))
    elif format == 'json':
        rows = _strict_json(text)
        if not isinstance(rows, list):
            raise ContractError('JSON native input must be a top-level array')
        for i, row in enumerate(rows):
            if columns is None:
                records.append(_record(ref('row', i), {0: row}, 0))
            else:
                if not isinstance(row, dict):
                    raise ContractError(f'JSON data record {i + 1} must be an object')
                for col in columns:
                    records.append(_record(ref('row', i, 'field', col), row, col))
    else:
        records.append(TextRecord.from_text(ref('document'), text))
    return NativeIngestion(TextCorpus(corpus_id, tuple(records)), source_id, revision,
                           raw_hash, len(data), format, encoding, columns)


def ingest_native_file(path: str | Path, **options) -> NativeIngestion:
    """Read an explicitly supplied local file once; never write it."""
    return ingest_native_bytes(_read_file(path), **options)


def _matrix_payload(payload: dict) -> dict:
    """Take an independent JSON manifest snapshot before binding and decoding."""
    if not isinstance(payload, dict):
        raise ContractError('Expected an explicit Shared matrix export')
    return {'schema': payload.get('schema'), 'text': payload.get('text'),
            'manifest': json.loads(_json(payload.get('manifest')))}


def _decode_matrix_payload(payload: dict) -> dict:
    """Decode an already bound payload using the canonical Shared decoder."""
    try:
        from pah_shared import decode_matrix_delimited_records, TableContractError
    except ImportError as exc:
        raise SharedContractUnavailable('PAH_Shared matrix decoder is required') from exc
    manifest = payload['manifest']
    try:
        with _delimited(payload['text'], manifest['format']) as reader:
            return decode_matrix_delimited_records(reader, manifest)
    except TableContractError as exc:
        raise ContractError(f'Invalid Shared matrix export: {exc}') from exc


def _matrix_corpus(corpus_id, selection, values):
    return TextCorpus.create(corpus_id, (
        _record(TextCellRef(selection.binding, row, col), values[row], col)
        for row in selection.row_ids for col in selection.column_ids
    ), selection=selection)


def ingest_matrix_export(payload: dict, *, corpus_id: str, column_ids, row_ids=None,
                         expected_binding: MatrixTextBinding | None = None) -> TextCorpus:
    """Validate and decode the complete Shared export before forming a selection.

    The caller retains the original envelope. A binding detects changes but
    does not authenticate the producer, replay transformations or grant access.
    All rows and columns are decoded, including unselected ones.
    """
    _id(corpus_id, 'corpus_id')
    payload = _matrix_payload(payload)
    selection = bind_matrix_text_selection(payload, column_ids=column_ids,
                                           row_ids=row_ids, expected_binding=expected_binding)
    decoded = _decode_matrix_payload(payload)
    return _matrix_corpus(corpus_id, selection, {r['id']: r['values'] for r in decoded['rows']})


def _matrix_file_payload(text_path: str | Path, manifest_path: str | Path) -> dict:
    try:
        from pah_shared import MATRIX_EXPORT_SCHEMA
    except ImportError as exc:
        raise SharedContractUnavailable('PAH_Shared matrix exchange API is required') from exc
    text = _utf8(_read_file(text_path), 'utf-8')
    manifest = _strict_json(_utf8(_read_file(manifest_path), 'utf-8'))
    return {'schema': MATRIX_EXPORT_SCHEMA, 'text': text, 'manifest': manifest}


def ingest_matrix_files(text_path: str | Path, manifest_path: str | Path, **options) -> TextCorpus:
    """Explicitly pair local Shared delimited bytes and a UTF-8 JSON sidecar.

    No filename inference, implicit null decoding or selection of a preview.
    """
    return ingest_matrix_export(_matrix_file_payload(text_path, manifest_path), **options)
