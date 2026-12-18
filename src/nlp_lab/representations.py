"""NLP-03F: validated sparse/dense row-aligned numerical representation contracts.

Dense materialization is explicit. Missing rows remain None; empty observed rows
become all-zero vectors. This module never mutates the originating representation.
"""
from __future__ import annotations

from math import isfinite
from .contracts import ContractError, _json_digest

SPARSE_SCHEMA = 'nlp-lab.numeric-sparse@1'
DENSE_SCHEMA = 'nlp-lab.numeric-dense@1'
SOURCE_SCHEMAS = {'nlp-lab.sparse-count-matrix@1', 'nlp-lab.sparse-tfidf-matrix@1', SPARSE_SCHEMA, DENSE_SCHEMA}


def validate_representation(value: dict) -> dict:
    """Validate shape, IDs, missingness, ordered entries, numeric finiteness and digest."""
    if not isinstance(value, dict) or value.get('schema') not in SOURCE_SCHEMAS:
        raise ContractError('Unsupported numerical representation schema')
    if value.get('result_sha256') != _json_digest({k: v for k, v in value.items() if k != 'result_sha256'}):
        raise ContractError('Numerical representation checksum mismatch')
    shape = value.get('shape')
    if (not isinstance(shape, list) or len(shape) != 2 or
        any(type(v) is not int or v < 0 for v in shape)):
        raise ContractError('Shape must contain nonnegative row and column counts')
    rows = value.get('rows')
    if not isinstance(rows, list) or len(rows) != shape[0]:
        raise ContractError('Row count does not match shape')
    dense = value['schema'] == DENSE_SCHEMA
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('record_id'), str) or not row['record_id'] or row['record_id'] in ids:
            raise ContractError('Record identities must be unique nonempty strings')
        ids.add(row['record_id'])
        entries = row.get('entries')
        if entries is None:
            if row.get('text_sha256') is not None:
                raise ContractError('Missing numerical row has observed text hash')
            continue
        if row.get('text_sha256') is None:
            raise ContractError('Observed numerical row lacks text hash')
        if not isinstance(entries, list):
            raise ContractError('Entries must be a list or null')
        if dense:
            if len(entries) != shape[1]:
                raise ContractError('Dense row width mismatch')
            values = entries
        else:
            last = -1
            values = []
            for entry in entries:
                if not isinstance(entry, list) or len(entry) != 2 or type(entry[0]) is not int or not last < entry[0] < shape[1]:
                    raise ContractError('Sparse indices must be unique, ascending and in range')
                last = entry[0]
                values.append(entry[1])
        if any(type(v) not in (int, float) or not isfinite(v) for v in values):
            raise ContractError('Numerical entries must be finite numbers')
    return value


def as_sparse(value: dict) -> dict:
    """Create a canonical sparse representation; zero entries are omitted."""
    validate_representation(value)
    rows = []
    for row in value['rows']:
        entries = row['entries']
        if entries is not None:
            entries = ([[i, v] for i, v in enumerate(entries) if v != 0]
                       if value['schema'] == DENSE_SCHEMA else
                       [[i, v] for i, v in entries if v != 0])
        rows.append({**row, 'entries': entries})
    result = {**value, 'schema': SPARSE_SCHEMA, 'rows': rows}
    result.pop('result_sha256', None)
    result['result_sha256'] = _json_digest(result)
    return result


def as_dense(value: dict, *, max_cells: int | None = None) -> dict:
    """Explicit dense conversion, with optional caller-defined allocation budget.

    max_cells is an opt-in resource guard, not an imposed dataset-size ceiling.
    """
    validate_representation(value)
    if max_cells is not None and (type(max_cells) is not int or max_cells < 0):
        raise ContractError('max_cells must be a nonnegative integer or null')
    count = value['shape'][0] * value['shape'][1]
    if max_cells is not None and count > max_cells:
        raise ContractError('Requested dense materialization exceeds caller budget')
    rows = []
    for row in value['rows']:
        entries = row['entries']
        if entries is not None:
            if value['schema'] == DENSE_SCHEMA:
                entries = list(entries)
            else:
                dense = [0] * value['shape'][1]
                for i, v in entries:
                    dense[i] = v
                entries = dense
        rows.append({**row, 'entries': entries})
    result = {**value, 'schema': DENSE_SCHEMA, 'rows': rows}
    result.pop('result_sha256', None)
    result['result_sha256'] = _json_digest(result)
    return result
