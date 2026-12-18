"""NLP-03I: read-only, chart-ready inspection of fitted numerical text representations.

Comparisons are descriptive, never semantic-quality or model-performance claims.
"""
from __future__ import annotations

from math import sqrt, isfinite

from .contracts import ContractError, _json_digest
from .representations import validate_representation
from .embeddings import RESULT_SCHEMA as EMBEDDING_SCHEMA

REPORT_SCHEMA = 'nlp-lab.representation-inspection@1'
COMPARISON_SCHEMA = 'nlp-lab.representation-comparison@1'


def _check_embedding(value):
    if not isinstance(value, dict) or value.get('schema') != EMBEDDING_SCHEMA:
        raise ContractError('Unsupported embedding artifact')
    if value.get('result_sha256') != _json_digest({k: v for k, v in value.items() if k != 'result_sha256'}):
        raise ContractError('Embedding checksum mismatch')
    width = value.get('dimensions')
    if type(width) is not int or width < 1 or value.get('level') not in ('word', 'sentence', 'document'):
        raise ContractError('Invalid embedding dimensions or level')
    rows = value.get('rows')
    if not isinstance(rows, list):
        raise ContractError('Invalid embedding rows')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('record_id'), str) or not row['record_id'] or row['record_id'] in seen:
            raise ContractError('Invalid embedding record identity')
        seen.add(row['record_id'])
        units = row.get('units')
        if units is None:
            if row.get('text_sha256') is not None:
                raise ContractError('Missing embedding row has observed text hash')
            continue
        if row.get('text_sha256') is None or not isinstance(units, list):
            raise ContractError('Invalid observed embedding row')
        for unit in units:
            if not isinstance(unit, dict) or type(unit.get('start')) is not int or type(unit.get('end')) is not int or not 0 <= unit['start'] <= unit['end']:
                raise ContractError('Invalid embedding unit span')
            vector = unit.get('vector')
            if vector is not None and (not isinstance(vector, list) or len(vector) != width or any(type(x) not in (int, float) or not isfinite(x) for x in vector)):
                raise ContractError('Invalid embedding unit vector')
    return value


def inspect_representation(value: dict, *, offset: int = 0, limit: int = 100) -> dict:
    """Return paginated per-record statistics and chart-ready scalar series.

    No dense materialization is performed for sparse inputs. Pagination only
    limits returned rows, never the number of records analyzed.
    """
    if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
        raise ContractError('offset must be nonnegative and limit positive')
    if not isinstance(value, dict):
        raise ContractError('Representation must be a mapping')
    embedding = value.get('schema') == EMBEDDING_SCHEMA
    if embedding:
        _check_embedding(value)
        dimensions = value['dimensions']
    else:
        validate_representation(value)
        dimensions = value['shape'][1]
    source_rows = value['rows']
    missing = observed = empty = nonzero_total = 0
    inspected = []
    for index, row in enumerate(source_rows):
        if embedding:
            units = row['units']
            absent = units is None
            vectors = [] if absent else [unit['vector'] for unit in units if unit['vector'] is not None]
            unit_count = None if absent else len(units)
            nnz = None if absent else sum(sum(1 for v in vector if v != 0) for vector in vectors)
            squared = None if absent else sum(sum(v * v for v in vector) for vector in vectors)
        else:
            entries = row['entries']
            absent = entries is None
            unit_count = None
            if absent:
                nnz = squared = None
            elif value['schema'] == 'nlp-lab.numeric-dense@1':
                nnz = sum(1 for v in entries if v != 0)
                squared = sum(v * v for v in entries)
            else:
                nnz = sum(1 for _, v in entries if v != 0)
                squared = sum(v * v for _, v in entries)
        if absent:
            missing += 1
        else:
            observed += 1
            nonzero_total += nnz
            if nnz == 0:
                empty += 1
        if offset <= index < offset + limit:
            entry = {'record_id': row['record_id'], 'status': row.get('status'),
                     'missing': absent, 'nonzero_values': nnz,
                     'l2_norm': None if squared is None else sqrt(squared)}
            if embedding:
                entry['unit_count'] = unit_count
            inspected.append(entry)
    report = {'schema': REPORT_SCHEMA, 'source_schema': value['schema'],
              'source_sha256': value['result_sha256'], 'corpus_id': value.get('corpus_id'),
              'corpus_sha256': value.get('corpus_sha256'), 'dimensions': dimensions,
              'record_count': len(source_rows), 'observed_count': observed,
              'missing_count': missing, 'zero_row_count': empty,
              'nonzero_value_count': nonzero_total, 'offset': offset,
              'limit': limit, 'rows': inspected,
              'charts': {'nonzero_by_record': [{'record_id': r['record_id'], 'value': r['nonzero_values']} for r in inspected],
                         'l2_by_record': [{'record_id': r['record_id'], 'value': r['l2_norm']} for r in inspected]}}
    report['result_sha256'] = _json_digest(report)
    return report


def compare_representations(values: dict[str, dict], *, offset: int = 0, limit: int = 100) -> dict:
    """Compare independently validated artifacts by stable record identity.

    Record order may differ; sets of IDs and source corpus revisions must match.
    Embedding and numeric dimensionality need not match. No similarity inference.
    """
    if not isinstance(values, dict) or not values or any(not isinstance(name, str) or not name for name in values):
        raise ContractError('Provide a nonempty named representation mapping')
    reports = {name: inspect_representation(value, offset=offset, limit=limit) for name, value in sorted(values.items())}
    originals = list(values.values())
    reference = originals[0]
    reference_ids = {row['record_id'] for row in reference['rows']}
    for value in originals[1:]:
        if {row['record_id'] for row in value['rows']} != reference_ids:
            raise ContractError('Cannot compare representations with different record identities')
        if value.get('corpus_sha256') != reference.get('corpus_sha256') or value.get('corpus_id') != reference.get('corpus_id'):
            raise ContractError('Cannot compare representations from different corpus revisions')
    result = {'schema': COMPARISON_SCHEMA, 'corpus_id': reference.get('corpus_id'),
              'corpus_sha256': reference.get('corpus_sha256'),
              'representations': reports,
              'chart': [{'name': name, 'dimensions': report['dimensions'],
                         'observed': report['observed_count'], 'missing': report['missing_count'],
                         'zero_rows': report['zero_row_count'], 'nonzero_values': report['nonzero_value_count']}
                        for name, report in reports.items()]}
    result['result_sha256'] = _json_digest(result)
    return result
