"""NLP-06M: descriptive unusual-text and procedure review candidates."""
from collections import Counter
from math import sqrt

from .contracts import ContractError, _json_digest
from .count_vectorization import MATRIX_SCHEMA
from .representations import validate_representation
from .process_discovery import discover_process_variants


def unusual_text(corpus, counts, *, min_distance):
    """Score cosine distance to the corpus mean count vector, without densifying."""
    if type(min_distance) not in (int, float) or not 0 <= min_distance <= 1:
        raise ContractError('min_distance must be between zero and one')
    validate_representation(counts)
    if (counts['schema'] != MATRIX_SCHEMA or counts.get('corpus_id') != corpus.corpus_id
            or counts.get('corpus_sha256') != corpus.corpus_sha256
            or counts.get('selection_sha256') != (corpus.selection.selection_sha256 if corpus.selection else None)):
        raise ContractError('Count vectors do not match corpus')
    if len(counts['rows']) != len(corpus.records):
        raise ContractError('Count row count differs')
    rows, excluded, sums = [], [], Counter()
    for record, row in zip(corpus.records, counts['rows']):
        if (row['record_id'] != record.record_id or row['text_sha256'] != record.text_sha256
                or row['status'] != record.status.value):
            raise ContractError('Count source identity differs')
        entries = row['entries']
        if entries is None:
            excluded.append({'record_id': record.record_id, 'reason': 'missing'})
            continue
        if any(type(v) is not int or v < 0 for _,v in entries):
            raise ContractError('Expected nonnegative counts')
        if not any(v for _,v in entries):
            excluded.append({'record_id': record.record_id, 'reason': 'empty'})
            continue
        rows.append((record.record_id, entries))
        for i, value in entries:
            sums[i] += value
    norm = sqrt(sum(v*v for v in sums.values()))
    scores = []
    for rid, entries in rows:
        length = sqrt(sum(v*v for _,v in entries))
        cosine = sum(v*sums[i] for i,v in entries) / (length*norm)
        distance = max(0.0, min(1.0, 1.0-cosine))
        scores.append({'record_id': rid, 'distance': distance, 'flagged': distance >= min_distance})
    scores.sort(key=lambda r: (-r['distance'], r['record_id']))
    body = {'schema': 'nlp-lab.unusual-text@1', 'corpus_sha256': corpus.corpus_sha256,
            'counts_sha256': counts['result_sha256'], 'min_distance': min_distance,
            'scores': scores, 'excluded': excluded}
    return {**body, 'result_sha256': _json_digest(body)}


def unusual_procedures(corpus, procedural, *, max_permutations, max_variant_count=1):
    """Flag infrequent exact recorded graph variants for review."""
    if type(max_variant_count) is not int or max_variant_count < 1:
        raise ContractError('max_variant_count must be positive')
    report = discover_process_variants(corpus, procedural, max_permutations=max_permutations)
    variants = [{'variant_id': v['variant_id'], 'count': v['count'], 'support': v['support'],
                 'record_ids': v['record_ids'], 'flagged': v['count'] <= max_variant_count}
                for v in report['variants']]
    body = {'schema': 'nlp-lab.unusual-procedures@1', 'process_sha256': report['result_sha256'],
            'max_variant_count': max_variant_count, 'variants': variants, 'excluded': report['excluded']}
    return {**body, 'result_sha256': _json_digest(body)}
