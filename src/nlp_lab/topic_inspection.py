"""NLP-06G: vocabulary inspection for statistical and embedding topics."""
from collections import Counter

from .contracts import ContractError, _json_digest
from .representations import validate_representation
from .count_vectorization import MATRIX_SCHEMA
from .feature_transfer import feature_labels_from_fitted_model


def inspect_statistical_vocabulary(result, *, top_terms=20):
    from .statistical_topics import inspect_topic
    if type(top_terms) is not int or top_terms < 1:
        raise ContractError('top_terms must be positive')
    if not isinstance(result, dict) or not isinstance(result.get('components'), list):
        raise ContractError('Expected statistical topic result')
    return [{'topic': i, 'terms': inspect_topic(result, i, top_terms=top_terms)}
            for i in range(len(result['components']))]


def inspect_embedding_vocabulary(result, corpus, counts, vocabulary, *, top_terms=20):
    """Rank observed terms by frequency within each embedding cluster."""
    if (not isinstance(result, dict) or result.get('schema') != 'nlp-lab.embedding-topics@1'
            or result.get('result_sha256') != _json_digest({k:v for k,v in result.items() if k != 'result_sha256'})
            or result.get('corpus_sha256') != corpus.corpus_sha256):
        raise ContractError('Embedding topic result does not match source')
    if type(top_terms) is not int or top_terms < 1:
        raise ContractError('top_terms must be positive')
    validate_representation(counts)
    if (counts['schema'] != MATRIX_SCHEMA or counts.get('corpus_id') != corpus.corpus_id
            or counts.get('corpus_sha256') != corpus.corpus_sha256
            or counts.get('selection_sha256') != (corpus.selection.selection_sha256 if corpus.selection else None)):
        raise ContractError('Count vectors do not match corpus')
    terms = feature_labels_from_fitted_model(vocabulary, counts)
    rows = {r['record_id']: r for r in counts['rows']}
    if set(rows) != {r.record_id for r in corpus.records}:
        raise ContractError('Count record IDs differ')
    for record in corpus.records:
        row = rows[record.record_id]
        if row['text_sha256'] != record.text_sha256 or row['status'] != record.status.value:
            raise ContractError('Count source text differs')
    seen = set()
    topics = []
    for group in result['topics']:
        cid = group['cluster']
        ids = [a['record_id'] for a in result['clustering']['assignments'] if a['cluster'] == cid]
        frequencies, documents = Counter(), Counter()
        for rid in ids:
            if rid not in rows or rid in seen or rows[rid]['entries'] is None:
                raise ContractError('Invalid topic document identity')
            seen.add(rid)
            for index, value in rows[rid]['entries']:
                if type(value) is not int or value < 0:
                    raise ContractError('Expected nonnegative counts')
                if value:
                    frequencies[index] += value
                    documents[index] += 1
        ranked = sorted(frequencies, key=lambda i: (-frequencies[i], terms[i]))[:top_terms]
        topics.append({'topic': cid, 'noise': group['noise'], 'document_count': len(ids),
                       'terms': [{'term': terms[i], 'frequency': frequencies[i],
                                  'document_frequency': documents[i]} for i in ranked]})
    body = {'schema': 'nlp-lab.embedding-topic-vocabulary@1',
            'topic_sha256': result['result_sha256'], 'counts_sha256': counts['result_sha256'],
            'vocabulary_sha256': vocabulary['model_sha256'], 'topics': topics}
    return {**body, 'result_sha256': _json_digest(body)}
