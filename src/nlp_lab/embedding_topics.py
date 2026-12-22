"""NLP-06F: discover candidate topics from local document embeddings."""
from math import sqrt

from .contracts import ContractError, _json_digest
from .embeddings import RESULT_SCHEMA
from .ml_clustering import run_ml_clustering, validate_ml_clustering


def discover_embedding_topics(corpus, embeddings, options, *, parameter_grid, representatives=5):
    """Cluster document vectors and rank representatives by cosine to cluster mean."""
    if not isinstance(embeddings, dict) or embeddings.get('schema') != RESULT_SCHEMA or embeddings.get('level') != 'document':
        raise ContractError('Document embeddings required')
    if type(representatives) is not int or representatives < 1:
        raise ContractError('representatives must be positive')
    result = run_ml_clustering(corpus, embeddings, options, parameter_grid=parameter_grid)
    validate_ml_clustering(result, corpus, embeddings, options)
    vectors = {r['record_id']: r['units'][0]['vector'] for r in embeddings['rows']
               if r['units'] and r['units'][0]['vector'] is not None}
    groups = {}
    for assignment in result['assignments']:
        groups.setdefault(assignment['cluster'], []).append(assignment['record_id'])
    topics = []
    for cluster, ids in sorted(groups.items()):
        width = embeddings['dimensions']
        center = [sum(vectors[r][j] for r in ids) / len(ids) for j in range(width)]
        norm = sqrt(sum(v*v for v in center))
        scores = []
        for rid in ids:
            vector = vectors[rid]
            length = sqrt(sum(v*v for v in vector))
            score = sum(a*b for a,b in zip(vector, center)) / (length*norm) if length and norm else None
            scores.append({'record_id': rid, 'cosine': score})
        scores.sort(key=lambda r: (r['cosine'] is None, -(r['cosine'] or 0), r['record_id']))
        topics.append({'cluster': cluster, 'noise': cluster == -1, 'count': len(ids),
                       'mean_vector': center, 'representatives': scores[:representatives]})
    body = {'schema': 'nlp-lab.embedding-topics@1', 'corpus_sha256': corpus.corpus_sha256,
            'embedding_sha256': embeddings['result_sha256'], 'clustering': result, 'topics': topics,
            'ranking': 'cosine_to_unscaled_mean'}
    return {**body, 'result_sha256': _json_digest(body)}
