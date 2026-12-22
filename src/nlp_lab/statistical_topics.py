"""NLP-06E: local statistical topic discovery using count representations."""
from dataclasses import asdict, dataclass
from math import isfinite

from .contracts import ContractError, _json_digest
from .feature_transfer import feature_labels_from_fitted_model
from .representations import validate_representation
from .count_vectorization import MATRIX_SCHEMA


@dataclass(frozen=True)
class TopicOptions:
    topics: int
    max_iter: int = 20
    random_state: int = 42
    method: str = 'lda'
    missing: str = 'reject'

    def __post_init__(self):
        if (type(self.topics) is not int or self.topics < 1 or type(self.max_iter) is not int
                or self.max_iter < 1 or type(self.random_state) is not int
                or not 0 <= self.random_state < 2**32):
            raise ContractError('Invalid topic count, iterations or seed')
        if self.method not in ('lda', 'nmf') or self.missing not in ('reject', 'drop'):
            raise ContractError('Invalid topic method or missing policy')


def fit_statistical_topics(corpus, counts, vocabulary, options):
    """Fit local LDA or NMF on validated count vectors. Empty rows stay unassigned."""
    from .corpus import TextCorpus
    if not isinstance(corpus, TextCorpus) or not isinstance(options, TopicOptions):
        raise ContractError('Expected corpus and TopicOptions')
    validate_representation(counts)
    if counts['schema'] != MATRIX_SCHEMA:
        raise ContractError('Statistical topics require sparse count vectors')
    labels = feature_labels_from_fitted_model(vocabulary, counts)
    if (counts.get('corpus_id') != corpus.corpus_id or counts.get('corpus_sha256') != corpus.corpus_sha256
            or counts.get('selection_sha256') != (corpus.selection.selection_sha256 if corpus.selection else None)):
        raise ContractError('Topic vectors are not pinned to this corpus')
    rows = counts['rows']
    if len(rows) != len(corpus.records):
        raise ContractError('Topic row count mismatch')
    retained, excluded, entries = [], [], []
    for record, row in zip(corpus.records, rows):
        if (row['record_id'] != record.record_id or row['text_sha256'] != record.text_sha256
                or row['status'] != record.status.value):
            raise ContractError('Topic source identity mismatch')
        values = row['entries']
        if values is None:
            if options.missing == 'reject':
                raise ContractError('Missing topic input')
            excluded.append({'record_id': record.record_id, 'reason': 'missing'})
            continue
        if any(type(v) is not int or v < 0 for _, v in values):
            raise ContractError('Topic counts must be nonnegative integers')
        if not any(v for _, v in values):
            excluded.append({'record_id': record.record_id, 'reason': 'empty'})
            continue
        retained.append(record.record_id)
        entries.append(values)
    if not labels or not retained or options.topics > min(len(retained), len(labels)):
        raise ContractError('Topic count exceeds retained documents or vocabulary')
    try:
        import numpy as np
        from scipy.sparse import csr_matrix
        from sklearn.decomposition import LatentDirichletAllocation, NMF
    except ImportError as exc:
        raise ContractError('Explicit local scipy and scikit-learn installation required') from exc
    rr, cc, vv = [], [], []
    for i, row in enumerate(entries):
        for j, value in row:
            rr.append(i); cc.append(j); vv.append(value)
    X = csr_matrix((vv, (rr, cc)), shape=(len(retained), len(labels)), dtype=float)
    if options.method == 'lda':
        estimator = LatentDirichletAllocation(n_components=options.topics, max_iter=options.max_iter,
                                               random_state=options.random_state, learning_method='batch')
    else:
        estimator = NMF(n_components=options.topics, max_iter=options.max_iter,
                        random_state=options.random_state, init='nndsvda')
    weights = estimator.fit_transform(X)
    components = estimator.components_
    if not np.isfinite(weights).all() or not np.isfinite(components).all():
        raise ContractError('Nonfinite topic model output')
    body = {'schema': 'nlp-lab.statistical-topics@1', 'corpus_sha256': corpus.corpus_sha256,
            'vectors_sha256': counts['result_sha256'], 'vocabulary_sha256': vocabulary['model_sha256'],
            'options': asdict(options), 'terms': labels, 'components': components.tolist(),
            'documents': [{'record_id': rid, 'weights': w.tolist()} for rid, w in zip(retained, weights)],
            'excluded': excluded}
    return {**body, 'result_sha256': _json_digest(body)}


def inspect_topic(result, topic, *, top_terms=20):
    if (not isinstance(result, dict) or result.get('schema') != 'nlp-lab.statistical-topics@1'
            or result.get('result_sha256') != _json_digest({k:v for k,v in result.items() if k != 'result_sha256'})):
        raise ContractError('Invalid topic result checksum')
    if (type(topic) is not int or not 0 <= topic < len(result['components'])
            or type(top_terms) is not int or top_terms < 1):
        raise ContractError('Invalid topic or term count')
    values = result['components'][topic]
    ranked = sorted(range(len(values)), key=lambda i: (-values[i], i))[:top_terms]
    return [{'term': result['terms'][i], 'weight': values[i]} for i in ranked]
