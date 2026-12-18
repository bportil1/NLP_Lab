"""NLP-03D: immutable fitted bag-of-words and sparse count vectors.

Fit uses training records only. Transform reuses the fitted vocabulary and never
silently adds terms. All sparse rows retain input record order and identities.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .tokenization import TokenizationConfig, tokenize_text

MODEL_SCHEMA = 'nlp-lab.count-vectorizer@1'
MATRIX_SCHEMA = 'nlp-lab.sparse-count-matrix@1'


@dataclass(frozen=True)
class CountVectorizerConfig:
    casefold: bool = True
    include_punctuation: bool = False
    min_term_frequency: int = 1
    min_document_frequency: int = 1
    binary: bool = False

    def __post_init__(self):
        if type(self.casefold) is not bool or type(self.include_punctuation) is not bool or type(self.binary) is not bool:
            raise ContractError('Count vectorizer flags must be boolean')
        if type(self.min_term_frequency) is not int or self.min_term_frequency < 1:
            raise ContractError('min_term_frequency must be positive')
        if type(self.min_document_frequency) is not int or self.min_document_frequency < 1:
            raise ContractError('min_document_frequency must be positive')


def _terms(text: str, config: CountVectorizerConfig) -> list[str]:
    tokens = tokenize_text(text, TokenizationConfig(level='word', include_punctuation=config.include_punctuation))
    return [token['text'].casefold() if config.casefold else token['text'] for token in tokens]


def fit_count_vectorizer(corpus: TextCorpus, config: CountVectorizerConfig = CountVectorizerConfig()) -> dict:
    """Fit a deterministic, training-corpus-pinned vocabulary, sorted lexically."""
    if not isinstance(corpus, TextCorpus) or not isinstance(config, CountVectorizerConfig):
        raise ContractError('Expected TextCorpus and CountVectorizerConfig')
    tf, df = Counter(), Counter()
    observed = 0
    for record in corpus.records:
        if record.original_text is None:
            continue
        observed += 1
        terms = _terms(record.original_text, config)
        tf.update(terms)
        df.update(set(terms))
    selected = sorted(term for term in tf if tf[term] >= config.min_term_frequency
                      and df[term] >= config.min_document_frequency)
    model = {'schema': MODEL_SCHEMA, 'training_corpus_id': corpus.corpus_id,
             'training_corpus_sha256': corpus.corpus_sha256,
             'config': asdict(config), 'observed_training_records': observed,
             'terms': [{'term_id': i, 'term': term, 'term_frequency': tf[term],
                        'document_frequency': df[term]} for i, term in enumerate(selected)]}
    model['model_sha256'] = _json_digest(model)
    return model


def _validate_model(model: dict) -> tuple[CountVectorizerConfig, dict[str, int]]:
    if not isinstance(model, dict) or model.get('schema') != MODEL_SCHEMA:
        raise ContractError('Expected fitted count vectorizer model')
    payload = {k: v for k, v in model.items() if k != 'model_sha256'}
    if model.get('model_sha256') != _json_digest(payload):
        raise ContractError('Count vectorizer model checksum mismatch')
    try:
        config = CountVectorizerConfig(**model['config'])
        entries = model['terms']
        if not isinstance(entries, list):
            raise ValueError('Invalid vocabulary')
        terms = [entry['term'] for entry in entries]
        if any(not isinstance(term, str) for term in terms) or terms != sorted(set(terms)):
            raise ValueError('Vocabulary must contain unique lexically sorted terms')
        if any(entry['term_id'] != i for i, entry in enumerate(entries)):
            raise ValueError('Term IDs must be contiguous')
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError('Invalid fitted count vectorizer model') from exc
    return config, {term: i for i, term in enumerate(terms)}


def transform_count_corpus(corpus: TextCorpus, model: dict) -> dict:
    """Return sparse rows with sorted [column_id, count] pairs; no vocabulary growth."""
    if not isinstance(corpus, TextCorpus):
        raise ContractError('Expected TextCorpus')
    config, lookup = _validate_model(model)
    rows = []
    unknown_total = 0
    for record in corpus.records:
        text = record.original_text
        if text is None:
            rows.append({'record_id': record.record_id, 'status': record.status.value,
                         'text_sha256': None, 'entries': None, 'unknown_token_count': None})
            continue
        tokens = _terms(text, config)
        counts = Counter(lookup[t] for t in tokens if t in lookup)
        unknown = sum(1 for t in tokens if t not in lookup)
        unknown_total += unknown
        entries = [[idx, 1 if config.binary else counts[idx]] for idx in sorted(counts)]
        rows.append({'record_id': record.record_id, 'status': record.status.value,
                     'text_sha256': record.text_sha256, 'entries': entries,
                     'unknown_token_count': unknown})
    result = {'schema': MATRIX_SCHEMA, 'corpus_id': corpus.corpus_id,
              'corpus_sha256': corpus.corpus_sha256,
              'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
              'model_sha256': model['model_sha256'], 'shape': [len(rows), len(lookup)],
              'unknown_token_count': unknown_total, 'rows': rows}
    result['result_sha256'] = _json_digest(result)
    return result


def fit_transform_count_corpus(corpus: TextCorpus, config: CountVectorizerConfig = CountVectorizerConfig()) -> tuple[dict, dict]:
    model = fit_count_vectorizer(corpus, config)
    return model, transform_count_corpus(corpus, model)
