"""NLP-03E: fitted sparse TF-IDF, with explicit training-only IDF weights."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import log, sqrt, isfinite

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .count_vectorization import (CountVectorizerConfig, fit_count_vectorizer,
                                  transform_count_corpus, _validate_model)

MODEL_SCHEMA = 'nlp-lab.tfidf-model@1'
MATRIX_SCHEMA = 'nlp-lab.sparse-tfidf-matrix@1'


@dataclass(frozen=True)
class TfidfConfig:
    casefold: bool = True
    include_punctuation: bool = False
    min_term_frequency: int = 1
    min_document_frequency: int = 1
    smooth_idf: bool = True
    sublinear_tf: bool = False
    norm: str = 'l2'  # 'none', 'l1', or 'l2'

    def __post_init__(self):
        for name in ('casefold', 'include_punctuation', 'smooth_idf', 'sublinear_tf'):
            if type(getattr(self, name)) is not bool:
                raise ContractError(f'{name} must be boolean')
        for name in ('min_term_frequency', 'min_document_frequency'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ContractError(f'{name} must be a positive integer')
        if self.norm not in ('none', 'l1', 'l2') or not isinstance(self.norm, str):
            raise ContractError('norm must be none, l1 or l2')


def fit_tfidf(corpus: TextCorpus, config: TfidfConfig = TfidfConfig()) -> dict:
    if not isinstance(corpus, TextCorpus) or not isinstance(config, TfidfConfig):
        raise ContractError('Expected TextCorpus and TfidfConfig')
    counts = fit_count_vectorizer(corpus, CountVectorizerConfig(
        casefold=config.casefold, include_punctuation=config.include_punctuation,
        min_term_frequency=config.min_term_frequency,
        min_document_frequency=config.min_document_frequency))
    n = counts['observed_training_records']
    terms = []
    for entry in counts['terms']:
        df = entry['document_frequency']
        # Smoothed IDF: log((1 + N)/(1 + df)) + 1;
        # unsmoothed: log(N/df) + 1. Selected terms always have df >= 1.
        idf = 1.0 + (log((1 + n) / (1 + df)) if config.smooth_idf else log(n / df))
        terms.append({**entry, 'idf': idf})
    model = {'schema': MODEL_SCHEMA, 'config': asdict(config),
             'count_model': counts, 'terms': terms,
             'training_corpus_id': corpus.corpus_id,
             'training_corpus_sha256': corpus.corpus_sha256,
             'observed_training_records': n}
    model['model_sha256'] = _json_digest(model)
    return model


def _validate(model: dict) -> tuple[TfidfConfig, dict]:
    if not isinstance(model, dict) or model.get('schema') != MODEL_SCHEMA:
        raise ContractError('Expected TF-IDF model')
    if model.get('model_sha256') != _json_digest({k:v for k,v in model.items() if k != 'model_sha256'}):
        raise ContractError('TF-IDF model checksum mismatch')
    try:
        config = TfidfConfig(**model['config'])
        count_model = model['count_model']
        count_config, _ = _validate_model(count_model)
        if (count_config.casefold != config.casefold or
            count_config.include_punctuation != config.include_punctuation or
            count_config.min_term_frequency != config.min_term_frequency or
            count_config.min_document_frequency != config.min_document_frequency or
            count_config.binary):
            raise ValueError('Count-model configuration mismatch')
        if model['training_corpus_sha256'] != count_model['training_corpus_sha256'] or model['training_corpus_id'] != count_model['training_corpus_id']:
            raise ValueError('Training corpus mismatch')
        if model['observed_training_records'] != count_model['observed_training_records']:
            raise ValueError('Training record count mismatch')
        if len(model['terms']) != len(count_model['terms']):
            raise ValueError('Vocabulary length mismatch')
        n = model['observed_training_records']
        for expected, actual in zip(count_model['terms'], model['terms']):
            df = expected['document_frequency']
            idf = 1 + (log((1+n)/(1+df)) if config.smooth_idf else log(n/df))
            if {k:v for k,v in actual.items() if k != 'idf'} != expected or type(actual['idf']) is not float or not isfinite(actual['idf']) or actual['idf'] != idf:
                raise ValueError('Invalid IDF weights')
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ContractError('Invalid fitted TF-IDF model') from exc
    return config, count_model


def transform_tfidf(corpus: TextCorpus, model: dict) -> dict:
    if not isinstance(corpus, TextCorpus):
        raise ContractError('Expected TextCorpus')
    config, count_model = _validate(model)
    counts = transform_count_corpus(corpus, count_model)
    idfs = [term['idf'] for term in model['terms']]
    rows = []
    for row in counts['rows']:
        if row['entries'] is None:
            rows.append({**row, 'entries': None})
            continue
        values = [(i, (1 + log(c) if config.sublinear_tf else float(c)) * idfs[i]) for i, c in row['entries']]
        if config.norm == 'l1':
            divisor = sum(abs(v) for _,v in values)
        elif config.norm == 'l2':
            divisor = sqrt(sum(v*v for _,v in values))
        else:
            divisor = 1.0
        if divisor:
            values = [(i, v/divisor) for i,v in values]
        rows.append({**row, 'entries': [[i,v] for i,v in values]})
    result = {'schema': MATRIX_SCHEMA, 'corpus_id': counts['corpus_id'],
              'corpus_sha256': counts['corpus_sha256'],
              'selection_sha256': counts['selection_sha256'],
              'model_sha256': model['model_sha256'], 'shape': counts['shape'],
              'unknown_token_count': counts['unknown_token_count'], 'rows': rows}
    result['result_sha256'] = _json_digest(result)
    return result


def fit_transform_tfidf(corpus: TextCorpus, config: TfidfConfig = TfidfConfig()) -> tuple[dict,dict]:
    model = fit_tfidf(corpus, config)
    return model, transform_tfidf(corpus, model)
