"""NLP-05C: conventional classification with training-only vocabulary fitting."""
from dataclasses import asdict, dataclass

from .contracts import ContractError, NativeTextRef, _json_digest
from .corpus import TextCorpus, TextRecord
from .count_vectorization import CountVectorizerConfig, fit_count_vectorizer, transform_count_corpus
from .tfidf import TfidfConfig, fit_tfidf, transform_tfidf
from .ml_supervised import SupervisedOptions, run_ml_supervised


@dataclass(frozen=True)
class TextClassificationConfig:
    representation: str = 'tfidf'
    min_document_frequency: int = 1

    def __post_init__(self):
        if (self.representation not in ('count', 'tfidf') or type(self.min_document_frequency) is not int
                or self.min_document_frequency < 1):
            raise ContractError('Invalid text classification configuration')


def classify_text(corpus, annotations, spec, decisions, options, *, parameter_grid,
                  text_config=TextClassificationConfig()):
    """Fit vocabulary and IDF on training records only, then invoke ML_Lab."""
    if (not isinstance(corpus, TextCorpus) or not isinstance(text_config, TextClassificationConfig)
            or not isinstance(options, SupervisedOptions)):
        raise ContractError('Expected corpus and text classification configuration')
    records = {r.record_id:r for r in corpus.records}
    training = []
    for rid in options.train_ids:
        if rid not in records or records[rid].original_text is None:
            raise ContractError('Training record missing or unavailable')
        ref = NativeTextRef('classification-training', corpus.corpus_sha256, rid)
        training.append(TextRecord.from_text(ref, records[rid].original_text))
    train_corpus = TextCorpus.create('classification-training', training)
    if text_config.representation == 'count':
        model = fit_count_vectorizer(train_corpus, CountVectorizerConfig(
            min_document_frequency=text_config.min_document_frequency))
        vectors = transform_count_corpus(corpus, model)
    else:
        model = fit_tfidf(train_corpus, TfidfConfig(
            min_document_frequency=text_config.min_document_frequency))
        vectors = transform_tfidf(corpus, model)
    result = run_ml_supervised(corpus, vectors, annotations, spec, decisions, options,
                               parameter_grid=parameter_grid)
    body = {'schema': 'nlp-lab.text-classification@1', 'corpus_sha256': corpus.corpus_sha256,
            'training_record_ids': list(options.train_ids), 'training_corpus_sha256': train_corpus.corpus_sha256,
            'text_config': asdict(text_config), 'model': model, 'vectors_sha256': vectors['result_sha256'],
            'classification': result}
    return {**body, 'result_sha256': _json_digest(body)}
