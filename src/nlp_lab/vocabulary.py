"""NLP-03B: deterministic corpus vocabulary and frequency analysis.

Vocabulary is descriptive and immutable; no fitting for vectorization yet.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .tokenization import TokenizationConfig, tokenize_text

VOCABULARY_SCHEMA = 'nlp-lab.vocabulary@1'


@dataclass(frozen=True)
class VocabularyConfig:
    casefold: bool = True
    include_punctuation: bool = False
    min_term_frequency: int = 1
    min_document_frequency: int = 1
    sort_by: str = 'frequency'  # frequency descending, lexical tie-break

    def __post_init__(self):
        if type(self.casefold) is not bool or type(self.include_punctuation) is not bool:
            raise ContractError('Vocabulary flags must be boolean')
        if type(self.min_term_frequency) is not int or self.min_term_frequency < 1:
            raise ContractError('min_term_frequency must be a positive integer')
        if type(self.min_document_frequency) is not int or self.min_document_frequency < 1:
            raise ContractError('min_document_frequency must be a positive integer')
        if self.sort_by not in ('frequency', 'lexical'):
            raise ContractError('sort_by must be frequency or lexical')


def build_vocabulary(corpus: TextCorpus, config: VocabularyConfig = VocabularyConfig()) -> dict:
    """Return a detached vocabulary; document frequency counts observed records.

    Missing records are not counted as documents. Empty/blank observed records
    count in document coverage but contribute no terms. Filters affect only
    the emitted vocabulary, not the unfiltered corpus totals.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(config, VocabularyConfig):
        raise ContractError('Expected TextCorpus and VocabularyConfig')
    counts = Counter()
    doc_counts = Counter()
    observed = 0
    per_record = []
    tokenizer = TokenizationConfig(level='word', include_punctuation=config.include_punctuation)
    for record in corpus.records:
        text = record.original_text
        if text is None:
            per_record.append({'record_id': record.record_id, 'status': record.status.value,
                               'text_sha256': record.text_sha256, 'token_count': None,
                               'unique_term_count': None})
            continue
        observed += 1
        terms = [span['text'] for span in tokenize_text(text, tokenizer)]
        if config.casefold:
            terms = [term.casefold() for term in terms]
        counts.update(terms)
        doc_counts.update(set(terms))
        per_record.append({'record_id': record.record_id, 'status': record.status.value,
                           'text_sha256': record.text_sha256, 'token_count': len(terms),
                           'unique_term_count': len(set(terms))})
    vocabulary = [(term, freq) for term, freq in counts.items()
                  if freq >= config.min_term_frequency
                  and doc_counts[term] >= config.min_document_frequency]
    if config.sort_by == 'frequency':
        vocabulary.sort(key=lambda item: (-item[1], item[0]))
    else:
        vocabulary.sort(key=lambda item: item[0])
    entries = [{'term_id': i, 'term': term, 'term_frequency': freq,
                'document_frequency': doc_counts[term],
                'document_proportion': doc_counts[term] / observed if observed else None}
               for i, (term, freq) in enumerate(vocabulary)]
    result = {'schema': VOCABULARY_SCHEMA, 'corpus_id': corpus.corpus_id,
              'corpus_sha256': corpus.corpus_sha256,
              'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
              'config': asdict(config),
              'coverage': {'record_count': len(corpus.records),
                           'observed_document_count': observed,
                           'missing_record_count': len(corpus.records) - observed,
                           'unfiltered_token_count': sum(counts.values()),
                           'unfiltered_vocabulary_size': len(counts),
                           'selected_vocabulary_size': len(entries)},
              'terms': entries, 'records': per_record}
    result['result_sha256'] = _json_digest(result)
    return result
