"""NLP-03C: deterministic original-text word and character n-grams."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .tokenization import TokenizationConfig, tokenize_text

NGRAM_SCHEMA = 'nlp-lab.ngrams@1'


@dataclass(frozen=True)
class NgramConfig:
    mode: str = 'word'  # word or character; Unicode codepoints, not grapheme clusters
    min_n: int = 1
    max_n: int = 2
    casefold: bool = True
    include_punctuation: bool = False  # word mode only
    include_whitespace: bool = True  # character mode only

    def __post_init__(self):
        if self.mode not in ('word', 'character'):
            raise ContractError('mode must be word or character')
        if type(self.min_n) is not int or type(self.max_n) is not int or not (1 <= self.min_n <= self.max_n):
            raise ContractError('n-gram range must be positive and ordered')
        for value in (self.casefold, self.include_punctuation, self.include_whitespace):
            if type(value) is not bool:
                raise ContractError('n-gram flags must be boolean')


def extract_ngrams(text: str, config: NgramConfig = NgramConfig()) -> list[dict]:
    """Return overlapping n-grams, with spans into the exact supplied text.

    Normalization is used for keys only, not offsets; casefold may change key length.
    Word spans include intervening punctuation/whitespace in the source span.
    """
    if not isinstance(text, str) or not isinstance(config, NgramConfig):
        raise ContractError('Expected text and NgramConfig')
    if config.mode == 'word':
        tokens = tokenize_text(text, TokenizationConfig(level='word', include_punctuation=config.include_punctuation))
        units = [(t['start'], t['end'], t['text']) for t in tokens]
    else:
        units = [(i, i + 1, c) for i, c in enumerate(text)
                 if config.include_whitespace or not c.isspace()]
    result = []
    for n in range(config.min_n, config.max_n + 1):
        for i in range(len(units) - n + 1):
            window = units[i:i+n]
            # Character mode without whitespace must not bridge omitted whitespace.
            if config.mode == 'character' and not config.include_whitespace and any(
                    window[j][1] != window[j+1][0] for j in range(len(window)-1)):
                continue
            key_units = [u[2].casefold() if config.casefold else u[2] for u in window]
            key = ' '.join(key_units) if config.mode == 'word' else ''.join(key_units)
            start, end = window[0][0], window[-1][1]
            result.append({'n': n, 'start': start, 'end': end, 'text': text[start:end],
                           'key': key, 'units': key_units})
    return result


def extract_corpus_ngrams(corpus: TextCorpus, config: NgramConfig = NgramConfig()) -> dict:
    """Non-destructive corpus extraction, term frequencies and document frequencies."""
    if not isinstance(corpus, TextCorpus) or not isinstance(config, NgramConfig):
        raise ContractError('Expected TextCorpus and NgramConfig')
    counts, doc_counts = Counter(), Counter()
    records = []
    observed = 0
    for record in corpus.records:
        if record.original_text is None:
            records.append({'record_id': record.record_id, 'status': record.status.value,
                            'text_sha256': record.text_sha256, 'ngrams': None})
            continue
        observed += 1
        grams = extract_ngrams(record.original_text, config)
        counts.update((g['n'], g['key']) for g in grams)
        doc_counts.update({(g['n'], g['key']) for g in grams})
        records.append({'record_id': record.record_id, 'status': record.status.value,
                        'text_sha256': record.text_sha256, 'ngrams': grams})
    terms = [{'n': n, 'key': key, 'term_frequency': frequency,
              'document_frequency': doc_counts[(n, key)]}
             for (n, key), frequency in sorted(counts.items(), key=lambda pair: (pair[0][0], -pair[1], pair[0][1]))]
    result = {'schema': NGRAM_SCHEMA, 'corpus_id': corpus.corpus_id,
              'corpus_sha256': corpus.corpus_sha256,
              'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
              'config': asdict(config),
              'coverage': {'record_count': len(corpus.records), 'observed_document_count': observed,
                           'missing_record_count': len(corpus.records)-observed,
                           'ngram_count': sum(counts.values()), 'unique_ngram_count': len(counts)},
              'terms': terms, 'records': records}
    result['result_sha256'] = _json_digest(result)
    return result
