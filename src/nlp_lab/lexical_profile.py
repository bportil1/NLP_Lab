"""NLP-03A: exact lexical descriptions over original, unmodified corpus text.

Word counts are deterministic Unicode regex approximations, not linguistic parses.
No fitted vocabulary, document vectorization, or external language model is used.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from statistics import mean

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .tokenization import TokenizationConfig, tokenize_text

LEXICAL_PROFILE_SCHEMA = 'nlp-lab.lexical-profile@1'


@dataclass(frozen=True)
class LexicalProfileConfig:
    casefold: bool = True
    include_punctuation: bool = False

    def __post_init__(self):
        if type(self.casefold) is not bool or type(self.include_punctuation) is not bool:
            raise ContractError('Lexical profile flags must be boolean')


def _stats(tokens, text):
    lengths = [len(t) for t in tokens]
    frequencies = Counter(tokens)
    count = len(tokens)
    unique = len(frequencies)
    return {
        'codepoint_count': len(text),
        'utf8_byte_count': len(text.encode('utf-8')),
        'whitespace_codepoint_count': sum(c.isspace() for c in text),
        'line_break_count': text.count('\n') + text.count('\r') - text.count('\r\n'),
        'token_count': count,
        'unique_token_count': unique,
        'type_token_ratio': unique / count if count else None,
        'mean_token_codepoints': mean(lengths) if lengths else None,
        'min_token_codepoints': min(lengths) if lengths else None,
        'max_token_codepoints': max(lengths) if lengths else None,
        'hapax_type_count': sum(n == 1 for n in frequencies.values()),
    }


def profile_lexical_corpus(corpus: TextCorpus, config: LexicalProfileConfig = LexicalProfileConfig()) -> dict:
    """Return detached, revision-pinned descriptive metrics; never mutate source.

    Missing values are excluded from aggregate lexical denominators and reported
    separately. Empty and whitespace-only observed values remain in coverage.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(config, LexicalProfileConfig):
        raise ContractError('Expected canonical corpus and LexicalProfileConfig')
    per_record = []
    aggregate_tokens = []
    observed_texts = []
    states = {'ok': 0, 'empty': 0, 'null': 0, 'absent': 0}
    whitespace_only = 0
    tokenizer = TokenizationConfig(level='word', include_punctuation=config.include_punctuation)
    for record in corpus.records:
        states[record.status.value] += 1
        text = record.original_text
        if text is None:
            metrics = None
        else:
            whitespace_only += int(bool(text) and text.isspace())
            observed_texts.append(text)
            tokens = [item['text'] for item in tokenize_text(text, tokenizer)]
            if config.casefold:
                tokens = [token.casefold() for token in tokens]
            aggregate_tokens.extend(tokens)
            metrics = _stats(tokens, text)
        per_record.append({'record_id': record.record_id, 'status': record.status.value,
                           'text_sha256': record.text_sha256, 'metrics': metrics})
    summary = _stats(aggregate_tokens, ''.join(observed_texts))
    # Joined text does not retain line boundaries between records; compute totals per record.
    summary['line_break_count'] = sum(item['metrics']['line_break_count'] for item in per_record if item['metrics'])
    summary['whitespace_codepoint_count'] = sum(item['metrics']['whitespace_codepoint_count'] for item in per_record if item['metrics'])
    summary.update({'record_count': len(per_record), 'status_counts': states,
                    'observed_record_count': len(observed_texts),
                    'whitespace_only_record_count': whitespace_only,
                    'missing_record_count': states['null'] + states['absent']})
    payload = {'schema': LEXICAL_PROFILE_SCHEMA, 'corpus_id': corpus.corpus_id,
               'corpus_sha256': corpus.corpus_sha256,
               'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
               'config': asdict(config), 'summary': summary, 'records': per_record}
    payload['result_sha256'] = _json_digest(payload)
    return payload
