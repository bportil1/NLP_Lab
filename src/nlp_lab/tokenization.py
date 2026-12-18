"""NLP-02B: local deterministic tokenization with exact source-text spans.

Word boundaries are Unicode-aware regex approximations, not linguistic parsing.
Sentence boundaries are conservative punctuation/newline heuristics; no language
model, abbreviation dictionary or procedure/action inference is implied.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import re

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus

TOKENIZATION_SCHEMA = 'nlp-lab.tokenization@1'
# Words include combining marks, allow apostrophes internal to letter/number runs;
# punctuation can optionally be retained as its own token.
_WORD = re.compile(r"[^\W_]+(?:[\u0300-\u036f]+)?(?:['’][^\W_]+(?:[\u0300-\u036f]+)?)*", re.UNICODE)
_PARAGRAPH_BREAK = re.compile(r'(?:\r\n|\r|\n)[ \t]*(?:(?:\r\n|\r|\n)[ \t]*)+')
_SENTENCE_END = re.compile(r'[.!?]+(?:[\"”’\)\]]*)')


@dataclass(frozen=True)
class TokenizationConfig:
    level: str = 'word'
    include_punctuation: bool = False
    sentence_newlines: bool = False

    def __post_init__(self):
        if self.level not in ('word', 'sentence', 'paragraph'):
            raise ContractError('level must be word, sentence or paragraph')
        if type(self.include_punctuation) is not bool or type(self.sentence_newlines) is not bool:
            raise ContractError('Tokenization flags must be boolean')


def _trimmed(text: str, start: int, end: int):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end-1].isspace():
        end -= 1
    return (start, end) if start < end else None


def tokenize_text(text: str, config: TokenizationConfig = TokenizationConfig()) -> list[dict]:
    """Return exact codepoint offsets into the supplied, unmodified text."""
    if not isinstance(text, str) or not isinstance(config, TokenizationConfig):
        raise ContractError('Expected text and TokenizationConfig')
    spans = []
    if config.level == 'word':
        if config.include_punctuation:
            last = 0
            for match in _WORD.finditer(text):
                for index in range(last, match.start()):
                    if not text[index].isspace():
                        spans.append((index, index+1))
                spans.append(match.span())
                last = match.end()
            for index in range(last, len(text)):
                if not text[index].isspace():
                    spans.append((index, index+1))
        else:
            spans = [m.span() for m in _WORD.finditer(text)]
    elif config.level == 'paragraph':
        start = 0
        for match in _PARAGRAPH_BREAK.finditer(text):
            span = _trimmed(text, start, match.start())
            if span: spans.append(span)
            start = match.end()
        span = _trimmed(text, start, len(text))
        if span: spans.append(span)
    else:
        start = 0
        for match in _SENTENCE_END.finditer(text):
            end = match.end()
            # Only treat punctuation as terminal at whitespace or end of text.
            if end < len(text) and not text[end].isspace():
                continue
            span = _trimmed(text, start, end)
            if span: spans.append(span)
            start = end
        if config.sentence_newlines:
            split = []
            for a,b in spans + ([(start,len(text))] if start < len(text) else []):
                cursor = a
                for match in re.finditer(r'\r\n|\r|\n', text[a:b]):
                    end = a + match.start()
                    span = _trimmed(text, cursor, end)
                    if span: split.append(span)
                    cursor = a + match.end()
                span = _trimmed(text,cursor,b)
                if span: split.append(span)
            spans = split
        else:
            span = _trimmed(text,start,len(text))
            if span: spans.append(span)
    return [{'index': i, 'start': a, 'end': b, 'text': text[a:b]}
            for i,(a,b) in enumerate(spans)]


def tokenize_corpus(corpus: TextCorpus, config: TokenizationConfig = TokenizationConfig()) -> dict:
    """Revision-pinned detached tokens. No claim of original offsets after normalization."""
    if not isinstance(corpus, TextCorpus) or not isinstance(config, TokenizationConfig):
        raise ContractError('Expected canonical corpus and TokenizationConfig')
    records = []
    for record in corpus.records:
        tokens = [] if record.original_text is None else tokenize_text(record.original_text, config)
        for token in tokens:
            # Validate the original source span and preserve exact source reference.
            span = record.span(token['start'], token['end'])
            assert record.extract(span) == token['text']
        records.append({'record_id': record.record_id, 'source_status': record.status.value,
                        'source_text_sha256': record.text_sha256, 'tokens': tokens})
    result = {'schema': TOKENIZATION_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
              'config': asdict(config), 'config_sha256': _json_digest(asdict(config)),
              'records': records}
    result['result_sha256'] = _json_digest(result)
    return result
