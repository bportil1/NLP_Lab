"""NLP-02C: explicit, non-destructive literal/regex segmentation of original text.

Boundaries are user supplied; no procedural-action inference is performed.
All returned offsets refer to original Python Unicode codepoints.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus

SEGMENTATION_SCHEMA = 'nlp-lab.segmentation@1'


@dataclass(frozen=True)
class SegmentationConfig:
    mode: str = 'literal'
    pattern: str = '\n'
    keep_delimiters: bool = False
    include_empty: bool = False
    trim: bool = False
    regex_flags: int = 0

    def __post_init__(self):
        if self.mode not in ('literal', 'regex'):
            raise ContractError('Segmentation mode must be literal or regex')
        if not isinstance(self.pattern, str) or not self.pattern:
            raise ContractError('Segmentation pattern must be a nonempty string')
        if any(type(flag) is not bool for flag in (self.keep_delimiters, self.include_empty, self.trim)):
            raise ContractError('Segmentation options must be boolean')
        if type(self.regex_flags) is not int or self.regex_flags & ~ (re.IGNORECASE | re.MULTILINE | re.DOTALL | re.ASCII):
            raise ContractError('Unsupported regex flags')
        if self.mode == 'literal' and self.regex_flags:
            raise ContractError('Regex flags require regex mode')
        _compile(self)


def _compile(config: SegmentationConfig):
    try:
        regex = re.compile(re.escape(config.pattern) if config.mode == 'literal' else config.pattern,
                           config.regex_flags)
    except re.error as exc:
        raise ContractError('Invalid segmentation regular expression') from exc
    # A zero-width match is ambiguous as a separator and can silently produce
    # pathological splitting. Check each actual match at execution as well.
    if regex.match('') is not None:
        raise ContractError('Zero-width delimiter matches are unsupported')
    return regex


def segment_text(text: str, config: SegmentationConfig = SegmentationConfig()) -> list[dict]:
    if not isinstance(text, str) or not isinstance(config, SegmentationConfig):
        raise ContractError('Expected text and SegmentationConfig')
    pattern = _compile(config)
    spans = []
    cursor = 0
    for match in pattern.finditer(text):
        a, b = match.span()
        if a == b:
            raise ContractError('Zero-width delimiter match is unsupported')
        spans.append((cursor, a, 'segment'))
        if config.keep_delimiters:
            spans.append((a, b, 'delimiter'))
        cursor = b
    spans.append((cursor, len(text), 'segment'))
    result = []
    for a, b, kind in spans:
        if config.trim and kind == 'segment':
            while a < b and text[a].isspace(): a += 1
            while b > a and text[b-1].isspace(): b -= 1
        if a == b and not config.include_empty:
            continue
        result.append({'index': len(result), 'kind': kind, 'start': a, 'end': b,
                       'text': text[a:b]})
    return result


def segment_corpus(corpus: TextCorpus, config: SegmentationConfig = SegmentationConfig()) -> dict:
    if not isinstance(corpus, TextCorpus) or not isinstance(config, SegmentationConfig):
        raise ContractError('Expected canonical corpus and SegmentationConfig')
    records = []
    for record in corpus.records:
        segments = [] if record.original_text is None else segment_text(record.original_text, config)
        for segment in segments:
            if segment['start'] < segment['end']:
                span = record.span(segment['start'], segment['end'])
                if record.extract(span) != segment['text']:
                    raise ContractError('Source span mismatch')
        records.append({'record_id': record.record_id, 'source_status': record.status.value,
                        'source_text_sha256': record.text_sha256, 'segments': segments})
    result = {'schema': SEGMENTATION_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
              'config': asdict(config), 'config_sha256': _json_digest(asdict(config)),
              'records': records}
    result['result_sha256'] = _json_digest(result)
    return result
