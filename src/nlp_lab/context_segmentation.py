"""NLP-02E: context-aware candidate segmentation for irregular procedures.

A deterministic lexical scanner, not a parser or action verifier. Only explicit
caller-selected boundaries are recognized; protected quoted/bracketed regions
are not split. All spans refer to the untouched original Unicode text.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from .contracts import ContractError, _json_digest
from .corpus import TextCorpus

SCHEMA = "nlp-lab.context-segments@1"
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_JOINER = re.compile(r"\b(?:and|then|next|afterwards|subsequently)\b", re.I)
_PAIRS = {'(': ')', '[': ']', '{': '}'}


@dataclass(frozen=True)
class ContextSegmentationConfig:
    action_verbs: tuple[str, ...] = ()
    split_semicolons: bool = True
    split_newlines: bool = True
    split_conjunctions: bool = False
    trim: bool = True
    strict_context: bool = False

    def __post_init__(self):
        if not isinstance(self.action_verbs, tuple) or any(not isinstance(v, str) or not _WORD.fullmatch(v) for v in self.action_verbs):
            raise ContractError('action_verbs must be a tuple of nonempty single words')
        if any(type(getattr(self, k)) is not bool for k in ('split_semicolons','split_newlines','split_conjunctions','trim','strict_context')):
            raise ContractError('Segmentation options must be booleans')


def _trim(text, a, b, enabled):
    if enabled:
        while a < b and text[a].isspace(): a += 1
        while b > a and text[b-1].isspace(): b -= 1
    return a, b


def segment_irregular_text(text: str, config: ContextSegmentationConfig = ContextSegmentationConfig()) -> dict:
    if not isinstance(text, str) or not isinstance(config, ContextSegmentationConfig):
        raise ContractError('Expected text and ContextSegmentationConfig')
    boundaries = []
    issues = []
    stack = []
    quote = None
    escaped = False
    protected = bytearray(len(text))
    i = 0
    while i < len(text):
        c = text[i]
        if escaped:
            protected[i] = 1
            escaped = False
            i += 1
            continue
        if c == '\\':
            protected[i] = 1
            escaped = True
            i += 1
            continue
        if quote is not None:
            protected[i] = 1
            if c == quote:
                # Doubled quotes are literal quotes within the quoted region.
                if i + 1 < len(text) and text[i+1] == quote:
                    protected[i+1] = 1
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        # An apostrophe between letters is a contraction, not an opening quote.
        if c == "'" and 0 < i < len(text) - 1 and text[i - 1].isalpha() and text[i + 1].isalpha():
            i += 1
            continue
        if c in ('"', "'"):
            quote = c
            protected[i] = 1
            i += 1
            continue
        if c in _PAIRS:
            stack.append((_PAIRS[c], i))
            protected[i] = 1
            i += 1
            continue
        if c in _PAIRS.values():
            protected[i] = 1
            if stack and c == stack[-1][0]:
                stack.pop()
            else:
                issues.append({'kind':'unmatched_closer','offset':i})
            i += 1
            continue
        if stack:
            protected[i] = 1
            i += 1
            continue
        if (c == ';' and config.split_semicolons) or (c in '\r\n' and config.split_newlines):
            j = i+1
            if c in '\r\n':
                while j < len(text) and text[j] in '\r\n': j += 1
            boundaries.append((i,j,'semicolon' if c == ';' else 'newline'))
            i = j
            continue
        i += 1
    if quote is not None: issues.append({'kind':'unclosed_quote','offset':len(text)})
    for _, offset in stack: issues.append({'kind':'unclosed_bracket','offset':offset})
    if escaped: issues.append({'kind':'dangling_escape','offset':len(text)-1})
    if config.strict_context and issues:
        raise ContractError('Unbalanced context; segmentation refused in strict mode')
    if config.split_conjunctions:
        verbs = {v.casefold() for v in config.action_verbs}
        for m in _JOINER.finditer(text):
            if any(protected[m.start():m.end()]): continue
            next_word = _WORD.search(text, m.end())
            if next_word and next_word.group().casefold() in verbs and not any(protected[m.end():next_word.end()]):
                boundaries.append((m.start(),m.end(),'verb_led_conjunction'))
    boundaries.sort(key=lambda b: (b[0],b[1]))
    parts=[]
    cursor=0
    for start,end,reason in boundaries:
        if start < cursor: continue
        a,b=_trim(text,cursor,start,config.trim)
        if a < b:
            parts.append({'index':len(parts),'start':a,'end':b,'text':text[a:b], 'boundary_after':reason,'interpretation':'candidate'})
        cursor=end
    a,b=_trim(text,cursor,len(text),config.trim)
    if a < b:
        parts.append({'index':len(parts),'start':a,'end':b,'text':text[a:b], 'boundary_after':None,'interpretation':'candidate'})
    return {'segments':parts,'diagnostics':issues,'interpretation':'heuristic_candidates'}


def segment_irregular_corpus(corpus: TextCorpus, config: ContextSegmentationConfig = ContextSegmentationConfig()) -> dict:
    if not isinstance(corpus, TextCorpus) or not isinstance(config, ContextSegmentationConfig):
        raise ContractError('Expected canonical TextCorpus and ContextSegmentationConfig')
    records=[]
    for record in corpus.records:
        result = {'segments':[], 'diagnostics':[], 'interpretation':'heuristic_candidates'} if record.original_text is None else segment_irregular_text(record.original_text,config)
        for segment in result['segments']:
            if record.extract(record.span(segment['start'],segment['end'])) != segment['text']:
                raise ContractError('Source span mismatch')
        records.append({'record_id':record.record_id,'source_status':record.status.value,'source_text_sha256':record.text_sha256, **result})
    config_data={**asdict(config),'action_verbs':list(config.action_verbs)}
    output={'schema':SCHEMA,'corpus_sha256':corpus.corpus_sha256,'config':config_data,'config_sha256':_json_digest(config_data),'records':records}
    output['result_sha256']=_json_digest(output)
    return output
