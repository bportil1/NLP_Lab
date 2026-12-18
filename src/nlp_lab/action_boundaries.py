"""NLP-02D: opt-in, explainable heuristic clause/action boundary candidates.

This is not grammatical parsing or action extraction. A caller-provided action
vocabulary and explicit punctuation define candidate boundaries. No implicit
network/model loading and no rewriting of original text.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus

ACTION_BOUNDARY_SCHEMA = 'nlp-lab.action-boundaries@1'
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_CLAUSE_JOINER = re.compile(r"\b(?:and|then|next|afterwards|subsequently)\b", re.IGNORECASE)
_EXPLICIT = re.compile(r"[;\n\r]+")


@dataclass(frozen=True)
class ActionBoundaryConfig:
    action_verbs: tuple[str, ...] = ()
    explicit_separators: bool = True
    conjunction_candidates: bool = True
    require_action_verb: bool = True
    trim: bool = True

    def __post_init__(self):
        if not isinstance(self.action_verbs, tuple) or any(
            not isinstance(v, str) or not v or not _WORD.fullmatch(v)
            for v in self.action_verbs
        ):
            raise ContractError('action_verbs must be a tuple of single Unicode words')
        if any(type(getattr(self, key)) is not bool for key in
               ('explicit_separators', 'conjunction_candidates', 'require_action_verb', 'trim')):
            raise ContractError('Action boundary options must be boolean')


def _trim(text: str, start: int, end: int, enabled: bool):
    if enabled:
        while start < end and text[start].isspace(): start += 1
        while end > start and text[end - 1].isspace(): end -= 1
    return start, end


def _starts_with_verb(text: str, verbs: frozenset[str]) -> bool:
    match = _WORD.search(text)
    return bool(match and match.group().casefold() in verbs)


def identify_action_boundaries(text: str, config: ActionBoundaryConfig = ActionBoundaryConfig()) -> list[dict]:
    """Return non-overlapping candidate clauses with exact original codepoint spans.

    Semicolon/newline boundaries are explicit. Conjunctions are considered only
    when the following phrase begins with a caller-declared action verb (or
    when the caller explicitly disables that requirement). All output is
    marked heuristic; no sentence is claimed to be a verified action.
    """
    if not isinstance(text, str) or not isinstance(config, ActionBoundaryConfig):
        raise ContractError('Expected text and ActionBoundaryConfig')
    verbs = frozenset(v.casefold() for v in config.action_verbs)
    boundaries = []
    if config.explicit_separators:
        for match in _EXPLICIT.finditer(text):
            boundaries.append((match.start(), match.end(), 'explicit_separator'))
    if config.conjunction_candidates:
        for match in _CLAUSE_JOINER.finditer(text):
            # Only recognize joiners at a word boundary and at the start of a
            # following verb-led clause, never arbitrary internal conjunctions.
            suffix = text[match.end():]
            if not config.require_action_verb or _starts_with_verb(suffix, verbs):
                boundaries.append((match.start(), match.end(), 'conjunction_candidate'))
    boundaries.sort(key=lambda item: (item[0], item[1]))
    result = []
    cursor = 0
    for start, end, reason in boundaries:
        if start < cursor:
            continue
        a, b = _trim(text, cursor, start, config.trim)
        if a < b:
            result.append({'index': len(result), 'start': a, 'end': b,
                           'text': text[a:b], 'boundary_after': reason,
                           'interpretation': 'candidate'})
        cursor = end
    a, b = _trim(text, cursor, len(text), config.trim)
    if a < b:
        result.append({'index': len(result), 'start': a, 'end': b,
                       'text': text[a:b], 'boundary_after': None,
                       'interpretation': 'candidate'})
    return result


def identify_corpus_action_boundaries(corpus: TextCorpus,
                                      config: ActionBoundaryConfig = ActionBoundaryConfig()) -> dict:
    if not isinstance(corpus, TextCorpus) or not isinstance(config, ActionBoundaryConfig):
        raise ContractError('Expected canonical corpus and ActionBoundaryConfig')
    records = []
    for record in corpus.records:
        clauses = [] if record.original_text is None else identify_action_boundaries(record.original_text, config)
        for clause in clauses:
            span = record.span(clause['start'], clause['end'])
            if record.extract(span) != clause['text']:
                raise ContractError('Source span mismatch')
        records.append({'record_id': record.record_id, 'source_status': record.status.value,
                        'source_text_sha256': record.text_sha256, 'clauses': clauses})
    config_data = {**asdict(config), 'action_verbs': list(config.action_verbs)}
    result = {'schema': ACTION_BOUNDARY_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
              'config': config_data, 'config_sha256': _json_digest(config_data),
              'records': records}
    result['result_sha256'] = _json_digest(result)
    return result
