"""NLP-07C: explicit local rules for candidate action objects and targets.

Rules operate on source-bound procedural actions. They do not establish truth,
execution state, temporal order, or semantic equivalence.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import re

from .action_extraction import _INTRO
from .contracts import ContractError, EvidenceKind, _json_digest
from .corpus import TextCorpus
from .procedures import (argument_for_span, build_procedural_artifact,
                         validate_procedural_artifact)

SCHEMA = 'nlp-lab.action-argument-inspection@1'
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_CLOSE = {'(': ')', '[': ']', '{': '}'}


@dataclass(frozen=True)
class ArgumentRule:
    """One verb and its explicit target introducers, such as move X to Y."""
    verb: str
    target_markers: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.verb) is not str or not _WORD.fullmatch(self.verb):
            raise ContractError('Rule verb must be one Unicode word')
        if (not isinstance(self.target_markers, tuple)
                or any(type(x) is not str or not _WORD.fullmatch(x)
                       for x in self.target_markers)):
            raise ContractError('Target markers must be a tuple of Unicode words')
        if len({x.casefold() for x in self.target_markers}) != len(self.target_markers):
            raise ContractError('Duplicate target marker')


@dataclass(frozen=True)
class ArgumentExtractionConfig:
    rules: tuple[ArgumentRule, ...]

    def __post_init__(self):
        if (not isinstance(self.rules, tuple) or not self.rules
                or any(not isinstance(r, ArgumentRule) for r in self.rules)):
            raise ContractError('Provide a nonempty tuple of ArgumentRule values')
        if len({r.verb.casefold() for r in self.rules}) != len(self.rules):
            raise ContractError('Duplicate rule verb')


def _surface(text: str, start: int, end: int):
    """Yield top-level words and commas, shielding quoted and nested text."""
    stack = []
    quote = None
    i = start
    while i < end:
        char = text[i]
        if char == '\\':
            i += 2
            continue
        if quote:
            if char == quote:
                if i + 1 < end and text[i + 1] == quote:
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if (char == "'" and i > start and i + 1 < end
                and text[i - 1].isalnum() and text[i + 1].isalnum()):
            i += 1
            continue
        if char in ('"', "'"):
            quote = char
        elif char in _CLOSE:
            stack.append(_CLOSE[char])
        elif char in _CLOSE.values():
            if not stack or stack.pop() != char:
                raise ValueError('unbalanced_context')
        elif not stack:
            token = _WORD.match(text, i, end)
            if token:
                yield ('word', token.group().casefold(), i, token.end())
                i = token.end()
                continue
            if char == ',':
                yield ('comma', char, i, i + 1)
        i += 1
    if quote or stack:
        raise ValueError('unbalanced_context')


def _trim(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in '.;!?'):
        end -= 1
    return start, end


def _candidate_spans(record, action, rules):
    text = record.original_text
    start, end = action['start'], action['end']
    try:
        tokens = list(_surface(text, start, end))
    except ValueError:
        return 'unbalanced_context', []
    anchor = None
    cursor = start
    for token in tokens:
        kind, word, a, b = token
        if kind != 'word' or text[cursor:a].strip():
            return 'unrecognized_verb', []
        if word in rules:
            anchor = token
            break
        if word not in _INTRO:
            return 'unrecognized_verb', []
        cursor = b
    if anchor is None:
        return 'unrecognized_verb', []
    rule = rules[anchor[1]]
    markers = {x.casefold() for x in rule.target_markers}
    tail = [t for t in tokens if t[2] >= anchor[3]]
    # Coordinated objects and clauses need review. Quoted/nested conjunctions
    # are shielded by _surface and remain part of their enclosing phrase.
    if any(t[0] == 'comma' or t[1] in ('and', 'or') for t in tail):
        return 'coordinated_phrase', []
    hits = [t for t in tail if t[0] == 'word' and t[1] in markers]
    if len(hits) > 1:
        return 'multiple_target_markers', []
    if hits:
        marker = hits[0]
        obj = _trim(text, anchor[3], marker[2])
        target = _trim(text, marker[3], end)
        if obj[0] >= obj[1] or target[0] >= target[1]:
            return 'incomplete_target', []
        return 'candidate', [('object', *obj), ('target', *target)]
    obj = _trim(text, anchor[3], end)
    if obj[0] >= obj[1]:
        return 'no_object', []
    return 'candidate', [('object', *obj)]


def _extract(corpus, procedural, config):
    if not isinstance(corpus, TextCorpus) or not isinstance(config, ArgumentExtractionConfig):
        raise ContractError('Expected TextCorpus and ArgumentExtractionConfig')
    validate_procedural_artifact(procedural, corpus)
    rules = {r.verb.casefold(): r for r in config.rules}
    rows = copy.deepcopy(procedural['records'])
    inspected = []
    for record, row in zip(corpus.records, rows):
        traces = []
        for action in row['actions']:
            if action['review_status'] != 'candidate' or action['arguments']:
                raise ContractError('Argument extraction requires unreviewed actions without arguments')
            status, spans = _candidate_spans(record, action, rules)
            args = [
                argument_for_span(record, a, b, role=role,
                    occurrence_key=f"NLP-07C:{action['id']}:{role}",
                    evidence_kind=EvidenceKind.DETERMINISTIC)
                for role, a, b in spans
            ]
            action['arguments'] = args
            if status != 'candidate':
                row['analysis_status'] = 'ambiguous'
            traces.append({'action_id': action['id'], 'status': status,
                           'argument_ids': [a['id'] for a in args]})
        inspected.append({'record_id': record.record_id, 'actions': traces})
    settings = {'config': {'rules': [
        {'verb': r.verb, 'target_markers': list(r.target_markers)} for r in config.rules]},
        'upstream_sha256': procedural['result_sha256'], 'rule_revision': '1'}
    result = build_procedural_artifact(corpus, rows,
        producer_id='nlp-lab.local-action-arguments', producer_revision='1',
        evidence_kind=EvidenceKind.DETERMINISTIC, settings=settings)
    inspection = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'upstream_sha256': procedural['result_sha256'],
                  'procedural_sha256': result['result_sha256'], 'records': inspected}
    inspection['result_sha256'] = _json_digest(inspection)
    return result, inspection


def extract_action_arguments(corpus: TextCorpus, procedural: dict,
                             config: ArgumentExtractionConfig) -> dict:
    """Add candidate object/target arguments to unreviewed, unannotated actions."""
    return _extract(corpus, procedural, config)[0]


def inspect_action_arguments(corpus: TextCorpus, procedural: dict,
                             config: ArgumentExtractionConfig) -> dict:
    """Return source-bound per-action extraction statuses and argument IDs."""
    return _extract(corpus, procedural, config)[1]
