"""NLP-07E: source-linked candidate execution facets from explicit cues.

A textual claim is not proof of execution. Bare verbs do not establish state.
Prefix rules require the entire non-neutral prefix before a declared action
verb to match. Explicit outcome values may be read from NLP-07D arguments.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import re

from .action_arguments import _surface
from .contracts import ContractError, EvidenceKind, _json_digest
from .corpus import TextCorpus
from .procedures import _INTERPRETATION, build_procedural_artifact, validate_procedural_artifact

SCHEMA = 'nlp-lab.execution-state-inspection@1'
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def _fold(text):
    return ' '.join(text.replace('’', "'").casefold().split())


def _phrase(value):
    return (type(value) is str and bool(value) and value == ' '.join(value.split())
            and all(_WORD.fullmatch(w) for w in value.split()))


def _pair(facet, value):
    if (type(facet) is not str or facet not in _INTERPRETATION
            or type(value) is not str or value == 'unknown'
            or value not in _INTERPRETATION[facet]):
        raise ContractError('Invalid execution facet or value')


@dataclass(frozen=True)
class ExecutionCue:
    """Explicit prefix phrase and its candidate facet assignments."""
    text: str
    facets: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if not _phrase(self.text) or not isinstance(self.facets, tuple) or not self.facets:
            raise ContractError('Execution cue needs a phrase and facet assignments')
        seen = set()
        for item in self.facets:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ContractError('Facet assignments must be pairs')
            facet, value = item
            _pair(facet, value)
            if facet in seen:
                raise ContractError('Duplicate facet in execution cue')
            seen.add(facet)


@dataclass(frozen=True)
class OutcomeValue:
    """Map an exact outcome argument value to a candidate outcome facet."""
    text: str
    outcome: str

    def __post_init__(self):
        if type(self.text) is not str or not self.text.strip():
            raise ContractError('Outcome value must be nonempty text')
        _pair('outcome', self.outcome)


@dataclass(frozen=True)
class ExecutionConfig:
    action_verbs: tuple[str, ...]
    cues: tuple[ExecutionCue, ...]
    outcome_values: tuple[OutcomeValue, ...] = ()
    neutral_prefixes: tuple[str, ...] = ('then', 'next', 'please')

    def __post_init__(self):
        if (not isinstance(self.action_verbs, tuple) or not self.action_verbs
                or any(type(v) is not str or not _WORD.fullmatch(v) for v in self.action_verbs)
                or len({_fold(v) for v in self.action_verbs}) != len(self.action_verbs)):
            raise ContractError('Declare distinct single-word action verbs')
        if (not isinstance(self.cues, tuple) or any(not isinstance(c, ExecutionCue) for c in self.cues)
                or len({_fold(c.text) for c in self.cues}) != len(self.cues)):
            raise ContractError('Execution cues must be distinct')
        if (not isinstance(self.outcome_values, tuple)
                or any(not isinstance(v, OutcomeValue) for v in self.outcome_values)
                or len({_fold(v.text) for v in self.outcome_values}) != len(self.outcome_values)):
            raise ContractError('Outcome values must be distinct')
        if not self.cues and not self.outcome_values:
            raise ContractError('Declare execution cues or outcome values')
        if (not isinstance(self.neutral_prefixes, tuple)
                or any(type(v) is not str or not _WORD.fullmatch(v) for v in self.neutral_prefixes)
                or len({_fold(v) for v in self.neutral_prefixes}) != len(self.neutral_prefixes)):
            raise ContractError('Neutral prefixes must be distinct words')


def english_execution_config(action_verbs: tuple[str, ...]) -> ExecutionConfig:
    """Opt-in English lexical candidates. Supply verbs including desired inflections."""
    def cue(text, **facets):
        return ExecutionCue(text, tuple(facets.items()))
    return ExecutionConfig(action_verbs, (
        cue('planned to', activity='planned'),
        cue('plans to', activity='planned'),
        cue('intends to', activity='planned'),
        cue('attempted to', activity='attempted'),
        cue('tried to', activity='attempted'),
        cue('did', activity='performed'),
        cue('has', activity='performed'),
        cue('was', activity='performed'),
        cue('did not', polarity='negated', activity='not_performed'),
        cue("didn't", polarity='negated', activity='not_performed'),
        cue('has not', polarity='negated'),
        cue('was not', polarity='negated', activity='not_performed'),
        cue('never', polarity='negated'),
        cue('failed to', outcome='failure'),
        cue('successfully', outcome='success'),
    ), (OutcomeValue('success', 'success'), OutcomeValue('failure', 'failure'),
        OutcomeValue('failed', 'failure'), OutcomeValue('partial', 'partial')))


def _span(text, start, end):
    return {'start': start, 'end': end, 'text': text[start:end]}


def _prefix_span(text, start, end, neutral):
    while start < end:
        while start < end and text[start].isspace():
            start += 1
        word = _WORD.match(text, start, end)
        if not word or _fold(word.group()) not in neutral:
            break
        if word.end() < end and not text[word.end()].isspace():
            break
        start = word.end()
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _classify(text, action, config, verbs, cues, outcomes, neutral):
    try:
        surface = list(_surface(text, action['start'], action['end']))
    except ValueError:
        return {'action_id': action['id'], 'status': 'unbalanced_context',
                'verb': None, 'evidence': [], 'conflicts': []}
    anchors = [t for t in surface if t[0] == 'word' and _fold(t[1]) in verbs]
    trace = {'action_id': action['id'], 'status': 'no_verb', 'verb': None,
             'evidence': [], 'conflicts': []}
    if not anchors:
        return trace
    # Prefer an explicitly cued verb when an auxiliary such as "attempted"
    # also appears in the caller's action vocabulary.
    anchor = anchors[0]
    for candidate in anchors:
        a, b = _prefix_span(text, action['start'], candidate[2], neutral)
        if a < b and _fold(text[a:b]) in cues:
            anchor = candidate
            break
    trace['verb'] = _span(text, anchor[2], anchor[3])
    start, end = _prefix_span(text, action['start'], anchor[2], neutral)
    if start < end:
        rule = cues.get(_fold(text[start:end]))
        if rule is None:
            trace['status'] = 'unrecognized_prefix'
        else:
            trace['evidence'].append({'kind': 'prefix', 'span': _span(text, start, end),
                                      'facets': dict(rule.facets)})
    for arg in action['arguments']:
        if arg['role'] == 'outcome':
            value = outcomes.get(_fold(arg['text']))
            if value:
                trace['evidence'].append({'kind': 'outcome_argument',
                    'span': _span(text, arg['start'], arg['end']),
                    'argument_id': arg['id'], 'facets': {'outcome': value}})
    values = {}
    for evidence in trace['evidence']:
        for facet, value in evidence['facets'].items():
            values.setdefault(facet, set()).add(value)
    trace['conflicts'] = sorted(k for k, v in values.items() if len(v) > 1)
    # An unknown prefix may alter the scope of a later outcome mention.
    # Retain the evidence for review without applying any assignments.
    if trace['status'] == 'unrecognized_prefix':
        return trace
    for facet, options in values.items():
        if len(options) == 1:
            action['interpretation'][facet] = next(iter(options))
    trace['status'] = ('conflicting_cues' if trace['conflicts'] else
                       'candidate' if values else 'no_cues')
    return trace


def _extract(corpus, procedural, config):
    if not isinstance(corpus, TextCorpus) or not isinstance(config, ExecutionConfig):
        raise ContractError('Expected TextCorpus and ExecutionConfig')
    validate_procedural_artifact(procedural, corpus)
    verbs = {_fold(v) for v in config.action_verbs}
    cues = {_fold(c.text): c for c in config.cues}
    outcomes = {_fold(v.text): v.outcome for v in config.outcome_values}
    neutral = {_fold(v) for v in config.neutral_prefixes}
    rows = copy.deepcopy(procedural['records'])
    inspected = []
    for record, row in zip(corpus.records, rows):
        traces = []
        for action in row['actions']:
            if (action['review_status'] != 'candidate'
                    or any(v != 'unknown' for v in action['interpretation'].values())):
                raise ContractError('Execution extraction requires unreviewed actions with unknown facets')
            trace = _classify(record.original_text, action, config, verbs, cues, outcomes, neutral)
            if trace['status'] in ('no_verb', 'unbalanced_context', 'unrecognized_prefix', 'conflicting_cues'):
                row['analysis_status'] = 'ambiguous'
            traces.append(trace)
        inspected.append({'record_id': record.record_id, 'actions': traces})
    settings = {'rule_revision': '1', 'upstream_sha256': procedural['result_sha256'],
                'action_verbs': list(config.action_verbs),
                'cues': [{'text': c.text, 'facets': dict(c.facets)} for c in config.cues],
                'outcome_values': [{'text': v.text, 'outcome': v.outcome} for v in config.outcome_values],
                'neutral_prefixes': list(config.neutral_prefixes)}
    result = build_procedural_artifact(corpus, rows,
        producer_id='nlp-lab.local-execution-candidates', producer_revision='1',
        evidence_kind=EvidenceKind.DETERMINISTIC, settings=settings)
    inspection = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'upstream_sha256': procedural['result_sha256'],
                  'procedural_sha256': result['result_sha256'], 'records': inspected}
    inspection['result_sha256'] = _json_digest(inspection)
    return result, inspection


def classify_execution_candidates(corpus: TextCorpus, procedural: dict, config: ExecutionConfig) -> dict:
    """Add lexical execution candidates to unreviewed actions with unknown facets."""
    return _extract(corpus, procedural, config)[0]


def inspect_execution_candidates(corpus: TextCorpus, procedural: dict, config: ExecutionConfig) -> dict:
    """Return source-linked evidence and conflicts for each action candidate."""
    return _extract(corpus, procedural, config)[1]
