"""NLP-07F: explicit terminology normalization for action candidates.

Aliases are caller-declared lexical mappings, not discovered semantic
similarities. Original spans, identities and execution facets remain intact.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import re

from .action_arguments import _surface
from .contracts import ContractError, EvidenceKind, _id, _json_digest
from .corpus import TextCorpus
from .procedures import build_procedural_artifact, validate_procedural_artifact

SCHEMA = 'nlp-lab.action-terminology-inspection@1'
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def _fold(text):
    return ' '.join(text.replace('’', "'").casefold().split())


def _phrase(text):
    return (type(text) is str and bool(text) and text == ' '.join(text.split())
            and all(_WORD.fullmatch(word) for word in text.split()))


@dataclass(frozen=True)
class ActionTerm:
    """A caller-owned canonical identifier, display label and literal aliases."""
    canonical_id: str
    label: str
    aliases: tuple[str, ...]

    def __post_init__(self):
        _id(self.canonical_id, 'canonical_id')
        _id(self.label, 'label')
        if (not isinstance(self.aliases, tuple) or not self.aliases
                or any(not _phrase(alias) for alias in self.aliases)
                or len({_fold(a) for a in self.aliases}) != len(self.aliases)):
            raise ContractError('Aliases must be distinct nonempty word phrases')


@dataclass(frozen=True)
class TerminologyConfig:
    terms: tuple[ActionTerm, ...]
    prefixes: tuple[str, ...] = ('',)

    def __post_init__(self):
        if (not isinstance(self.terms, tuple) or not self.terms
                or any(not isinstance(t, ActionTerm) for t in self.terms)
                or len({t.canonical_id for t in self.terms}) != len(self.terms)):
            raise ContractError('Provide distinct canonical action terms')
        if (not isinstance(self.prefixes, tuple) or not self.prefixes
                or any(p != '' and not _phrase(p) for p in self.prefixes)
                or len({_fold(p) for p in self.prefixes}) != len(self.prefixes)):
            raise ContractError('Prefixes must be distinct literal phrases or empty')


def _index(config):
    aliases = {}
    for term in config.terms:
        for alias in term.aliases:
            aliases.setdefault(tuple(_fold(alias).split()), []).append(term)
    by_first = {}
    for phrase, terms in aliases.items():
        by_first.setdefault(phrase[0], []).append((phrase, terms))
    for entries in by_first.values():
        entries.sort(key=lambda item: (-len(item[0]), item[0]))
    return by_first


def _match(text, action, index, prefixes):
    trace = {'action_id': action['id'], 'status': 'unmatched', 'span': None,
             'alternatives': [], 'canonical_id': None}
    try:
        words = [t for t in _surface(text, action['start'], action['end']) if t[0] == 'word']
    except ValueError:
        trace['status'] = 'unbalanced_context'
        return trace
    for i, word in enumerate(words):
        entries = index.get(_fold(word[1]), ())
        if not entries or _fold(text[action['start']:word[2]]) not in prefixes:
            continue
        for phrase, terms in entries:
            chunk = words[i:i + len(phrase)]
            if (len(chunk) != len(phrase) or tuple(_fold(w[1]) for w in chunk) != phrase
                    or any(not text[a[3]:b[2]].isspace() for a, b in zip(chunk, chunk[1:]))):
                continue
            start, end = chunk[0][2], chunk[-1][3]
            trace['span'] = {'start': start, 'end': end, 'text': text[start:end]}
            trace['alternatives'] = [{'canonical_id': t.canonical_id, 'label': t.label}
                                     for t in sorted(terms, key=lambda t: t.canonical_id)]
            if len(terms) == 1:
                trace['status'] = 'mapped'
                trace['canonical_id'] = terms[0].canonical_id
            else:
                trace['status'] = 'ambiguous_alias'
            return trace
    return trace


def _normalize(corpus, procedural, config):
    if not isinstance(corpus, TextCorpus) or not isinstance(config, TerminologyConfig):
        raise ContractError('Expected TextCorpus and TerminologyConfig')
    validate_procedural_artifact(procedural, corpus)
    index = _index(config)
    prefixes = {_fold(p) for p in config.prefixes}
    rows = copy.deepcopy(procedural['records'])
    inspected = []
    for record, row in zip(corpus.records, rows):
        traces = []
        for action in row['actions']:
            if action['review_status'] != 'candidate' or action['canonical_id'] is not None:
                raise ContractError('Normalization requires unreviewed actions without canonical IDs')
            trace = _match(record.original_text, action, index, prefixes)
            if trace['status'] == 'mapped':
                action['canonical_id'] = trace['canonical_id']
            elif trace['status'] in ('ambiguous_alias', 'unbalanced_context'):
                row['analysis_status'] = 'ambiguous'
            traces.append(trace)
        inspected.append({'record_id': record.record_id, 'actions': traces})
    vocabulary = [{'canonical_id': t.canonical_id, 'label': t.label, 'aliases': list(t.aliases)}
                  for t in config.terms]
    settings = {'rule_revision': '1', 'upstream_sha256': procedural['result_sha256'],
                'terms': vocabulary, 'terms_sha256': _json_digest(vocabulary),
                'prefixes': list(config.prefixes)}
    result = build_procedural_artifact(corpus, rows,
        producer_id='nlp-lab.local-action-terminology', producer_revision='1',
        evidence_kind=EvidenceKind.DETERMINISTIC, settings=settings)
    inspection = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'upstream_sha256': procedural['result_sha256'],
                  'procedural_sha256': result['result_sha256'], 'records': inspected}
    inspection['result_sha256'] = _json_digest(inspection)
    return result, inspection


def normalize_action_terms(corpus: TextCorpus, procedural: dict, config: TerminologyConfig) -> dict:
    """Assign unique caller-declared canonical IDs without changing source text."""
    return _normalize(corpus, procedural, config)[0]


def inspect_action_terms(corpus: TextCorpus, procedural: dict, config: TerminologyConfig) -> dict:
    """Return source spans, unmapped actions and ambiguous alias alternatives."""
    return _normalize(corpus, procedural, config)[1]
