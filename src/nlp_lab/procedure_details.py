"""NLP-07D: explicit lexical cues for procedural detail candidates.

The caller declares cue roles and units. These rules do not establish actual
outcomes, execution state, condition scope, or semantic correctness.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import re

from .action_arguments import _surface
from .contracts import ContractError, EvidenceKind, _json_digest
from .corpus import TextCorpus
from .procedures import argument_for_span, build_procedural_artifact, validate_procedural_artifact

SCHEMA = 'nlp-lab.procedure-detail-inspection@1'
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
_ROLES = frozenset({'parameter', 'quantity', 'condition', 'outcome'})


@dataclass(frozen=True)
class DetailCue:
    """An explicit literal cue, for example condition='if' or outcome='result'."""
    role: str
    text: str

    def __post_init__(self):
        if type(self.role) is not str or self.role not in _ROLES:
            raise ContractError('Unsupported detail role')
        if (type(self.text) is not str or not self.text
                or any(not _WORD.fullmatch(w) for w in self.text.split())
                or self.text != ' '.join(self.text.split())):
            raise ContractError('Cue must contain words separated by single spaces')


@dataclass(frozen=True)
class DetailConfig:
    cues: tuple[DetailCue, ...]
    units: tuple[str, ...] = ()

    def __post_init__(self):
        if (not isinstance(self.cues, tuple) or not self.cues
                or any(not isinstance(c, DetailCue) for c in self.cues)):
            raise ContractError('Provide a nonempty tuple of DetailCue values')
        if len({c.text.casefold() for c in self.cues}) != len(self.cues):
            raise ContractError('A cue cannot have multiple roles')
        if (not isinstance(self.units, tuple)
                or any(type(u) is not str or not u or u != u.strip()
                       or any(ch.isspace() for ch in u) for u in self.units)
                or len(set(self.units)) != len(self.units)):
            raise ContractError('Units must be distinct nonempty literal strings without whitespace')


def _cues(text, words, config):
    """Match longest declared multiword cue at each top-level word."""
    patterns = sorted(((tuple(c.text.casefold().split()), c) for c in config.cues),
                      key=lambda p: (-len(p[0]), p[0]))
    i = 0
    while i < len(words):
        for parts, cue in patterns:
            chunk = words[i:i + len(parts)]
            if (len(chunk) == len(parts)
                    and tuple(w[1] for w in chunk) == parts
                    and all(text[a[3]:b[2]].isspace() for a, b in zip(chunk, chunk[1:]))):
                yield cue, chunk[0][2], chunk[-1][3]
                i += len(parts)
                break
        else:
            i += 1


def _value_span(text, start, end):
    while start < end and (text[start].isspace() or text[start] in ':='):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ',;.!?'):
        end -= 1
    return start, end


def _quantity(text, start, end, units):
    """Accept only a complete number and optional explicitly declared unit."""
    match = _NUMBER.match(text, start, end)
    if not match:
        return None
    number = match.group()
    suffix = text[match.end():end].strip()
    if suffix and suffix not in units:
        return None
    return number, suffix or None


def _extract(corpus, procedural, config):
    if not isinstance(corpus, TextCorpus) or not isinstance(config, DetailConfig):
        raise ContractError('Expected TextCorpus and DetailConfig')
    validate_procedural_artifact(procedural, corpus)
    rows = copy.deepcopy(procedural['records'])
    inspected = []
    for record, row in zip(corpus.records, rows):
        traces = []
        for action in row['actions']:
            if (action['review_status'] != 'candidate'
                    or any(a['role'] not in ('object', 'target') for a in action['arguments'])):
                raise ContractError('Detail extraction requires unreviewed actions with only optional object/target arguments')
            text = record.original_text
            try:
                surface = list(_surface(text, action['start'], action['end']))
            except ValueError:
                traces.append({'action_id': action['id'], 'status': 'unbalanced_context', 'cues': []})
                row['analysis_status'] = 'ambiguous'
                continue
            words = [t for t in surface if t[0] == 'word']
            hits = list(_cues(text, words, config))
            details = []
            for index, (cue, cue_start, cue_end) in enumerate(hits):
                end = hits[index + 1][1] if index + 1 < len(hits) else action['end']
                # A top-level comma ends a detail. Quoted/nested commas are shielded.
                end = next((t[2] for t in surface if t[0] == 'comma'
                            and cue_end <= t[2] < end
                            and not (t[2] > 0 and t[2] + 1 < len(text)
                                     and text[t[2] - 1].isdigit()
                                     and text[t[2] + 1].isdigit())), end)
                start, end = _value_span(text, cue_end, end)
                trace = {'role': cue.role, 'cue_start': cue_start, 'cue_end': cue_end,
                         'cue_text': text[cue_start:cue_end], 'status': 'candidate',
                         'argument_id': None, 'overlapping_argument_ids': []}
                value = None
                unit = None
                if not text[action['start']:cue_start].strip():
                    trace['status'] = 'leading_cue_requires_review'
                elif start >= end:
                    trace['status'] = 'empty_value'
                elif cue.role == 'quantity':
                    quantity = _quantity(text, start, end, config.units)
                    if quantity is None:
                        trace['status'] = 'unrecognized_quantity_or_unit'
                    else:
                        value, unit = quantity
                if trace['status'] == 'candidate':
                    arg = argument_for_span(record, start, end, role=cue.role,
                        occurrence_key=f"NLP-07D:{action['id']}:{cue.role}:{cue_start}",
                        evidence_kind=EvidenceKind.DETERMINISTIC,
                        normalized_value=value, unit=unit)
                    trace['argument_id'] = arg['id']
                    trace['overlapping_argument_ids'] = [
                        a['id'] for a in action['arguments']
                        if a['start'] < end and start < a['end']]
                    action['arguments'].append(arg)
                if trace['status'] != 'candidate' or trace['overlapping_argument_ids']:
                    row['analysis_status'] = 'ambiguous'
                details.append(trace)
            traces.append({'action_id': action['id'],
                           'status': 'inspected' if hits else 'no_cues', 'cues': details})
        inspected.append({'record_id': record.record_id, 'actions': traces})
    settings = {'rule_revision': '1', 'upstream_sha256': procedural['result_sha256'],
                'cues': [{'role': c.role, 'text': c.text} for c in config.cues],
                'units': list(config.units)}
    result = build_procedural_artifact(corpus, rows,
        producer_id='nlp-lab.local-procedure-details', producer_revision='1',
        evidence_kind=EvidenceKind.DETERMINISTIC, settings=settings)
    inspection = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'upstream_sha256': procedural['result_sha256'],
                  'procedural_sha256': result['result_sha256'], 'records': inspected}
    inspection['result_sha256'] = _json_digest(inspection)
    return result, inspection


def extract_procedure_details(corpus: TextCorpus, procedural: dict, config: DetailConfig) -> dict:
    """Add candidate detail arguments without changing upstream actions or facets."""
    return _extract(corpus, procedural, config)[0]


def inspect_procedure_details(corpus: TextCorpus, procedural: dict, config: DetailConfig) -> dict:
    """Return cue spans, rejected quantities and overlapping argument IDs."""
    return _extract(corpus, procedural, config)[1]
