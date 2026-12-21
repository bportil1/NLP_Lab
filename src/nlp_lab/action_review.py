"""NLP-07J: explicit, non-destructive manual action corrections.

Edits produce a new procedural artifact and a separate review ledger. They
never modify source text. Argument allocation and relation removal are explicit.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math

from .contracts import ContractError, EvidenceKind, _id, _json_digest
from .corpus import TextCorpus
from .procedures import (_INTERPRETATION, _ROLES, action_for_span, argument_for_span, build_procedural_artifact,
                         validate_procedural_artifact)

SCHEMA = 'nlp-lab.action-review@1'


def _ids(values, name, *, nonempty=False):
    if not isinstance(values, tuple) or (nonempty and not values):
        raise ContractError(f'{name} must be a tuple of IDs')
    for value in values:
        _id(value, name)
    if len(set(values)) != len(values):
        raise ContractError(f'Duplicate {name}')


@dataclass(frozen=True)
class NewArgument:
    """Explicit new source annotation for a replacement action."""
    start: int
    end: int
    role: str
    normalized_value: str | int | float | bool | None = None
    unit: str | None = None

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ContractError('New argument needs a nonempty source span')
        if type(self.role) is not str or self.role not in _ROLES:
            raise ContractError('Invalid new argument role')
        if (self.normalized_value is not None and type(self.normalized_value) not in (str, int, float, bool)
                or type(self.normalized_value) is float and not math.isfinite(self.normalized_value)):
            raise ContractError('New argument value must be a finite JSON scalar')
        if self.unit is not None:
            _id(self.unit, 'unit')


@dataclass(frozen=True)
class ActionReplacement:
    """An explicit source span and optional metadata for a replacement action."""
    start: int
    end: int
    canonical_id: str | None = None
    argument_ids: tuple[str, ...] = ()
    facets: tuple[tuple[str, str], ...] = ()
    new_arguments: tuple[NewArgument, ...] = ()

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ContractError('Replacement needs a nonempty source span')
        if self.canonical_id is not None:
            _id(self.canonical_id, 'canonical_id')
        _ids(self.argument_ids, 'argument_ids')
        if (not isinstance(self.new_arguments, tuple)
                or any(not isinstance(a, NewArgument) for a in self.new_arguments)):
            raise ContractError('new_arguments must be a tuple of NewArgument values')
        if not isinstance(self.facets, tuple):
            raise ContractError('Replacement facets must be a tuple of pairs')
        seen = set()
        for pair in self.facets:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ContractError('Replacement facets must be pairs')
            key, value = pair
            if (type(key) is not str or key not in _INTERPRETATION or type(value) is not str
                    or value not in _INTERPRETATION[key] or key in seen):
                raise ContractError('Invalid or duplicate replacement facet')
            seen.add(key)


@dataclass(frozen=True)
class ActionEdit:
    kind: str
    record_id: str
    action_ids: tuple[str, ...]
    replacements: tuple[ActionReplacement, ...]
    reason: str
    drop_argument_ids: tuple[str, ...] = ()
    drop_relation_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in ('merge', 'split', 'correct'):
            raise ContractError('Edit kind must be merge, split or correct')
        _id(self.record_id, 'record_id')
        _id(self.reason, 'reason')
        _ids(self.action_ids, 'action_ids', nonempty=True)
        _ids(self.drop_argument_ids, 'drop_argument_ids')
        _ids(self.drop_relation_ids, 'drop_relation_ids')
        if (not isinstance(self.replacements, tuple)
                or any(not isinstance(r, ActionReplacement) for r in self.replacements)):
            raise ContractError('Provide explicit replacement actions')
        n, m = len(self.action_ids), len(self.replacements)
        if not ((self.kind == 'merge' and n >= 2 and m == 1)
                or (self.kind == 'split' and n == 1 and m >= 2)
                or (self.kind == 'correct' and n == 1 and m == 1)):
            raise ContractError('Edit action counts do not match its kind')


def _plan(edits):
    if not isinstance(edits, tuple) or any(not isinstance(e, ActionEdit) for e in edits):
        raise ContractError('Edits must be a tuple of ActionEdit values')
    return [{'kind': e.kind, 'record_id': e.record_id, 'action_ids': list(e.action_ids),
             'reason': e.reason, 'drop_argument_ids': list(e.drop_argument_ids),
             'drop_relation_ids': list(e.drop_relation_ids),
             'replacements': [{'start': r.start, 'end': r.end, 'canonical_id': r.canonical_id,
                               'argument_ids': list(r.argument_ids), 'facets': dict(r.facets),
                               'new_arguments': [{'start': a.start, 'end': a.end, 'role': a.role,
                                   'normalized_value': a.normalized_value, 'unit': a.unit}
                                   for a in r.new_arguments]}
                              for r in e.replacements]} for e in edits]


def apply_action_edits(corpus: TextCorpus, procedural: dict, edits: tuple[ActionEdit, ...],
                       *, reviewer_id: str | None = None) -> dict:
    """Apply an explicit review plan atomically in memory and return result plus ledger."""
    validate_procedural_artifact(procedural, corpus)
    if reviewer_id is not None:
        _id(reviewer_id, 'reviewer_id')
    plan = _plan(edits)
    plan_sha = _json_digest({'reviewer_id': reviewer_id, 'operations': plan})
    rows = copy.deepcopy(procedural['records'])
    row_index = {r['record_id']: i for i, r in enumerate(rows)}
    ledger = []
    for position, edit in enumerate(edits):
        if edit.record_id not in row_index:
            raise ContractError('Edit refers to an unknown source record')
        index = row_index[edit.record_id]
        row, record = rows[index], corpus.records[index]
        by_id = {a['id']: a for a in row['actions']}
        if set(edit.action_ids) - set(by_id):
            raise ContractError('Edit refers to an unknown or already replaced action')
        old_ids = set(edit.action_ids)
        old = [a for a in row['actions'] if a['id'] in old_ids]
        old_args = {arg['id']: arg for a in old for arg in a['arguments']}
        allocated = [arg_id for r in edit.replacements for arg_id in r.argument_ids]
        if len(set(allocated)) != len(allocated):
            raise ContractError('An argument cannot be assigned to multiple replacements')
        if (set(allocated) & set(edit.drop_argument_ids)
                or set(allocated) | set(edit.drop_argument_ids) != set(old_args)):
            raise ContractError('Allocate or explicitly drop every affected argument exactly once')
        touched = [r for r in row['relations']
                   if r['source_id'] in old_ids or r['target_id'] in old_ids]
        if {r['id'] for r in touched} != set(edit.drop_relation_ids):
            raise ContractError('Explicitly acknowledge every affected relation for removal')
        if record.original_text is None:
            raise ContractError('Cannot edit missing source text')
        spans = [(r.start, r.end) for r in edit.replacements]
        if any(end > len(record.original_text) for _, end in spans):
            raise ContractError('Replacement span exceeds original text')
        if edit.kind == 'merge' and (spans[0][0] > min(a['start'] for a in old)
                                      or spans[0][1] < max(a['end'] for a in old)):
            raise ContractError('Merged span must cover all selected actions')
        if edit.kind == 'split':
            if (any(a < old[0]['start'] or b > old[0]['end'] for a, b in spans)
                    or any(left[1] > right[0] for left, right in zip(spans, spans[1:]))):
                raise ContractError('Split spans must be ordered, disjoint and inside the original action')
        new = []
        for j, replacement in enumerate(edit.replacements):
            args = [copy.deepcopy(old_args[k]) for k in replacement.argument_ids]
            if any(a['start'] < replacement.start or a['end'] > replacement.end for a in args):
                raise ContractError('Allocated argument must lie inside its replacement span')
            for k, annotation in enumerate(replacement.new_arguments):
                if annotation.start < replacement.start or annotation.end > replacement.end:
                    raise ContractError('New argument must lie inside its replacement span')
                args.append(argument_for_span(record, annotation.start, annotation.end,
                    occurrence_key=f'NLP-07J:{procedural["result_sha256"]}:{plan_sha}:{position}:{j}:{k}',
                    role=annotation.role, evidence_kind=EvidenceKind.HUMAN_ANNOTATION,
                    normalized_value=annotation.normalized_value, unit=annotation.unit))
            facets = {key: 'unknown' for key in _INTERPRETATION}
            facets.update(dict(replacement.facets))
            action = action_for_span(record, replacement.start, replacement.end,
                occurrence_key=f'NLP-07J:{procedural["result_sha256"]}:{plan_sha}:{position}:{j}',
                evidence_kind=EvidenceKind.HUMAN_ANNOTATION, interpretation=facets,
                canonical_id=replacement.canonical_id, arguments=args)
            new.append(action)
        insertion = next(i for i, a in enumerate(row['actions']) if a['id'] in old_ids)
        remaining = [a for a in row['actions'] if a['id'] not in old_ids]
        remaining[insertion:insertion] = new
        row['actions'] = remaining
        row['relations'] = [r for r in row['relations'] if r['id'] not in set(edit.drop_relation_ids)]
        ledger.append({'operation_index': position, 'record_id': edit.record_id,
                       'original_actions': old, 'replacement_actions': new,
                       'removed_relations': touched})
    result = build_procedural_artifact(corpus, rows, producer_id='nlp-lab.manual-action-review',
        producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION,
        settings={'upstream_sha256': procedural['result_sha256'], 'plan_sha256': plan_sha,
                  'reviewer_id': reviewer_id, 'operations': plan})
    review = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
              'upstream_sha256': procedural['result_sha256'], 'procedural_sha256': result['result_sha256'],
              'reviewer_id': reviewer_id, 'plan': plan, 'plan_sha256': plan_sha, 'operations': ledger}
    review['result_sha256'] = _json_digest(review)
    return {'procedural': result, 'review': review}


def validate_action_edits(result: dict, corpus: TextCorpus, procedural: dict,
                          edits: tuple[ActionEdit, ...], *, reviewer_id: str | None = None) -> dict:
    """Recompute the transaction and verify the review ledger and output."""
    if not isinstance(result, dict) or result != apply_action_edits(corpus, procedural, edits, reviewer_id=reviewer_id):
        raise ContractError('Action edit result does not match its sources and plan')
    return result
