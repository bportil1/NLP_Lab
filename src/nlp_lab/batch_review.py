"""NLP-07K: batch review and explicitly approved reusable correction rules.

Rules propose metadata changes. They never alter text, spans or relations.
Conflicting rules require manual review. Applying a proposal requires an
explicit approval against a source-bound preview.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

from .contracts import ContractError, EvidenceKind, _id, _json_digest
from .corpus import TextCorpus
from .procedures import (_INTERPRETATION, build_procedural_artifact,
                         validate_procedural_artifact)

RULESET_SCHEMA = 'nlp-lab.action-correction-rules@1'
PREVIEW_SCHEMA = 'nlp-lab.batch-review-preview@1'
REVIEW_SCHEMA = 'nlp-lab.batch-review@1'
_DECISIONS = frozenset({'accepted', 'rejected', 'needs_review'})


def _fold(text):
    return ' '.join(text.casefold().split())


def _facets(pairs):
    if not isinstance(pairs, tuple):
        raise ContractError('Facets must be a tuple of pairs')
    seen = set()
    for pair in pairs:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ContractError('Facets must be pairs')
        key, value = pair
        if (type(key) is not str or key not in _INTERPRETATION or type(value) is not str
                or value not in _INTERPRETATION[key] or key in seen):
            raise ContractError('Invalid or duplicate facet')
        seen.add(key)


@dataclass(frozen=True)
class CorrectionRule:
    rule_id: str
    match_text: str | None = None
    match_canonical_id: str | None = None
    set_canonical_id: str | None = None
    clear_canonical_id: bool = False
    facets: tuple[tuple[str, str], ...] = ()
    decision: str | None = None

    def __post_init__(self):
        _id(self.rule_id, 'rule_id')
        for name in ('match_text', 'match_canonical_id', 'set_canonical_id'):
            value = getattr(self, name)
            if value is not None:
                _id(value, name)
        if self.match_text is None and self.match_canonical_id is None:
            raise ContractError('A rule needs a text or canonical-ID match')
        if type(self.clear_canonical_id) is not bool or (self.clear_canonical_id and self.set_canonical_id is not None):
            raise ContractError('Cannot both set and clear a canonical ID')
        _facets(self.facets)
        if self.decision is not None and (type(self.decision) is not str or self.decision not in _DECISIONS):
            raise ContractError('Invalid rule decision')
        if not (self.set_canonical_id is not None or self.clear_canonical_id or self.facets or self.decision):
            raise ContractError('A rule must propose a change')


@dataclass(frozen=True)
class ReviewDecision:
    action_id: str
    decision: str
    reason: str

    def __post_init__(self):
        _id(self.action_id, 'action_id')
        _id(self.reason, 'reason')
        if type(self.decision) is not str or self.decision not in _DECISIONS:
            raise ContractError('Invalid review decision')


@dataclass(frozen=True)
class RuleApproval:
    action_id: str
    rule_id: str
    reason: str

    def __post_init__(self):
        for name in ('action_id', 'rule_id', 'reason'):
            _id(getattr(self, name), name)


def _rule_data(rules):
    if (not isinstance(rules, tuple) or any(not isinstance(r, CorrectionRule) for r in rules)
            or len({r.rule_id for r in rules}) != len(rules)):
        raise ContractError('Provide distinct correction rules')
    return [{'rule_id': r.rule_id, 'match_text': r.match_text,
             'match_canonical_id': r.match_canonical_id, 'set_canonical_id': r.set_canonical_id,
             'clear_canonical_id': r.clear_canonical_id, 'facets': dict(r.facets),
             'decision': r.decision} for r in sorted(rules, key=lambda r: r.rule_id)]


def _seal(body):
    return {**body, 'result_sha256': _json_digest(body)}


def build_correction_ruleset(name: str, revision: str, rules: tuple[CorrectionRule, ...]) -> dict:
    _id(name, 'name')
    _id(revision, 'revision')
    return _seal({'schema': RULESET_SCHEMA, 'name': name, 'revision': revision, 'rules': _rule_data(rules)})


def rules_from_ruleset(ruleset: dict) -> tuple[CorrectionRule, ...]:
    """Load and validate a portable ruleset without executing code."""
    try:
        rules = tuple(CorrectionRule(r['rule_id'], r['match_text'], r['match_canonical_id'],
                      r['set_canonical_id'], r['clear_canonical_id'],
                      tuple(sorted(r['facets'].items())), r['decision']) for r in ruleset['rules'])
        expected = build_correction_ruleset(ruleset['name'], ruleset['revision'], rules)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ContractError('Malformed correction ruleset') from exc
    if ruleset != expected:
        raise ContractError('Correction ruleset checksum or content mismatch')
    return rules


def _matches(rule, action):
    return ((rule.match_text is None or _fold(rule.match_text) == _fold(action['text']))
            and (rule.match_canonical_id is None or rule.match_canonical_id == action['canonical_id']))


def _proposed(rule, action):
    after = {'canonical_id': action['canonical_id'], 'interpretation': dict(action['interpretation']),
             'review_status': action['review_status']}
    if rule.clear_canonical_id:
        after['canonical_id'] = None
    elif rule.set_canonical_id is not None:
        after['canonical_id'] = rule.set_canonical_id
    after['interpretation'].update(dict(rule.facets))
    if rule.decision is not None:
        after['review_status'] = rule.decision
    return after


def preview_batch_review(corpus: TextCorpus, procedural: dict,
                         rules: tuple[CorrectionRule, ...] = ()) -> dict:
    """Preview all rule matches against the pinned, unchanged source artifact."""
    validate_procedural_artifact(procedural, corpus)
    definitions = _rule_data(rules)
    ordered = sorted(rules, key=lambda r: r.rule_id)
    entries = []
    for row in procedural['records']:
        for action in row['actions']:
            matches = []
            before = {k: action[k] for k in ('canonical_id', 'interpretation', 'review_status')}
            for rule in ordered:
                if _matches(rule, action):
                    after = _proposed(rule, action)
                    matches.append({'rule_id': rule.rule_id, 'after': after, 'changes': after != before})
            status = ('no_match' if not matches else 'conflict' if len(matches) > 1 else
                      'suggested' if matches[0]['changes'] else 'no_change')
            entries.append({'record_id': row['record_id'], 'action_id': action['id'],
                            'start': action['start'], 'end': action['end'],
                            'status': status, 'matches': matches})
    return _seal({'schema': PREVIEW_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'upstream_sha256': procedural['result_sha256'], 'rules': definitions,
                  'rules_sha256': _json_digest(definitions), 'entries': entries})


def apply_batch_review(corpus: TextCorpus, procedural: dict, preview: dict, *,
                       rules: tuple[CorrectionRule, ...] = (),
                       decisions: tuple[ReviewDecision, ...] = (),
                       approvals: tuple[RuleApproval, ...] = (),
                       reviewer_id: str | None = None) -> dict:
    """Apply explicit decisions and approved nonconflicting suggestions in memory."""
    expected = preview_batch_review(corpus, procedural, rules)
    if not isinstance(preview, dict) or preview != expected:
        raise ContractError('Batch preview does not match the source and rules')
    if reviewer_id is not None:
        _id(reviewer_id, 'reviewer_id')
    if (not isinstance(decisions, tuple) or any(not isinstance(d, ReviewDecision) for d in decisions)
            or not isinstance(approvals, tuple) or any(not isinstance(a, RuleApproval) for a in approvals)):
        raise ContractError('Provide tuples of decisions and approvals')
    selected = [d.action_id for d in decisions] + [a.action_id for a in approvals]
    if len(set(selected)) != len(selected):
        raise ContractError('An action may be reviewed only once per batch')
    entries = {e['action_id']: e for e in preview['entries']}
    if set(selected) - set(entries):
        raise ContractError('Review refers to an unknown action')
    approval_by_id = {a.action_id: a for a in approvals}
    decision_by_id = {d.action_id: d for d in decisions}
    rows = copy.deepcopy(procedural['records'])
    ledger = []
    for row in rows:
        row_ledger = []
        for action in row['actions']:
            aid = action['id']
            if aid not in decision_by_id and aid not in approval_by_id:
                continue
            before = copy.deepcopy(action)
            if aid in decision_by_id:
                decision = decision_by_id[aid]
                action['review_status'] = decision.decision
                origin = {'kind': 'manual', 'reason': decision.reason}
            else:
                approval = approval_by_id[aid]
                entry = entries[aid]
                if (entry['status'] != 'suggested' or entry['matches'][0]['rule_id'] != approval.rule_id):
                    raise ContractError('Only a unique, changing rule suggestion can be approved')
                action.update(copy.deepcopy(entry['matches'][0]['after']))
                origin = {'kind': 'approved_rule', 'rule_id': approval.rule_id, 'reason': approval.reason}
            item = {'record_id': row['record_id'], 'action_id': aid, 'origin': origin,
                    'before': before, 'after': copy.deepcopy(action)}
            ledger.append(item)
            row_ledger.append(item)
        # Relations remain intact, with rejected endpoints surfaced for review.
        rejected = {a['id'] for a in row['actions'] if a['review_status'] == 'rejected'}
        flagged = {}
        for relation in row['relations']:
            if relation['source_id'] in rejected or relation['target_id'] in rejected:
                for endpoint in (relation['source_id'], relation['target_id']):
                    flagged.setdefault(endpoint, []).append(relation['id'])
        for item in row_ledger:
            item['related_rejected_relation_ids'] = sorted(flagged.get(item['action_id'], ()))
    result = build_procedural_artifact(corpus, rows, producer_id='nlp-lab.batch-action-review',
        producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION,
        settings={'upstream_sha256': procedural['result_sha256'], 'preview_sha256': preview['result_sha256'],
                  'reviewer_id': reviewer_id, 'operations_sha256': _json_digest(ledger)})
    review = _seal({'schema': REVIEW_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                    'upstream_sha256': procedural['result_sha256'], 'preview_sha256': preview['result_sha256'],
                    'procedural_sha256': result['result_sha256'], 'reviewer_id': reviewer_id,
                    'operations': ledger})
    return {'procedural': result, 'review': review}


def validate_batch_review(result: dict, corpus: TextCorpus, procedural: dict, preview: dict, **kwargs) -> dict:
    if not isinstance(result, dict) or result != apply_batch_review(corpus, procedural, preview, **kwargs):
        raise ContractError('Batch review does not match its source, preview and approvals')
    return result
