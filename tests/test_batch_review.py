"""Batch review, portable rules and explicit approval."""
import copy
import unittest

from nlp_lab.batch_review import (
    CorrectionRule, ReviewDecision, RuleApproval, build_correction_ruleset, rules_from_ruleset,
    preview_batch_review, apply_batch_review, validate_batch_review,
)
from nlp_lab.contracts import ContractError, EvidenceKind
from nlp_lab.procedures import build_procedural_artifact, relation_between, validate_procedural_artifact
from test_action_review import fixture


class BatchReviewTests(unittest.TestCase):
    def test_ruleset_roundtrip_and_approved_changes(self):
        corpus, upstream = fixture()
        rules = (CorrectionRule('inspect-rule', match_canonical_id=None, match_text='INSPECT   valve',
                                set_canonical_id='inspect', facets=(('activity', 'planned'),)),)
        ruleset = build_correction_ruleset('local', 'v1', rules)
        loaded = rules_from_ruleset(ruleset)
        preview = preview_batch_review(corpus, upstream, loaded)
        first = preview['entries'][0]
        self.assertEqual(first['status'], 'suggested')
        original = copy.deepcopy(upstream)
        approval = RuleApproval(first['action_id'], 'inspect-rule', 'Reviewed suggestion')
        result = apply_batch_review(corpus, upstream, preview, rules=loaded,
                                    approvals=(approval,), reviewer_id='r1')
        validate_batch_review(result, corpus, upstream, preview, rules=loaded,
                              approvals=(approval,), reviewer_id='r1')
        validate_procedural_artifact(result['procedural'], corpus)
        action = result['procedural']['records'][0]['actions'][0]
        self.assertEqual(action['canonical_id'], 'inspect')
        self.assertEqual(action['interpretation']['activity'], 'planned')
        self.assertEqual(action['review_status'], 'candidate')
        self.assertEqual(upstream, original)
        self.assertEqual(result['review']['operations'][0]['origin']['kind'], 'approved_rule')
        bad = copy.deepcopy(ruleset)
        bad['revision'] = 'v2'
        with self.assertRaises(ContractError):
            rules_from_ruleset(bad)

    def test_conflicts_and_no_change_cannot_be_approved(self):
        corpus, upstream = fixture()
        rules = (CorrectionRule('one', match_text='inspect valve', set_canonical_id='a'),
                 CorrectionRule('two', match_text='inspect valve', set_canonical_id='b'))
        preview = preview_batch_review(corpus, upstream, rules)
        entry = preview['entries'][0]
        self.assertEqual(entry['status'], 'conflict')
        with self.assertRaises(ContractError):
            apply_batch_review(corpus, upstream, preview, rules=rules,
                approvals=(RuleApproval(entry['action_id'], 'one', 'Try'),))
        no_change = (CorrectionRule('noop', match_text='inspect valve', clear_canonical_id=True),)
        preview = preview_batch_review(corpus, upstream, no_change)
        self.assertEqual(preview['entries'][0]['status'], 'no_change')

    def test_manual_decisions_and_relation_warnings(self):
        corpus, upstream = fixture()
        rows = copy.deepcopy(upstream['records'])
        a, b = rows[0]['actions']
        rel = relation_between(corpus.records[0], a['id'], b['id'], relation_kind='precedes',
                               occurrence_key='r', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        rows[0]['relations'].append(rel)
        upstream = build_procedural_artifact(corpus, rows, producer_id='fixture', producer_revision='2',
                                             evidence_kind=EvidenceKind.DETERMINISTIC)
        preview = preview_batch_review(corpus, upstream)
        decisions = (ReviewDecision(a['id'], 'rejected', 'Incorrect extraction'),
                     ReviewDecision(b['id'], 'accepted', 'Verified'))
        result = apply_batch_review(corpus, upstream, preview, decisions=decisions)
        self.assertEqual(result['procedural']['records'][0]['relations'][0]['id'], rel['id'])
        self.assertEqual(result['review']['operations'][1]['related_rejected_relation_ids'], [rel['id']])

    def test_stale_preview_duplicates_and_unknown_ids(self):
        corpus, upstream = fixture()
        rules = (CorrectionRule('rule', match_text='inspect valve', decision='accepted'),)
        preview = preview_batch_review(corpus, upstream, rules)
        aid = preview['entries'][0]['action_id']
        with self.assertRaises(ContractError):
            apply_batch_review(corpus, upstream, preview)
        with self.assertRaises(ContractError):
            apply_batch_review(corpus, upstream, preview, rules=rules,
                decisions=(ReviewDecision(aid, 'accepted', 'Manual'),),
                approvals=(RuleApproval(aid, 'rule', 'Duplicate'),))
        with self.assertRaises(ContractError):
            apply_batch_review(corpus, upstream, preview, rules=rules,
                decisions=(ReviewDecision('missing', 'accepted', 'Unknown'),))
        bad = copy.deepcopy(preview)
        bad['entries'][0]['status'] = 'suggested-but-forged'
        with self.assertRaises(ContractError):
            apply_batch_review(corpus, upstream, bad, rules=rules)

    def test_rule_validation(self):
        with self.assertRaises(ContractError):
            CorrectionRule('r', set_canonical_id='x')
        with self.assertRaises(ContractError):
            CorrectionRule('r', match_text='x', set_canonical_id='x', clear_canonical_id=True)
        with self.assertRaises(ContractError):
            CorrectionRule('r', match_text='x', facets=(('activity', 'certain'),))
        rule = CorrectionRule('r', match_text='x', decision='accepted')
        with self.assertRaises(ContractError):
            build_correction_ruleset('name', '1', (rule, rule))
