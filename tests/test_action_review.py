"""Manual action edits preserve source and retain explicit audit history."""
import copy
import unittest

from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.action_arguments import ArgumentRule, ArgumentExtractionConfig, extract_action_arguments
from nlp_lab.action_review import (ActionEdit, ActionReplacement, NewArgument,
                                   apply_action_edits, validate_action_edits)
from nlp_lab.contracts import ContractError, EvidenceKind, NativeTextRef, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import (action_for_span, build_procedural_artifact, empty_procedure_row,
                                relation_between, validate_procedural_artifact)


def fixture():
    record = TextRecord.from_text(NativeTextRef('notes', 'rev', 'r1'), 'inspect valve; close lid')
    corpus = TextCorpus.create('review', [record])
    actions = extract_action_candidates(corpus, ActionExtractionConfig(('inspect', 'close')))
    actions = extract_action_arguments(corpus, actions, ArgumentExtractionConfig((
        ArgumentRule('inspect'), ArgumentRule('close'))))
    return corpus, actions


class ReviewTests(unittest.TestCase):
    def test_merge_with_explicit_argument_allocation(self):
        corpus, upstream = fixture()
        row = upstream['records'][0]
        actions = row['actions']
        args = tuple(a['arguments'][0]['id'] for a in actions)
        edit = ActionEdit('merge', row['record_id'], tuple(a['id'] for a in actions),
            (ActionReplacement(0, len(corpus.records[0].original_text), 'combined', args),),
            'Operator identified one action')
        original = copy.deepcopy(upstream)
        result = apply_action_edits(corpus, upstream, (edit,), reviewer_id='reviewer')
        validate_action_edits(result, corpus, upstream, (edit,), reviewer_id='reviewer')
        validate_procedural_artifact(result['procedural'], corpus)
        merged = result['procedural']['records'][0]['actions'][0]
        self.assertEqual(merged['canonical_id'], 'combined')
        self.assertEqual([a['id'] for a in merged['arguments']], list(args))
        self.assertEqual(merged['evidence_kind'], 'human_annotation')
        self.assertEqual(len(result['review']['operations'][0]['original_actions']), 2)
        self.assertEqual(upstream, original)
        self.assertEqual(result['review']['result_sha256'], _json_digest({
            k: v for k, v in result['review'].items() if k != 'result_sha256'}))

    def test_split_and_correct(self):
        corpus, _ = fixture()
        record = corpus.records[0]
        row = empty_procedure_row(record, analysis_status='ok')
        row['actions'] = [action_for_span(record, 0, len(record.original_text),
            occurrence_key='one', evidence_kind=EvidenceKind.DETERMINISTIC)]
        upstream = build_procedural_artifact(corpus, [row], producer_id='fixture',
            producer_revision='1', evidence_kind=EvidenceKind.DETERMINISTIC)
        action = upstream['records'][0]['actions'][0]
        split = ActionEdit('split', record.record_id, (action['id'],),
            (ActionReplacement(0, 13, 'inspect'), ActionReplacement(15, 24, 'close')),
            'Two separate actions')
        result = apply_action_edits(corpus, upstream, (split,))
        actions = result['procedural']['records'][0]['actions']
        self.assertEqual([a['text'] for a in actions], ['inspect valve', 'close lid'])
        correct = ActionEdit('correct', record.record_id, (actions[0]['id'],),
            (ActionReplacement(0, 13, 'inspect', facets=(('activity', 'performed'),)),),
            'Explicit reviewer interpretation')
        corrected = apply_action_edits(corpus, result['procedural'], (correct,))
        self.assertEqual(corrected['procedural']['records'][0]['actions'][0]
                         ['interpretation']['activity'], 'performed')

    def test_arguments_cannot_be_silently_dropped_or_duplicated(self):
        corpus, upstream = fixture()
        row = upstream['records'][0]
        action = row['actions'][0]
        edit = ActionEdit('correct', row['record_id'], (action['id'],),
                          (ActionReplacement(0, 7),), 'Narrow span')
        with self.assertRaises(ContractError):
            apply_action_edits(corpus, upstream, (edit,))
        dropped = ActionEdit('correct', row['record_id'], (action['id'],),
            (ActionReplacement(0, 7),), 'Narrow span',
            drop_argument_ids=(action['arguments'][0]['id'],))
        result = apply_action_edits(corpus, upstream, (dropped,))
        self.assertFalse(result['procedural']['records'][0]['actions'][0]['arguments'])
        self.assertEqual(len(result['review']['operations'][0]['original_actions'][0]['arguments']), 1)

    def test_new_argument_and_explicit_role_correction(self):
        corpus, upstream = fixture()
        row = upstream['records'][0]
        action = row['actions'][0]
        old_arg = action['arguments'][0]
        replacement = ActionReplacement(0, 13, 'inspect',
            new_arguments=(NewArgument(8, 13, 'target'),))
        edit = ActionEdit('correct', row['record_id'], (action['id'],), (replacement,),
                          'Correct role', drop_argument_ids=(old_arg['id'],))
        result = apply_action_edits(corpus, upstream, (edit,))
        arg = result['procedural']['records'][0]['actions'][0]['arguments'][0]
        self.assertEqual((arg['role'], arg['text'], arg['evidence_kind']),
                         ('target', 'valve', 'human_annotation'))
        invalid = ActionReplacement(0, 7, new_arguments=(NewArgument(8, 13, 'target'),))
        with self.assertRaises(ContractError):
            apply_action_edits(corpus, upstream, (ActionEdit('correct', row['record_id'],
                (action['id'],), (invalid,), 'Invalid span', drop_argument_ids=(old_arg['id'],)),))

    def test_relations_require_explicit_removal(self):
        corpus, upstream = fixture()
        rows = copy.deepcopy(upstream['records'])
        a, b = rows[0]['actions']
        relation = relation_between(corpus.records[0], a['id'], b['id'], relation_kind='precedes',
            occurrence_key='r', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        rows[0]['relations'].append(relation)
        upstream = build_procedural_artifact(corpus, rows, producer_id='fixture',
            producer_revision='1', evidence_kind=EvidenceKind.DETERMINISTIC)
        replacement = ActionReplacement(a['start'], a['end'], argument_ids=(a['arguments'][0]['id'],))
        with self.assertRaises(ContractError):
            apply_action_edits(corpus, upstream, (ActionEdit('correct', rows[0]['record_id'],
                (a['id'],), (replacement,), 'Correction'),))
        edit = ActionEdit('correct', rows[0]['record_id'], (a['id'],), (replacement,),
                          'Review relation separately', drop_relation_ids=(relation['id'],))
        result = apply_action_edits(corpus, upstream, (edit,))
        self.assertFalse(result['procedural']['records'][0]['relations'])
        self.assertEqual(result['review']['operations'][0]['removed_relations'][0]['id'], relation['id'])

    def test_stale_invalid_and_tampered_plans(self):
        corpus, upstream = fixture()
        row = upstream['records'][0]
        action = row['actions'][0]
        replacement = ActionReplacement(action['start'], action['end'],
                                         argument_ids=(action['arguments'][0]['id'],))
        edit = ActionEdit('correct', row['record_id'], (action['id'],), (replacement,), 'Review')
        result = apply_action_edits(corpus, upstream, (edit,), reviewer_id='r1')
        self.assertEqual(result, apply_action_edits(corpus, upstream, (edit,), reviewer_id='r1'))
        other = TextCorpus.create('review', [
            TextRecord.from_text(NativeTextRef('notes', 'rev', 'r1'), 'inspect pump; close lid')])
        with self.assertRaises(ContractError):
            apply_action_edits(other, upstream, (edit,))
        bad = copy.deepcopy(result)
        bad['review']['reviewer_id'] = 'other'
        with self.assertRaises(ContractError):
            validate_action_edits(bad, corpus, upstream, (edit,), reviewer_id='r1')
        with self.assertRaises(ContractError):
            apply_action_edits(corpus, upstream, (edit, edit))
        with self.assertRaises(ContractError):
            ActionReplacement(0, 1, facets=(('activity', 'invented'),))
        with self.assertRaises(ContractError):
            ActionEdit('split', row['record_id'], (action['id'],), (replacement,), 'Review')
        with self.assertRaises(ContractError):
            apply_action_edits(corpus, upstream, (ActionEdit('correct', row['record_id'],
                (action['id'],), (ActionReplacement(0, 999),), 'Invalid'),))
