"""NLP-07G: candidate links, context gates and nontransitive components."""
import copy
import unittest

from nlp_lab.action_grouping import (
    ActionConcepts, GroupingConfig, group_action_candidates, validate_action_groups,
)
from nlp_lab.contracts import ContractError, EvidenceKind, NativeTextRef, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import (
    action_for_span, argument_for_span, build_procedural_artifact, empty_procedure_row,
)


def fixture(specs):
    records = []
    for i, (verb, obj, canonical, activity) in enumerate(specs):
        text = verb + (' ' + obj if obj else '')
        records.append(TextRecord.from_text(NativeTextRef('notes', 'rev', str(i)), text))
    corpus = TextCorpus.create('grouping', records)
    rows = []
    for record, (verb, obj, canonical, activity) in zip(records, specs):
        row = empty_procedure_row(record, analysis_status='ok')
        args = []
        if obj:
            args.append(argument_for_span(record, len(verb) + 1, len(record.original_text),
                occurrence_key='object', role='object', evidence_kind=EvidenceKind.DETERMINISTIC))
        interpretation = {'polarity': 'unknown', 'activity': activity,
                          'outcome': 'unknown', 'conditionality': 'unknown'}
        row['actions'].append(action_for_span(record, 0, len(record.original_text),
            occurrence_key='action', evidence_kind=EvidenceKind.DETERMINISTIC,
            canonical_id=canonical, arguments=args, interpretation=interpretation))
        rows.append(row)
    artifact = build_procedural_artifact(corpus, rows, producer_id='fixture',
        producer_revision='1', evidence_kind=EvidenceKind.DETERMINISTIC)
    return corpus, artifact


class GroupingTests(unittest.TestCase):
    def test_concepts_context_and_state(self):
        corpus, upstream = fixture([
            ('inspect', 'Valve', 'inspect', 'performed'),
            ('examine', 'valve', 'examine', 'performed'),
            ('inspect', 'pump', 'inspect', 'performed'),
            ('inspect', 'valve', 'inspect', 'planned'),
            ('inspect', '', 'inspect', 'performed'),
            ('inspect', 'valve', None, 'performed'),
        ])
        config = GroupingConfig((
            ActionConcepts('inspect', (('examination', 1),)),
            ActionConcepts('examine', (('examination', 2),)),
        ))
        original = copy.deepcopy(upstream)
        result = group_action_candidates(corpus, upstream, config)
        validate_action_groups(result, corpus, upstream, config)
        self.assertEqual(len(result['groups']), 1)
        self.assertEqual(len(result['groups'][0]['members']), 2)
        self.assertTrue(result['groups'][0]['all_pairs_linked'])
        self.assertEqual(result['links'][0]['similarity'], 1)
        self.assertEqual(len(result['singletons']), 2)
        self.assertEqual([e['reason'] for e in result['excluded']],
                         ['missing_required_role', 'missing_canonical_id'])
        self.assertEqual(upstream, original)
        self.assertEqual(result['result_sha256'], _json_digest({
            k: v for k, v in result.items() if k != 'result_sha256'}))

    def test_transitive_component_is_not_a_clique(self):
        corpus, upstream = fixture([(v, 'valve', v, 'unknown') for v in ('a', 'b', 'c')])
        config = GroupingConfig((
            ActionConcepts('a', (('x', 1),)),
            ActionConcepts('b', (('x', 1), ('y', 1))),
            ActionConcepts('c', (('y', 1),)),
        ), min_similarity=0.7)
        result = group_action_candidates(corpus, upstream, config)
        self.assertEqual(len(result['links']), 2)
        self.assertEqual(len(result['groups']), 1)
        self.assertFalse(result['groups'][0]['all_pairs_linked'])
        self.assertEqual(result['groups'][0]['link_count'], 2)

    def test_fallback_and_missing_profiles(self):
        corpus, upstream = fixture([('inspect', 'valve', 'inspect', 'unknown'),
                                    ('inspect', 'valve', 'inspect', 'unknown')])
        result = group_action_candidates(corpus, upstream, GroupingConfig())
        self.assertEqual(len(result['groups']), 1)
        self.assertEqual(result['links'][0]['shared_features'][0]['kind'], 'identity')
        result = group_action_candidates(corpus, upstream, GroupingConfig(identity_fallback=False))
        self.assertEqual([e['reason'] for e in result['excluded']], ['missing_concept_profile'] * 2)

    def test_threshold_and_weighted_cosine(self):
        corpus, upstream = fixture([('a', 'valve', 'a', 'unknown'), ('b', 'valve', 'b', 'unknown')])
        profiles = (ActionConcepts('a', (('x', 3), ('y', 4))),
                    ActionConcepts('b', (('x', 1),)))
        self.assertFalse(group_action_candidates(corpus, upstream, GroupingConfig(profiles))['links'])
        result = group_action_candidates(corpus, upstream, GroupingConfig(profiles, min_similarity=0.5))
        self.assertAlmostEqual(result['links'][0]['similarity'], 0.6)

    def test_validation_rejects_tampering_and_stale_source(self):
        corpus, upstream = fixture([('a', 'valve', 'a', 'unknown')] * 2)
        config = GroupingConfig()
        result = group_action_candidates(corpus, upstream, config)
        bad = copy.deepcopy(result)
        bad['links'][0]['similarity'] = 0.5
        with self.assertRaises(ContractError):
            validate_action_groups(bad, corpus, upstream, config)
        other, _ = fixture([('a', 'pump', 'a', 'unknown')] * 2)
        with self.assertRaises(ContractError):
            group_action_candidates(other, upstream, config)

    def test_configuration_validation(self):
        for weight in (0, -1, float('nan'), float('inf'), True):
            with self.assertRaises(ContractError):
                ActionConcepts('a', (('x', weight),))
        with self.assertRaises(ContractError):
            ActionConcepts('a', (('x', 1), ('x', 2)))
        with self.assertRaises(ContractError):
            GroupingConfig(min_similarity=0)
        with self.assertRaises(ContractError):
            GroupingConfig(min_similarity=1.1)
        with self.assertRaises(ContractError):
            GroupingConfig(matching_facets=('invalid',))
        with self.assertRaises(ContractError):
            GroupingConfig(matching_roles=('object', 'object'))

    def test_rejected_and_needs_review_are_excluded(self):
        corpus, upstream = fixture([('a', 'valve', 'a', 'unknown')] * 2)
        rows = copy.deepcopy(upstream['records'])
        rows[0]['actions'][0]['review_status'] = 'rejected'
        rows[1]['actions'][0]['review_status'] = 'needs_review'
        reviewed = build_procedural_artifact(corpus, rows, producer_id='review',
            producer_revision='1', evidence_kind=EvidenceKind.DETERMINISTIC)
        result = group_action_candidates(corpus, reviewed, GroupingConfig())
        self.assertFalse(result['groups'])
        self.assertEqual([e['reason'] for e in result['excluded']], ['action_requires_review'] * 2)

    def test_sparse_profiles_do_not_create_unrelated_links(self):
        specs = [('inspect', 'valve', f'concept-{i}', 'unknown') for i in range(1200)]
        corpus, upstream = fixture(specs)
        result = group_action_candidates(corpus, upstream, GroupingConfig())
        self.assertFalse(result['links'])
        self.assertEqual(len(result['singletons']), 1200)
