"""NLP-07H: explicit taxonomies and evidence-bound discovery proposals."""
import copy
import unittest

from nlp_lab.action_grouping import ActionConcepts, GroupingConfig, group_action_candidates
from nlp_lab.action_taxonomy import (
    TaxonomyCategory, DiscoveryConfig, TaxonomyApproval, build_action_taxonomy,
    validate_action_taxonomy, discover_action_taxonomies, validate_taxonomy_discovery,
    promote_taxonomy_candidates,
)
from nlp_lab.contracts import ContractError, EvidenceKind, _json_digest
from nlp_lab.procedures import action_for_span, build_procedural_artifact
from test_action_grouping import fixture


def grouped(specs, profiles):
    corpus, upstream = fixture(specs)
    config = GroupingConfig(profiles)
    groups = group_action_candidates(corpus, upstream, config)
    return corpus, upstream, config, groups


class TaxonomyTests(unittest.TestCase):
    def test_manual_multilabel_and_unused(self):
        corpus, upstream = fixture([('inspect', 'valve', 'inspect', 'unknown'),
                                    ('move', 'valve', 'move', 'unknown'),
                                    ('check', 'valve', None, 'unknown')])
        categories = (TaxonomyCategory('quality', 'Quality', ('inspect', 'check')),
                      TaxonomyCategory('maintenance', 'Maintenance', ('inspect', 'move')))
        result = build_action_taxonomy(corpus, upstream, categories)
        validate_action_taxonomy(result, corpus, upstream, categories)
        self.assertEqual(result['assignments'][0]['category_ids'], ['maintenance', 'quality'])
        self.assertEqual(result['unassigned'][0]['reason'], 'missing_canonical_id')
        self.assertEqual(result['unused_canonical_ids'], ['check'])
        bad = copy.deepcopy(result)
        bad['assignments'][0]['category_ids'] = []
        with self.assertRaises(ContractError):
            validate_action_taxonomy(bad, corpus, upstream, categories)

    def test_discovery_counts_distinct_records_and_requires_approval(self):
        specs = [(v, 'valve', v, 'unknown') for v in ('inspect', 'examine', 'inspect', 'examine')]
        profiles = tuple(ActionConcepts(v, (('examination', 1),)) for v in ('inspect', 'examine'))
        corpus, upstream, grouping, groups = grouped(specs, profiles)
        config = DiscoveryConfig()
        discovery = discover_action_taxonomies(corpus, upstream, groups, grouping, config)
        validate_taxonomy_discovery(discovery, corpus, upstream, groups, grouping, config)
        self.assertEqual(len(discovery['candidates']), 1)
        candidate = discovery['candidates'][0]
        self.assertIsNone(candidate['label'])
        self.assertEqual(candidate['canonical_ids'], ['examine', 'inspect'])
        self.assertEqual(len(candidate['record_ids_by_term']['inspect']), 2)
        approval = TaxonomyApproval(candidate['candidate_id'], 'examination', 'Examination')
        promotion = promote_taxonomy_candidates(corpus, upstream, groups, grouping, config,
                                              discovery, (approval,))
        self.assertEqual(promotion['discovery_sha256'], discovery['result_sha256'])
        self.assertEqual(len(promotion['taxonomy']['assignments']), 4)
        self.assertEqual(promotion['result_sha256'], _json_digest({
            k: v for k, v in promotion.items() if k != 'result_sha256'}))
        with self.assertRaises(ContractError):
            promote_taxonomy_candidates(corpus, upstream, groups, grouping, config,
                discovery, (TaxonomyApproval('missing', 'id', 'Label'),))

    def test_insufficient_support_and_indirect_groups(self):
        profiles = (ActionConcepts('a', (('x', 1),)),
                    ActionConcepts('b', (('x', 1), ('y', 1))),
                    ActionConcepts('c', (('y', 1),)))
        corpus, upstream = fixture([(v, 'valve', v, 'unknown') for v in ('a', 'b', 'c')])
        grouping = GroupingConfig(profiles, min_similarity=0.7)
        groups = group_action_candidates(corpus, upstream, grouping)
        strict = discover_action_taxonomies(corpus, upstream, groups, grouping, DiscoveryConfig())
        self.assertEqual(strict['skipped_groups'][0]['reason'], 'indirect_links')
        relaxed = discover_action_taxonomies(corpus, upstream, groups, grouping,
                                             DiscoveryConfig(require_all_pairs=False))
        self.assertFalse(relaxed['candidates'])
        self.assertEqual(relaxed['insufficient_support'][0]['reason'], 'insufficient_record_support')

    def test_repeated_mentions_in_one_record_do_not_inflate_support(self):
        corpus, upstream = fixture([(v, 'valve', v, 'unknown') for v in ('a', 'b')])
        rows = copy.deepcopy(upstream['records'])
        for record, row in zip(corpus.records, rows):
            action = row['actions'][0]
            row['actions'].append(action_for_span(record, 0, len(record.original_text),
                occurrence_key='second', evidence_kind=EvidenceKind.DETERMINISTIC,
                canonical_id=action['canonical_id'], arguments=action['arguments']))
            # Argument IDs are globally unique, so the second mention has no
            # duplicate object argument and the comparison uses verb-only gates.
        for row in rows:
            row['actions'][1]['arguments'] = []
        repeated = build_procedural_artifact(corpus, rows, producer_id='fixture',
            producer_revision='2', evidence_kind=EvidenceKind.DETERMINISTIC)
        grouping = GroupingConfig((ActionConcepts('a', (('x', 1),)),
                                   ActionConcepts('b', (('x', 1),))), matching_roles=())
        groups = group_action_candidates(corpus, repeated, grouping)
        discovery = discover_action_taxonomies(corpus, repeated, groups, grouping, DiscoveryConfig())
        self.assertFalse(discovery['candidates'])
        self.assertEqual(discovery['insufficient_support'][0]['reason'], 'insufficient_record_support')

    def test_discovery_rejects_tampering_and_duplicate_approvals(self):
        corpus, upstream, grouping, groups = grouped(
            [(v, 'valve', v, 'unknown') for v in ('a', 'b')],
            (ActionConcepts('a', (('x', 1),)), ActionConcepts('b', (('x', 1),))))
        config = DiscoveryConfig(min_records_per_term=1)
        discovery = discover_action_taxonomies(corpus, upstream, groups, grouping, config)
        bad = copy.deepcopy(discovery)
        bad['candidates'][0]['label'] = 'invented'
        with self.assertRaises(ContractError):
            validate_taxonomy_discovery(bad, corpus, upstream, groups, grouping, config)
        approval = TaxonomyApproval(discovery['candidates'][0]['candidate_id'], 'id', 'Label')
        with self.assertRaises(ContractError):
            promote_taxonomy_candidates(corpus, upstream, groups, grouping, config,
                                        discovery, (approval, approval))

    def test_config_validation(self):
        with self.assertRaises(ContractError):
            TaxonomyCategory('id', 'Label', ('a', 'a'))
        with self.assertRaises(ContractError):
            DiscoveryConfig(min_terms=1)
        with self.assertRaises(ContractError):
            DiscoveryConfig(min_records_per_term=True)
        corpus, upstream = fixture([('a', 'valve', 'a', 'unknown')])
        with self.assertRaises(ContractError):
            build_action_taxonomy(corpus, upstream, (
                TaxonomyCategory('id', 'One', ('a',)), TaxonomyCategory('id', 'Two', ('b',))))
