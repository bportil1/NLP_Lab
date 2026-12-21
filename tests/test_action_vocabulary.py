"""Hierarchical action vocabulary topology, revisions and source rollups."""
import copy
import unittest

from nlp_lab.action_taxonomy import TaxonomyCategory, build_action_taxonomy
from nlp_lab.action_vocabulary import (
    VocabularyNode, build_action_vocabulary, validate_action_vocabulary,
    vocabulary_from_taxonomy, revise_action_vocabulary, compare_action_vocabularies,
    project_action_vocabulary, validate_vocabulary_projection, select_vocabulary_actions,
)
from nlp_lab.contracts import ContractError
from test_action_grouping import fixture


class VocabularyTests(unittest.TestCase):
    def test_diamond_rollup_counts_once(self):
        corpus, upstream = fixture([('inspect', 'valve', 'inspect', 'unknown'),
                                    ('move', 'valve', 'move', 'unknown')])
        vocab = build_action_vocabulary((
            VocabularyNode('root', 'Root'),
            VocabularyNode('left', 'Left', ('root',)),
            VocabularyNode('right', 'Right', ('root',)),
            VocabularyNode('leaf', 'Leaf', ('left', 'right'), ('inspect',)),
            VocabularyNode('other', 'Other', ('root',), ('move',)),
        ))
        validate_action_vocabulary(vocab)
        projection = project_action_vocabulary(corpus, upstream, vocab)
        validate_vocabulary_projection(projection, corpus, upstream, vocab)
        counts = {n['node_id']: n for n in projection['node_counts']}
        self.assertEqual(counts['root']['total'], 2)
        self.assertEqual(counts['root']['direct'], 0)
        self.assertEqual(projection['assignments'][0]['inherited_node_ids'], ['left', 'right', 'root'])
        self.assertEqual(len(select_vocabulary_actions(corpus, upstream, vocab, 'root')), 2)
        self.assertEqual(select_vocabulary_actions(corpus, upstream, vocab, 'root',
                                                  include_descendants=False), [])

    def test_direct_membership_also_ancestor(self):
        corpus, upstream = fixture([('inspect', 'valve', 'inspect', 'unknown')])
        vocab = build_action_vocabulary((VocabularyNode('root', 'Root', canonical_ids=('inspect',)),
            VocabularyNode('leaf', 'Leaf', ('root',), ('inspect',))))
        projection = project_action_vocabulary(corpus, upstream, vocab)
        self.assertEqual(projection['assignments'][0]['direct_node_ids'], ['leaf', 'root'])
        self.assertEqual(projection['assignments'][0]['inherited_node_ids'], [])
        self.assertEqual({n['node_id']: n['total'] for n in projection['node_counts']}['root'], 1)

    def test_cycles_missing_parents_and_duplicates(self):
        for nodes in [
            (VocabularyNode('a', 'A', ('b',)), VocabularyNode('b', 'B', ('a',))),
            (VocabularyNode('a', 'A', ('missing',)),),
            (VocabularyNode('a', 'A'), VocabularyNode('a', 'Other')),
        ]:
            with self.assertRaises(ContractError):
                build_action_vocabulary(nodes)
        with self.assertRaises(ContractError):
            VocabularyNode('a', 'A', ('a',))
        with self.assertRaises(ContractError):
            VocabularyNode('a', 'A', canonical_ids=('x', 'x'))

    def test_revision_and_diff(self):
        original = build_action_vocabulary((VocabularyNode('root', 'Root'),
            VocabularyNode('leaf', 'Leaf', ('root',), ('inspect',))))
        snapshot = copy.deepcopy(original)
        with self.assertRaises(ContractError):
            revise_action_vocabulary(original, remove=('root',))
        updated = revise_action_vocabulary(original, remove=('root',),
            upsert=(VocabularyNode('leaf', 'Renamed', canonical_ids=('inspect',)),))
        self.assertEqual(original, snapshot)
        self.assertEqual(updated['source']['parent_vocabulary_sha256'], original['result_sha256'])
        diff = compare_action_vocabularies(original, updated)
        self.assertEqual(diff['removed'], ['root'])
        self.assertEqual(diff['changed'][0]['node_id'], 'leaf')

    def test_flat_taxonomy_conversion_and_tampering(self):
        corpus, upstream = fixture([('inspect', 'valve', 'inspect', 'unknown')])
        categories = (TaxonomyCategory('work', 'Work', ('inspect',)),
                      TaxonomyCategory('review', 'Review', ('inspect',)))
        taxonomy = build_action_taxonomy(corpus, upstream, categories)
        vocab = vocabulary_from_taxonomy(corpus, upstream, taxonomy, (('review', 'work'),))
        self.assertEqual(vocab['source']['taxonomy_sha256'], taxonomy['result_sha256'])
        bad = copy.deepcopy(vocab)
        bad['nodes'][0]['label'] = 'Changed'
        with self.assertRaises(ContractError):
            validate_action_vocabulary(bad)
        with self.assertRaises(ContractError):
            vocabulary_from_taxonomy(corpus, upstream, taxonomy, (('review', 'missing'),))
        projection = project_action_vocabulary(corpus, upstream, vocab)
        projection['node_counts'][0]['total'] = 100
        with self.assertRaises(ContractError):
            validate_vocabulary_projection(projection, corpus, upstream, vocab)

    def test_deep_hierarchy_without_recursion(self):
        size = 2500
        nodes = tuple(VocabularyNode(str(i), str(i), (str(i-1),) if i else (),
                                     ('inspect',) if i == size - 1 else ())
                      for i in range(size))
        vocab = build_action_vocabulary(nodes)
        corpus, upstream = fixture([('inspect', 'valve', 'inspect', 'unknown')])
        projection = project_action_vocabulary(corpus, upstream, vocab)
        self.assertEqual(len(projection['assignments'][0]['inherited_node_ids']), size - 1)

    def test_missing_and_unknown_selection(self):
        corpus, upstream = fixture([('inspect', 'valve', None, 'unknown'),
                                    ('move', 'valve', 'move', 'unknown')])
        vocab = build_action_vocabulary((VocabularyNode('root', 'Root'),))
        projection = project_action_vocabulary(corpus, upstream, vocab)
        self.assertEqual([a['reason'] for a in projection['unassigned']],
                         ['missing_canonical_id', 'no_membership'])
        with self.assertRaises(ContractError):
            select_vocabulary_actions(corpus, upstream, vocab, 'missing')
