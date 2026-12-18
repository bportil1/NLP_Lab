"""NLP-04D: offline phrase candidates, containment, provenance and adversarial checks."""
import copy
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.linguistic_providers import LinguisticProviderRegistry
from nlp_lab.phrase_structures import (PHRASE_CAPABILITY, PHRASE_LABELS,
    LocalRulePhraseExtractor, extract_phrase_corpus, validate_phrase_result)


def example_corpus():
    return TextCorpus.create('phrase-fixtures', [
        TextRecord.from_text(NativeTextRef('local', 'revision-1', 'a'),
            '🔬 Inspect the valve; close the lid.\nIn the box, measure pressure.'),
        TextRecord(NativeTextRef('local', 'revision-1', 'b'), ResultStatus.NULL),
        TextRecord.from_text(NativeTextRef('local', 'revision-1', 'c'), ''),
        TextRecord(NativeTextRef('local', 'revision-1', 'd'), ResultStatus.ABSENT),
        TextRecord.from_text(NativeTextRef('local', 'revision-1', 'e'), 'Unknown flubbergast'),
    ])


def provider():
    return LocalRulePhraseExtractor(
        lexicon={'valve': 'NOUN', 'lid': 'NOUN', 'box': 'NOUN', 'pressure': 'NOUN'},
        action_verbs=['inspect', 'close', 'measure'])


def update_hash(value):
    value['result_sha256'] = _json_digest({key: v for key, v in value.items()
                                           if key != 'result_sha256'})
    return value


class PhraseTests(unittest.TestCase):
    def setUp(self):
        self.corpus = example_corpus()
        self.provider = provider()

    def test_source_spans_nested_phrases_and_dependency_edges(self):
        result = extract_phrase_corpus(self.corpus, self.provider)
        row = result['rows'][0]
        phrases = [a for a in row['annotations'] if a['label'] in PHRASE_LABELS]
        self.assertEqual([p['label'] for p in phrases],
                         ['S', 'VP', 'NP', 'VP', 'NP', 'S', 'PP', 'NP', 'VP', 'NP'])
        self.assertEqual([p['text'] for p in phrases], [
            '🔬 Inspect the valve; close the lid.', 'Inspect the valve', 'the valve',
            'close the lid', 'the lid', 'In the box, measure pressure.',
            'In the box', 'the box', 'measure pressure', 'pressure',
        ])
        for annotation in row['annotations']:
            self.assertEqual(annotation['text'],
                self.corpus.records[0].original_text[annotation['start']:annotation['end']])
            self.assertNotIn('score', annotation)
        edges = {(e['source_id'], e['target_id'], e['label']) for e in row['relations']}
        np = next(a for a in phrases if a['text'] == 'the box')
        pp = next(a for a in phrases if a['text'] == 'In the box')
        s = next(a for a in phrases if a['label'] == 'S' and a['attributes']['sentence_index'] == 1)
        self.assertIn((np['id'], pp['id'], 'member_of'), edges)
        self.assertIn((pp['id'], s['id'], 'member_of'), edges)
        self.assertTrue(any(e[2] == 'obj' for e in edges))
        self.assertEqual(validate_phrase_result(result, self.corpus,
                                                expected_provider=self.provider.describe()), result)

    def test_missing_empty_and_unknown_remain_distinct(self):
        rows = extract_phrase_corpus(self.corpus, self.provider)['rows']
        self.assertEqual([r['analysis_status'] for r in rows],
                         ['ok', 'not_processed', 'no_match', 'not_processed', 'ok'])
        for i in (1, 3):
            self.assertIsNone(rows[i]['annotations'])
            self.assertIsNone(rows[i]['relations'])
        self.assertEqual(rows[2]['annotations'], [])
        unknown_phrases = [a for a in rows[4]['annotations'] if a['label'] in PHRASE_LABELS]
        self.assertEqual([a['label'] for a in unknown_phrases], ['S'])
        unknown_tokens = [a for a in rows[4]['annotations'] if a['label'] == 'X']
        self.assertEqual(len(unknown_tokens), 2)

    def test_explicit_provider_registry_and_no_fallback(self):
        registry = LinguisticProviderRegistry()
        registry.register(self.provider)
        self.assertIs(registry.resolve(self.provider.describe().provider_id, PHRASE_CAPABILITY),
                      self.provider)
        with self.assertRaises(ContractError):
            registry.resolve('nonexistent', PHRASE_CAPABILITY)
        self.assertEqual(self.provider.describe().execution, 'local')

    def test_unsupported_language_and_settings_rejection(self):
        result = extract_phrase_corpus(self.corpus, self.provider, settings={'language': 'fr'})
        self.assertEqual([r['analysis_status'] for r in result['rows']],
                         ['unsupported', 'not_processed', 'unsupported', 'not_processed', 'unsupported'])
        validate_phrase_result(result, self.corpus)
        for bad in ({'unexpected': 1}, {'sentence_newlines': 1},
                    {'include_punctuation': 'yes'}, {'language': 42}):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                extract_phrase_corpus(self.corpus, self.provider, settings=bad)

    def test_newline_split_controls_sentence_phrases(self):
        text = 'Open the valve\nClose the lid'
        c = TextCorpus.create('newlines', [TextRecord.from_text(
            NativeTextRef('local', 'r', 'a'), text)])
        one = extract_phrase_corpus(c, self.provider, settings={'sentence_newlines': False})
        two = extract_phrase_corpus(c, self.provider, settings={'sentence_newlines': True})
        self.assertEqual(sum(a['label'] == 'S' for a in one['rows'][0]['annotations']), 1)
        self.assertEqual(sum(a['label'] == 'S' for a in two['rows'][0]['annotations']), 2)

    def test_phrase_membership_cannot_be_removed_even_if_rehashed(self):
        result = copy.deepcopy(extract_phrase_corpus(self.corpus, self.provider))
        row = result['rows'][0]
        row['relations'].remove(next(r for r in row['relations'] if r['label'] == 'member_of'))
        with self.assertRaisesRegex(ContractError, 'membership'):
            validate_phrase_result(update_hash(result), self.corpus)

    def test_crossing_spans_rejected_after_checksum_rewrite(self):
        result = copy.deepcopy(extract_phrase_corpus(self.corpus, self.provider))
        row = result['rows'][0]
        np = next(a for a in row['annotations'] if a['label'] == 'NP' and a['text'] == 'the valve')
        # Cross a VP and the next VP's start; still inside its S sentence.
        np['end'] = 26
        np['text'] = self.corpus.records[0].original_text[np['start']:np['end']]
        with self.assertRaisesRegex(ContractError, 'Crossing'):
            validate_phrase_result(update_hash(result), self.corpus)

    def test_invalid_head_and_duplicate_sentence_root(self):
        original = extract_phrase_corpus(self.corpus, self.provider)
        mutated = copy.deepcopy(original)
        np = next(a for a in mutated['rows'][0]['annotations'] if a['label'] == 'NP')
        np['attributes']['head_token_id'] = 'token-0'  # outside noun phrase
        with self.assertRaisesRegex(ContractError, 'head'):
            validate_phrase_result(update_hash(mutated), self.corpus)
        mutated = copy.deepcopy(original)
        np = next(a for a in mutated['rows'][0]['annotations'] if a['label'] == 'NP')
        np['label'] = 'S'
        with self.assertRaisesRegex(ContractError, 'exactly one S'):
            validate_phrase_result(update_hash(mutated), self.corpus)

    def test_invalid_token_dependency_cycle_rejected(self):
        mutated = copy.deepcopy(extract_phrase_corpus(self.corpus, self.provider))
        row = mutated['rows'][0]
        edges = [e for e in row['relations'] if e['label'] != 'member_of']
        # Force a two-token cycle without changing token IDs or source text.
        first = next(edge for edge in edges if edge['source_id'] == 'token-2')
        second = next(edge for edge in edges if edge['source_id'] == 'token-3')
        first['target_id'] = 'token-3'
        first['label'] = 'dep'
        second['target_id'] = 'token-2'
        second['label'] = 'dep'
        with self.assertRaisesRegex(ContractError, 'Cyclic'):
            validate_phrase_result(update_hash(mutated), self.corpus)

    def test_source_revision_and_provider_digest_pinned(self):
        result = extract_phrase_corpus(self.corpus, self.provider)
        other = TextCorpus.create('changed', list(self.corpus.records))
        with self.assertRaisesRegex(ContractError, 'revision'):
            validate_phrase_result(result, other)
        changed = LocalRulePhraseExtractor(lexicon={'valve': 'VERB'})
        with self.assertRaisesRegex(ContractError, 'revision'):
            validate_phrase_result(result, self.corpus, expected_provider=changed.describe())

    def test_no_punctuation_and_single_word_sentence(self):
        c = TextCorpus.create('shorts', [TextRecord.from_text(
            NativeTextRef('local', 'rev', 'a'), 'Valve')])
        p = LocalRulePhraseExtractor(lexicon={'valve': 'NOUN'})
        result = extract_phrase_corpus(c, p, settings={'include_punctuation': False})
        phrases = [a for a in result['rows'][0]['annotations'] if a['label'] in PHRASE_LABELS]
        self.assertEqual([p['label'] for p in phrases], ['S', 'NP'])
        self.assertEqual(phrases[0]['start'], phrases[1]['start'])
        self.assertEqual(phrases[0]['end'], phrases[1]['end'])
        validate_phrase_result(result, c)

    def test_long_many_actions_no_arbitrary_ceiling_or_recursion(self):
        # Long procedure includes many contiguous phrases, tested with same
        # local rules; no Python recursion for hierarchy or tree validation.
        text = ' '.join(['Open valve;'] * 10011)
        c = TextCorpus.create('stress', [TextRecord.from_text(
            NativeTextRef('local', 'rev', 'a'), text)])
        p = LocalRulePhraseExtractor(lexicon={'valve': 'NOUN'})
        result = extract_phrase_corpus(c, p)
        self.assertEqual(result['rows'][0]['analysis_status'], 'ok')
        self.assertGreater(len(result['rows'][0]['annotations']), 20000)
        validate_phrase_result(result, c)


if __name__ == '__main__':
    unittest.main()
