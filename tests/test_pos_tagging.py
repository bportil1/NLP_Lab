"""NLP-04B: real (but deliberately conservative) offline POS provider tests."""
import copy
import unittest

from nlp_lab.contracts import (ContractError, NativeTextRef, ResultStatus,
                               _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.linguistic_providers import (LinguisticProviderRegistry,
    prepare_linguistic_request, validate_linguistic_result)
from nlp_lab.pos_tagging import (LocalRulePOSTagger, POS_CAPABILITY, UPOS_TAGS,
                                 tag_pos_corpus, validate_pos_result)


def corpus():
    return TextCorpus.create('pos-fixture', [
        TextRecord.from_text(NativeTextRef('local', 'r1', 'a'), '🔬 Inspect the valve; close 3 valves.'),
        TextRecord(NativeTextRef('local', 'r1', 'b'), ResultStatus.NULL),
        TextRecord.from_text(NativeTextRef('local', 'r1', 'c'), ''),
        TextRecord(NativeTextRef('local', 'r1', 'd'), ResultStatus.ABSENT),
        TextRecord.from_text(NativeTextRef('local', 'r1', 'e'), 'Run naïve-tests!'),
    ])


class POSProviderTests(unittest.TestCase):
    def test_real_tokens_and_exact_unicode_spans(self):
        c = corpus()
        p = LocalRulePOSTagger(lexicon={'valve': 'NOUN', 'valves': 'NOUN'})
        result = tag_pos_corpus(c, p, settings={'language': 'en'})
        tokens = result['rows'][0]['annotations']
        self.assertEqual([t['text'] for t in tokens],
                         ['🔬', 'Inspect', 'the', 'valve', ';', 'close', '3', 'valves', '.'])
        self.assertEqual([t['label'] for t in tokens],
                         ['SYM', 'VERB', 'DET', 'NOUN', 'PUNCT', 'VERB', 'NUM', 'NOUN', 'PUNCT'])
        self.assertEqual(tokens[1]['start'], 2)
        for token in tokens:
            self.assertEqual(c.records[0].original_text[token['start']:token['end']], token['text'])
            self.assertIn(token['label'], UPOS_TAGS)
            self.assertNotIn('score', token)  # No manufactured confidence scores.
        self.assertIs(result, validate_pos_result(result, c, expected_provider=p.describe()))

    def test_observed_empty_and_missing_not_collapsed(self):
        result = tag_pos_corpus(corpus(), LocalRulePOSTagger())
        self.assertEqual([r['analysis_status'] for r in result['rows']],
                         ['ok', 'not_processed', 'no_match', 'not_processed', 'ok'])
        self.assertIsNone(result['rows'][1]['annotations'])
        self.assertEqual(result['rows'][2]['annotations'], [])
        self.assertEqual(result['rows'][3]['source_status'], 'absent')

    def test_unknown_words_are_explicitly_unresolved(self):
        c = TextCorpus.create('unknowns', [
            TextRecord.from_text(NativeTextRef('local', 'rev', 'x'), 'Zirconium flubbergast'),
        ])
        tags = tag_pos_corpus(c, LocalRulePOSTagger())['rows'][0]['annotations']
        self.assertEqual([t['label'] for t in tags], ['X', 'X'])
        self.assertTrue(all(t['attributes']['rule'] == 'unresolved' for t in tags))

    def test_custom_lexicon_overrides_builtin_and_is_copied(self):
        cfg = {'OPEN': 'ADJ', 'valve': 'NOUN'}
        p = LocalRulePOSTagger(lexicon=cfg, action_verbs=['calibrate'])
        digest = p.describe().model_sha256
        cfg['valve'] = 'VERB'  # Must not mutate fitted provider definition.
        c = TextCorpus.create('tags', [TextRecord.from_text(
            NativeTextRef('local', 'r1', 'x'), 'Open valve and calibrate')])
        tags = tag_pos_corpus(c, p)['rows'][0]['annotations']
        self.assertEqual([t['label'] for t in tags], ['ADJ', 'NOUN', 'CCONJ', 'VERB'])
        self.assertEqual(digest, p.describe().model_sha256)

    def test_punctuation_can_be_excluded_explicitly(self):
        c = corpus()
        p = LocalRulePOSTagger()
        result = tag_pos_corpus(c, p, settings={'include_punctuation': False})
        self.assertEqual([t['text'] for t in result['rows'][0]['annotations']],
                         ['Inspect', 'the', 'valve', 'close', '3', 'valves'])
        validate_pos_result(result, c)

    def test_unicode_combining_and_apostrophe_spans(self):
        c = TextCorpus.create('unicode', [TextRecord.from_text(
            NativeTextRef('local', 'r', 'x'), "Open café and inspect don't")])
        result = tag_pos_corpus(c, LocalRulePOSTagger())
        self.assertEqual([t['text'] for t in result['rows'][0]['annotations']],
                         ['Open', 'café', 'and', 'inspect', "don't"])
        self.assertEqual([t['label'] for t in result['rows'][0]['annotations']],
                         ['VERB', 'X', 'CCONJ', 'VERB', 'X'])

    def test_unsupported_language_no_silent_english_fallback(self):
        c = corpus()
        p = LocalRulePOSTagger()
        result = tag_pos_corpus(c, p, settings={'language': 'fr'})
        self.assertEqual(result['rows'][0]['analysis_status'], 'unsupported')
        self.assertEqual(result['rows'][0]['annotations'], [])
        self.assertIn('language=en', result['rows'][0]['details'])
        validate_pos_result(result, c)

    def test_invalid_configuration_fails_closed(self):
        for data in ({'hello world': 'NOUN'}, {'x': 'INVALID'}, {'x': 1},
                     {'Valve': 'NOUN', 'valve': 'NOUN'}):
            with self.subTest(data=data), self.assertRaises(ContractError):
                LocalRulePOSTagger(lexicon=data)
        for actions in ('open', ['open', 'OPEN'], ['two words']):
            with self.subTest(actions=actions), self.assertRaises(ContractError):
                LocalRulePOSTagger(action_verbs=actions)
        p = LocalRulePOSTagger()
        for settings in ({'include_punctuation': 1}, {'neural': True}, {'language': None, 'include_punctuation': 'yes'}):
            with self.subTest(settings=settings), self.assertRaises(ContractError):
                tag_pos_corpus(corpus(), p, settings=settings)

    def test_registry_descriptor_and_no_implicit_provider_substitution(self):
        registry = LinguisticProviderRegistry()
        p = LocalRulePOSTagger()
        registry.register(p)
        self.assertIs(registry.resolve(p.describe().provider_id, POS_CAPABILITY), p)
        with self.assertRaises(ContractError):
            registry.register(LocalRulePOSTagger(lexicon={'valve': 'NOUN'}))
        p._lexicon['valve'] = 'NOUN'
        with self.assertRaises(ContractError):
            registry.resolve(p.describe().provider_id, POS_CAPABILITY)

    def test_source_revision_rejected_and_stable_digest(self):
        c, p = corpus(), LocalRulePOSTagger()
        r1 = tag_pos_corpus(c, p)
        self.assertEqual(r1, tag_pos_corpus(c, p))
        newer = TextCorpus.create('pos-fixture', [
            TextRecord.from_text(NativeTextRef('local', 'r2', 'a'), 'Inspect the valve'),
        ])
        with self.assertRaises(ContractError):
            validate_pos_result(r1, newer)

    def test_pos_specific_validator_rejects_overlap_and_invalid_upos(self):
        c, p = corpus(), LocalRulePOSTagger()
        artifact = tag_pos_corpus(c, p)
        for change in ('badlabel', 'overlap', 'relation'):
            with self.subTest(change=change):
                tampered = copy.deepcopy(artifact)
                tags = tampered['rows'][0]['annotations']
                if change == 'badlabel':
                    tags[0]['label'] = 'NONSENSE'
                elif change == 'overlap':
                    tags[1]['start'] = tags[0]['start']
                    tags[1]['text'] = c.records[0].original_text[tags[1]['start']:tags[1]['end']]
                else:
                    tampered['rows'][0]['relations'] = [
                        {'source_id': tags[0]['id'], 'target_id': tags[1]['id'], 'label': 'dependent'}]
                tampered['result_sha256'] = _json_digest({k: v for k,v in tampered.items() if k != 'result_sha256'})
                with self.assertRaises(ContractError):
                    validate_pos_result(tampered, c)

    def test_rejects_tampered_raw_request(self):
        c, p = corpus(), LocalRulePOSTagger()
        request = prepare_linguistic_request(c, POS_CAPABILITY)
        request['records'][0]['text'] = 'replaced'
        with self.assertRaises(ContractError):
            p.analyze(request)

    def test_large_inputs_without_arbitrary_token_limit(self):
        text = ' '.join(['inspect'] * 10023)
        c = TextCorpus.create('many', [TextRecord.from_text(
            NativeTextRef('local', 'rev', 'many'), text)])
        r = tag_pos_corpus(c, LocalRulePOSTagger(), settings={'include_punctuation': False})
        self.assertEqual(len(r['rows'][0]['annotations']), 10023)
        self.assertEqual(r['rows'][0]['annotations'][-1]['label'], 'VERB')
        validate_pos_result(r, c)


if __name__ == '__main__':
    unittest.main()
