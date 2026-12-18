"""NLP-04C: local structural dependencies, failure modes and source revision."""
import copy
import unittest

from nlp_lab.contracts import (ContractError, NativeTextRef, ResultStatus,
                               _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.dependency_parsing import (BASIC_DEPENDENCIES, DEPENDENCY_CAPABILITY,
    LocalRuleDependencyParser, parse_dependency_corpus, validate_dependency_result)
from nlp_lab.linguistic_providers import (LinguisticProviderRegistry,
    analyze_linguistic_corpus, prepare_linguistic_request,
    validate_linguistic_result)


def corpus():
    return TextCorpus.create('deps', [
        TextRecord.from_text(NativeTextRef('local', 'r1', 'a'),
                             '🔬 Inspect the valve; close 3 valves.\nCheck pressure.'),
        TextRecord(NativeTextRef('local', 'r1', 'b'), ResultStatus.NULL),
        TextRecord.from_text(NativeTextRef('local', 'r1', 'c'), ''),
        TextRecord(NativeTextRef('local', 'r1', 'd'), ResultStatus.ABSENT),
        TextRecord.from_text(NativeTextRef('local', 'r1', 'e'), 'In box.'),
    ])


def update_checksum(result):
    result['result_sha256'] = _json_digest({k: v for k, v in result.items()
                                           if k != 'result_sha256'})
    return result


class DependencyTests(unittest.TestCase):
    def test_heuristic_tree_uses_original_unicode_spans(self):
        c = corpus()
        p = LocalRuleDependencyParser(lexicon={
            'valve': 'NOUN', 'valves': 'NOUN', 'pressure': 'NOUN',
        })
        result = parse_dependency_corpus(c, p)
        row = result['rows'][0]
        self.assertEqual(row['analysis_status'], 'ok')
        self.assertEqual([a['text'] for a in row['annotations']],
                         ['🔬', 'Inspect', 'the', 'valve', ';', 'close', '3',
                          'valves', '.', 'Check', 'pressure', '.'])
        self.assertEqual([a['label'] for a in row['annotations']][:8],
                         ['SYM', 'VERB', 'DET', 'NOUN', 'PUNCT', 'VERB', 'NUM', 'NOUN'])
        roots = [r for r in row['relations'] if r['label'] == 'root']
        self.assertEqual(len(roots), 2)
        self.assertTrue(all(r['target_id'] is None for r in roots))
        self.assertEqual(len(row['annotations']), len(row['relations']))
        edge_by_source = {edge['source_id']: edge for edge in row['relations']}
        self.assertEqual(edge_by_source['token-2']['label'], 'det')
        self.assertEqual(edge_by_source['token-2']['target_id'], 'token-3')
        self.assertEqual(edge_by_source['token-3']['label'], 'obj')
        self.assertEqual(edge_by_source['token-5']['label'], 'conj')
        self.assertEqual(edge_by_source['token-6']['label'], 'nummod')
        self.assertEqual(edge_by_source['token-7']['label'], 'obj')
        self.assertEqual(edge_by_source['token-7']['target_id'], 'token-5')
        for token in row['annotations']:
            self.assertEqual(c.records[0].original_text[token['start']:token['end']], token['text'])
            self.assertNotIn('score', token)
        for rel in row['relations']:
            self.assertIn(rel['label'], BASIC_DEPENDENCIES)
            self.assertNotIn('score', rel)
        self.assertEqual(validate_dependency_result(result, c, expected_provider=p.describe()), result)

    def test_missing_empty_and_short_source(self):
        rows = parse_dependency_corpus(corpus(), LocalRuleDependencyParser(lexicon={'box': 'NOUN'}))['rows']
        self.assertEqual([r['analysis_status'] for r in rows],
                         ['ok', 'not_processed', 'no_match', 'not_processed', 'ok'])
        self.assertIsNone(rows[1]['annotations'])
        self.assertIsNone(rows[3]['relations'])
        self.assertEqual(rows[2]['annotations'], [])
        self.assertEqual(rows[4]['relations'][0]['label'], 'case')
        self.assertEqual(rows[4]['relations'][1]['label'], 'root')

    def test_sentence_newline_option(self):
        c = TextCorpus.create('lines', [TextRecord.from_text(
            NativeTextRef('local', 'rev', 'a'), 'Open box\nClose lid')])
        p = LocalRuleDependencyParser(lexicon={'box': 'NOUN', 'lid': 'NOUN'})
        both = parse_dependency_corpus(c, p, settings={'sentence_newlines': True})
        self.assertEqual(len([r for r in both['rows'][0]['relations'] if r['label'] == 'root']), 2)
        together = parse_dependency_corpus(c, p, settings={'sentence_newlines': False})
        self.assertEqual(len([r for r in together['rows'][0]['relations'] if r['label'] == 'root']), 1)

    def test_no_sentence_index_gaps_when_punctuation_excluded(self):
        c = TextCorpus.create('punct', [TextRecord.from_text(
            NativeTextRef('local', 'rev', 'a'), '... Open box. Close lid.')])
        p = LocalRuleDependencyParser(lexicon={'box': 'NOUN', 'lid': 'NOUN'})
        r = parse_dependency_corpus(c, p, settings={'include_punctuation': False})
        self.assertEqual(sorted({a['attributes']['sentence_index']
                                 for a in r['rows'][0]['annotations']}), [0, 1])

    def test_unknown_words_are_not_falsely_resolved(self):
        c = TextCorpus.create('unknown', [TextRecord.from_text(
            NativeTextRef('local', 'rev', 'a'), 'Zirconium flubbergast')])
        r = parse_dependency_corpus(c, LocalRuleDependencyParser())
        row = r['rows'][0]
        self.assertEqual([t['label'] for t in row['annotations']], ['X', 'X'])
        self.assertEqual([edge['label'] for edge in row['relations']], ['root', 'dep'])
        self.assertEqual(row['relations'][0]['attributes']['rule'], 'fallback_root')

    def test_explicit_custom_vocabulary_and_pinned_model(self):
        c = TextCorpus.create('custom', [TextRecord.from_text(
            NativeTextRef('local', 'rev', 'a'), 'Calibrate sensor')])
        p = LocalRuleDependencyParser(lexicon={'sensor': 'NOUN'}, action_verbs=['calibrate'])
        altered = LocalRuleDependencyParser(lexicon={'sensor': 'VERB'}, action_verbs=['calibrate'])
        r = parse_dependency_corpus(c, p)
        self.assertEqual(r['rows'][0]['relations'][1]['label'], 'obj')
        self.assertNotEqual(p.describe().model_sha256, altered.describe().model_sha256)
        with self.assertRaises(ContractError):
            validate_dependency_result(r, c, expected_provider=altered.describe())
        reg = LinguisticProviderRegistry()
        reg.register(p)
        self.assertIs(reg.resolve(p.describe().provider_id, DEPENDENCY_CAPABILITY), p)
        with self.assertRaises(ContractError):
            reg.register(altered)

    def test_invalid_settings_and_unsupported_languages(self):
        p = LocalRuleDependencyParser()
        for settings in ({'sentence_newlines': 1}, {'include_punctuation': 'no'},
                         {'neural': 'yes'}, {'language': None, 'include_punctuation': 1}):
            with self.subTest(settings=settings), self.assertRaises(ContractError):
                parse_dependency_corpus(corpus(), p, settings=settings)
        result = parse_dependency_corpus(corpus(), p, settings={'language': 'fr'})
        self.assertEqual(result['rows'][0]['analysis_status'], 'unsupported')
        self.assertIn('language=en', result['rows'][0]['details'])

    def test_response_request_integrity_and_revision_binding(self):
        c, p = corpus(), LocalRuleDependencyParser()
        request = prepare_linguistic_request(c, DEPENDENCY_CAPABILITY)
        request['records'][0]['text'] = 'different'
        with self.assertRaises(ContractError):
            p.analyze(request)
        result = parse_dependency_corpus(c, p)
        self.assertEqual(result, parse_dependency_corpus(c, p))
        newer = TextCorpus.create('deps', [TextRecord.from_text(
            NativeTextRef('local', 'rev2', 'a'), 'Inspect valve')])
        with self.assertRaises(ContractError):
            validate_dependency_result(result, newer)
        self.assertEqual(validate_linguistic_result(result, c, expected_capability=DEPENDENCY_CAPABILITY), result)

    def test_structural_mutations_rejected_even_with_rehashed_artifact(self):
        c, p = corpus(), LocalRuleDependencyParser()
        valid = parse_dependency_corpus(c, p)
        for variant in ('wrong-tag', 'two-roots', 'missing-root', 'cycle', 'duplicate-head',
                        'bad-label', 'unknown-parent', 'cross-sentence', 'missing-edge',
                        'bad-index', 'gap-index', 'overlap', 'null-nonroot'):
            r = copy.deepcopy(valid)
            row = r['rows'][0]
            nodes, edges = row['annotations'], row['relations']
            if variant == 'wrong-tag':
                nodes[0]['label'] = 'FAKE'
            elif variant == 'two-roots':
                edges[0]['label'] = 'root'; edges[0]['target_id'] = None
            elif variant == 'missing-root':
                edges[1]['label'] = 'dep'; edges[1]['target_id'] = nodes[3]['id']
            elif variant == 'cycle':
                edges[1]['label'] = 'dep'; edges[1]['target_id'] = nodes[3]['id']
                edges[3]['target_id'] = nodes[1]['id']
            elif variant == 'duplicate-head':
                edges[0]['source_id'] = edges[1]['source_id']
            elif variant == 'bad-label':
                edges[0]['label'] = 'foobar'
            elif variant == 'unknown-parent':
                edges[0]['target_id'] = 'unknown'
            elif variant == 'cross-sentence':
                edges[3]['target_id'] = nodes[-1]['id']
            elif variant == 'missing-edge':
                edges.pop(0)
            elif variant == 'bad-index':
                nodes[0]['attributes']['sentence_index'] = -1
            elif variant == 'gap-index':
                nodes[-1]['attributes']['sentence_index'] = 3
            elif variant == 'overlap':
                nodes[1]['start'] = nodes[0]['start']
                nodes[1]['text'] = c.records[0].original_text[nodes[1]['start']:nodes[1]['end']]
            elif variant == 'null-nonroot':
                edges[0]['target_id'] = None
            update_checksum(r)
            with self.subTest(variant=variant), self.assertRaises(ContractError):
                validate_dependency_result(r, c)

    def test_missing_record_and_empty_corpus(self):
        empty = TextCorpus.create('empty', [])
        self.assertEqual(parse_dependency_corpus(empty, LocalRuleDependencyParser())['rows'], [])
        null = TextCorpus.create('null', [TextRecord(NativeTextRef('local', 'r', 'a'), ResultStatus.NULL)])
        self.assertEqual(parse_dependency_corpus(null, LocalRuleDependencyParser())['rows'][0]['analysis_status'], 'not_processed')

    def test_large_linear_input_no_arbitrary_ceiling_or_recursion(self):
        # 10k tokens and a single sentence stress-test both parsing and the
        # iterative cycle checker; specifically avoid O(n^2) neighbor scans.
        text = ' '.join(['inspect'] * 10017)
        c = TextCorpus.create('large', [TextRecord.from_text(NativeTextRef('local', 'r', 'x'), text)])
        r = parse_dependency_corpus(c, LocalRuleDependencyParser())
        self.assertEqual(len(r['rows'][0]['annotations']), 10017)
        self.assertEqual(len(r['rows'][0]['relations']), 10017)
        validate_dependency_result(r, c)


if __name__ == '__main__':
    unittest.main()
