"""NLP-07B: explicit-vocabulary, source-bound heuristic action candidates."""
import copy
import unittest

from nlp_lab.action_extraction import (ActionExtractionConfig, EXTRACTION_SCHEMA,
                                       extract_action_candidates, inspect_action_candidates)
from nlp_lab.contracts import (ContractError, MatrixTextBinding, NativeTextRef,
                               ResultStatus, TextCellRef, TextSelection, _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import validate_procedural_artifact


def corpus_with(text):
    return TextCorpus.create('local-procedure-test', [
        TextRecord.from_text(NativeTextRef('notes', 'revision-A', 'row-1'), text)])


class ActionExtractionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ActionExtractionConfig(('inspect', 'close', 'open', 'start', 'record', 'check', 'vérifier'))

    def extract(self, text, cfg=None):
        corpus = corpus_with(text)
        artifact = extract_action_candidates(corpus, self.cfg if cfg is None else cfg)
        validate_procedural_artifact(artifact, corpus)
        return corpus, artifact['records'][0], artifact

    def test_semicolon_newline_and_conjunction_actions(self):
        text = 'Inspect valve; close lid\nopen hatch and check pressure then record status'
        _, row, artifact = self.extract(text)
        self.assertEqual([a['text'] for a in row['actions']],
                         ['Inspect valve', 'close lid', 'open hatch', 'check pressure', 'record status'])
        self.assertEqual(row['analysis_status'], 'ok')
        self.assertFalse(row['relations'])
        self.assertTrue(all(all(v == 'unknown' for v in a['interpretation'].values())
                            for a in row['actions']))
        self.assertTrue(all(a['review_status'] == 'candidate' for a in row['actions']))
        self.assertEqual(artifact['method']['evidence_kind'], 'deterministic')

    def test_mixed_commas_with_quote_bracket_escape(self):
        text = r'open "v, close; Z" (A, start), inspect valve\, close, then close lid; record status'
        _, row, _ = self.extract(text)
        self.assertEqual([a['text'] for a in row['actions']],
                         [r'open "v, close; Z" (A, start)', r'inspect valve\, close',
                          'close lid', 'record status'])
        self.assertEqual(row['analysis_status'], 'ok')

    def test_verb_behind_comma_is_opt_in(self):
        text = 'inspect valve, close lid'
        cfg = ActionExtractionConfig(('inspect', 'close'), split_verb_commas=False)
        _, row, _ = self.extract(text, cfg)
        self.assertEqual([a['text'] for a in row['actions']], [text])

    def test_numbered_and_bullet_markers(self):
        text = '1. Inspect valve\n2) close lid\n• open hatch\n- check pressure'
        _, row, _ = self.extract(text)
        self.assertEqual([a['text'] for a in row['actions']],
                         ['Inspect valve', 'close lid', 'open hatch', 'check pressure'])
        for action in row['actions']:
            self.assertEqual(text[action['start']:action['end']], action['text'])

    def test_unrecognized_segment_kept_in_inspection(self):
        text = 'inspect valve; pressure reading 5; close lid'
        corpus, row, artifact = self.extract(text)
        self.assertEqual(len(row['actions']), 2)
        self.assertEqual(row['analysis_status'], 'ambiguous')
        inspect = inspect_action_candidates(corpus, self.cfg)
        self.assertEqual(inspect['schema'], EXTRACTION_SCHEMA)
        self.assertEqual(inspect['procedural_sha256'], artifact['result_sha256'])
        self.assertEqual([x['status'] for x in inspect['records'][0]['segments']],
                         ['candidate', 'unmatched', 'candidate'])
        self.assertEqual(inspect['records'][0]['segments'][1]['text'], 'pressure reading 5')
        self.assertEqual(inspect['result_sha256'], _json_digest({k:v for k,v in inspect.items()
                                                               if k != 'result_sha256'}))

    def test_no_verbs_is_no_match_not_fake_action(self):
        _, row, _ = self.extract('Unknown state; operator note')
        self.assertEqual(row['analysis_status'], 'no_match')
        self.assertEqual(row['actions'], [])

    def test_anywhere_match_explicitly_ambiguous(self):
        cfg = ActionExtractionConfig(('inspect',), match_policy='anywhere')
        corpus, row, _ = self.extract('if pressure rises inspect valve', cfg)
        self.assertEqual(row['analysis_status'], 'ambiguous')
        self.assertEqual(len(row['actions']), 1)
        trace = inspect_action_candidates(corpus, cfg)['records'][0]['segments'][0]
        self.assertTrue(trace['nonleading_match'])

    def test_apostrophe_contractions_not_unclosed_quotes(self):
        text = "don't inspect valve; close lid"
        corpus, row, _ = self.extract(text)
        self.assertEqual([a['text'] for a in row['actions']], ["don't inspect valve", 'close lid'])
        self.assertEqual(row['analysis_status'], 'ok')
        self.assertEqual(inspect_action_candidates(corpus, self.cfg)['records'][0]['diagnostics'], [])

    def test_quoted_diagnostics_and_strict_mode(self):
        text = 'inspect (valve; close lid'
        corpus, row, _ = self.extract(text)
        self.assertEqual(row['analysis_status'], 'ambiguous')
        self.assertIn('unclosed_bracket',
                      [d['kind'] for d in inspect_action_candidates(corpus, self.cfg)['records'][0]['diagnostics']])
        strict = ActionExtractionConfig(('inspect', 'close'), strict_context=True)
        with self.assertRaises(ContractError):
            extract_action_candidates(corpus, strict)

    def test_unicode_offsets_and_distinct_occurrences(self):
        text = '🔬 vérifier état; vérifier état'
        corpus, row, artifact = self.extract(text)
        # A preceding emoji is retained in the first source-bound candidate.
        self.assertEqual(len(row['actions']), 2)
        self.assertEqual(row['actions'][0]['text'], '🔬 vérifier état')
        self.assertEqual(row['actions'][1]['text'], 'vérifier état')
        self.assertEqual(row['actions'][1]['start'], text.index('vérifier', 3))
        for action in row['actions']:
            self.assertEqual(text[action['start']:action['end']], action['text'])
        self.assertEqual(artifact, extract_action_candidates(corpus, self.cfg))

    def test_null_empty_absent_whitespace_preserved(self):
        records = [TextRecord.from_text(NativeTextRef('n','r', '1'), ''),
                   TextRecord(NativeTextRef('n','r', '2'), ResultStatus.NULL),
                   TextRecord(NativeTextRef('n','r', '3'), ResultStatus.ABSENT),
                   TextRecord.from_text(NativeTextRef('n','r', '4'), '   ')]
        corpus = TextCorpus.create('multi', records)
        artifact = extract_action_candidates(corpus, self.cfg)
        self.assertEqual([r['analysis_status'] for r in artifact['records']],
                         ['empty', 'null', 'absent', 'no_match'])
        self.assertTrue(all(not r['actions'] for r in artifact['records']))
        self.assertEqual(len(inspect_action_candidates(corpus, self.cfg)['records']), 4)

    def test_matrix_selection_and_source_revision_pinned(self):
        binding = MatrixTextBinding('ML_Lab', 'original', 'rev1', 'a'*64, 'b'*64)
        selection = TextSelection(binding, ('col1',), ('row1', 'row2'))
        corpus = TextCorpus.create('matrix', [
            TextRecord.from_text(TextCellRef(binding, 'row1','col1'), 'inspect valve'),
            TextRecord(TextCellRef(binding, 'row2','col1'), ResultStatus.NULL),
        ], selection=selection)
        artifact = extract_action_candidates(corpus, self.cfg)
        self.assertEqual(len(artifact['records']), 2)
        self.assertEqual(len(artifact['records'][0]['actions']), 1)
        binding2 = MatrixTextBinding('ML_Lab', 'original', 'rev2', 'a'*64, 'b'*64)
        changed = TextCorpus.create('matrix', [
            TextRecord.from_text(TextCellRef(binding2, 'row1', 'col1'), 'inspect valve'),
            TextRecord.from_text(TextCellRef(binding2, 'row2', 'col1'), 'close lid'),
        ], selection=TextSelection(binding2, ('col1',), ('row1', 'row2')))
        with self.assertRaises(ContractError):
            validate_procedural_artifact(artifact, changed)

    def test_invalid_configs_rejected(self):
        bad = ((), ('INSPECT','inspect'), ('a b',), ('',), ('inspect', 0))
        for verbs in bad:
            with self.subTest(verbs=verbs), self.assertRaises(ContractError):
                ActionExtractionConfig(verbs)
        with self.assertRaises(ContractError): ActionExtractionConfig(['inspect'])
        with self.assertRaises(ContractError): ActionExtractionConfig(('inspect',), split_newlines=1)
        with self.assertRaises(ContractError): ActionExtractionConfig(('inspect',), match_policy='guess')
        with self.assertRaises(ContractError): extract_action_candidates('not a corpus', self.cfg)

    def test_repeatable_ids_and_non_destructive(self):
        text = 'inspect; inspect; inspect'
        corpus, row, artifact = self.extract(text)
        self.assertEqual(len(row['actions']), 3)
        self.assertEqual(len(set(a['id'] for a in row['actions'])), 3)
        self.assertEqual(artifact, extract_action_candidates(corpus, self.cfg))
        self.assertTrue(all(a['arguments'] == [] for a in row['actions']))
        self.assertFalse(row['relations'])
        tampered = copy.deepcopy(artifact)
        tampered['records'][0]['actions'][0]['text'] = 'forged'
        with self.assertRaises(ContractError): validate_procedural_artifact(tampered, corpus)
        self.assertEqual(corpus.records[0].original_text, text)

    def test_many_action_candidates_without_ceiling(self):
        corpus, row, _ = self.extract('inspect;' * 10002 + 'close')
        self.assertEqual(len(row['actions']), 10003)
        self.assertEqual(row['analysis_status'], 'ok')
        self.assertEqual(len({a['id'] for a in row['actions']}), 10003)


if __name__ == '__main__':
    unittest.main()
