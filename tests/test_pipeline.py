import unittest
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.pipeline import PipelineStep, PipelineConfig, run_pipeline
from nlp_lab.normalization import NormalizationConfig
from nlp_lab.tokenization import TokenizationConfig
from nlp_lab.segmentation import SegmentationConfig
from nlp_lab.morphology import MorphologyConfig


def corpus(values):
    records = []
    for i, value in enumerate(values):
        ref = NativeTextRef('fixture', 'revision-1', str(i))
        records.append(TextRecord(ref, value) if isinstance(value, ResultStatus) else TextRecord.from_text(ref, value))
    return TextCorpus('pipeline-fixture', tuple(records))


class PipelineTests(unittest.TestCase):
    def test_empty_pipeline_is_identity(self):
        c = corpus([' A ', '', ResultStatus.NULL])
        result = run_pipeline(c, PipelineConfig())
        self.assertEqual([r['derived_text'] for r in result['records']], [' A ', '', None])
        self.assertTrue(all(r['source_aligned'] for r in result['records']))

    def test_ordered_normalization_and_tokens(self):
        c = corpus(['  STRASSE; GO  '])
        p = PipelineConfig((PipelineStep('clean', 'normalize', NormalizationConfig(case='lower', strip_edges=True)),
                            PipelineStep('words', 'tokenize', TokenizationConfig())))
        result = run_pipeline(c, p)
        row = result['records'][0]
        self.assertEqual(row['derived_text'], 'strasse; go')
        self.assertFalse(row['source_aligned'])
        self.assertEqual(row['stages'][1]['offset_reference'], 'derived_text')
        self.assertEqual([t['text'] for t in row['stages'][1]['annotations']], ['strasse', 'go'])
        self.assertEqual(c.records[0].original_text, '  STRASSE; GO  ')

    def test_annotation_steps_do_not_change_text(self):
        c = corpus(['open; close'])
        p = PipelineConfig((PipelineStep('segments', 'segment', SegmentationConfig(pattern=';')),
                            PipelineStep('morph', 'morphology', MorphologyConfig())))
        row = run_pipeline(c, p)['records'][0]
        self.assertTrue(row['source_aligned'])
        self.assertEqual(row['derived_text'], 'open; close')
        self.assertEqual(len(row['stages'][0]['annotations']), 2)
        self.assertEqual(row['stages'][1]['annotations'][0]['text'], 'open')

    def test_missing_states_and_empty(self):
        c = corpus([ResultStatus.ABSENT, ResultStatus.NULL, '', ' '])
        p = PipelineConfig((PipelineStep('trim', 'normalize', NormalizationConfig(strip_edges=True)),))
        rows = run_pipeline(c, p)['records']
        self.assertEqual([r['source_status'] for r in rows], ['absent', 'null', 'empty', 'ok'])
        self.assertEqual([r['derived_text'] for r in rows], [None, None, '', ''])

    def test_deterministic_digests(self):
        c = corpus(['A'])
        p = PipelineConfig((PipelineStep('lower', 'normalize', NormalizationConfig(case='lower')),))
        self.assertEqual(run_pipeline(c, p), run_pipeline(c, p))
        self.assertNotEqual(run_pipeline(c, p)['result_sha256'], run_pipeline(c, PipelineConfig())['result_sha256'])

    def test_invalid_configuration_and_duplicates(self):
        with self.assertRaises(ContractError):
            PipelineStep('bad', 'tokenize', NormalizationConfig())
        with self.assertRaises(ContractError):
            PipelineStep('', 'normalize', NormalizationConfig())
        with self.assertRaises(ContractError):
            PipelineConfig((PipelineStep('a', 'normalize', NormalizationConfig()), PipelineStep('a', 'tokenize', TokenizationConfig())))
        with self.assertRaises(ContractError):
            run_pipeline(None, PipelineConfig())

    def test_unicode_and_literal_export_tokens(self):
        c = corpus(['é 🧪; \\N; \\E'])
        p = PipelineConfig((PipelineStep('split', 'segment', SegmentationConfig(pattern=';')),))
        row = run_pipeline(c, p)['records'][0]
        self.assertEqual(row['stages'][0]['annotations'][0]['text'], 'é 🧪')
        self.assertIn('\\N', row['derived_text'])

    def test_large_corpus_no_count_ceiling(self):
        c = corpus(['x'] * 10001)
        self.assertEqual(len(run_pipeline(c, PipelineConfig())['records']), 10001)


if __name__ == '__main__':
    unittest.main()
