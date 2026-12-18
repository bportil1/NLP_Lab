"""NLP-02C deterministic original-span segmentation regression tests."""
import unittest
import re
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.segmentation import SegmentationConfig, segment_text, segment_corpus


class SegmentationTests(unittest.TestCase):
    def test_literal_is_not_regex(self):
        text='A.*B.*C'
        self.assertEqual([x['text'] for x in segment_text(text, SegmentationConfig(pattern='.*'))], ['A','B','C'])

    def test_regex_alternation(self):
        text='open; close | reset\nverify'
        config=SegmentationConfig(mode='regex',pattern=r'\s*[;|\n]\s*')
        self.assertEqual([x['text'] for x in segment_text(text,config)], ['open','close','reset','verify'])

    def test_delimiter_retention_and_spans(self):
        text='🔬; café;;'
        parts=segment_text(text,SegmentationConfig(pattern=';',keep_delimiters=True,include_empty=True))
        self.assertEqual([p['text'] for p in parts],['🔬',';',' café',';','',';',''])
        self.assertEqual([p['kind'] for p in parts].count('delimiter'),3)
        self.assertTrue(all(text[p['start']:p['end']]==p['text'] for p in parts))

    def test_trim_only_segments(self):
        parts=segment_text('  a  | b  ',SegmentationConfig(pattern='|',keep_delimiters=True,trim=True))
        self.assertEqual([p['text'] for p in parts],['a','|','b'])
        self.assertEqual(parts[0]['start'],2)

    def test_missing_empty_and_determinism(self):
        corpus=TextCorpus('seg',(
            TextRecord.from_text(NativeTextRef('local','rev1','a'),'a;b'),
            TextRecord(NativeTextRef('local','rev1','b'),ResultStatus.NULL),
            TextRecord.from_text(NativeTextRef('local','rev1','c'),'')))
        digest=corpus.corpus_sha256
        view=segment_corpus(corpus,SegmentationConfig(pattern=';'))
        self.assertEqual([len(r['segments']) for r in view['records']],[2,0,0])
        self.assertEqual([r['source_status'] for r in view['records']],['ok','null','empty'])
        self.assertEqual(view,segment_corpus(corpus,SegmentationConfig(pattern=';')))
        self.assertEqual(corpus.corpus_sha256,digest)

    def test_zero_width_and_invalid(self):
        for pattern in ('',):
            with self.assertRaises(ContractError): SegmentationConfig(pattern=pattern)
        for pattern in (r'\b',r'a*',r'(?=x)'):
            with self.assertRaises(ContractError): segment_text('x and a',SegmentationConfig(mode='regex',pattern=pattern))
        with self.assertRaises(ContractError): SegmentationConfig(mode='regex',pattern='(')
        with self.assertRaises(ContractError): SegmentationConfig(regex_flags=re.IGNORECASE)  # noqa

    def test_large_input_no_ceiling(self):
        text=('move; '*10002)+'stop'
        self.assertEqual(len(segment_text(text,SegmentationConfig(pattern=';'))),10003)

    def test_configuration_digests(self):
        corpus=TextCorpus('seg',(TextRecord.from_text(NativeTextRef('local','r','1'),'a;b'),))
        a=segment_corpus(corpus,SegmentationConfig(pattern=';'))
        b=segment_corpus(corpus,SegmentationConfig(pattern='|'))
        self.assertNotEqual(a['result_sha256'],b['result_sha256'])
