import unittest
from nlp_lab.context_segmentation import ContextSegmentationConfig, segment_irregular_text, segment_irregular_corpus
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord

class ContextTests(unittest.TestCase):
    def test_quoted_delimiters(self):
        s='open "valve; A"; inspect'
        self.assertEqual([x['text'] for x in segment_irregular_text(s)['segments']], ['open "valve; A"','inspect'])
    def test_brackets_and_nested(self):
        s='open (valve [A;B]); inspect {mode; 1}\nclose'
        self.assertEqual(len(segment_irregular_text(s)['segments']),3)
    def test_escaped_separator(self):
        self.assertEqual(len(segment_irregular_text(r'open\; valve; close')['segments']),2)
    def test_conjunction_opt_in(self):
        s='open valve and inspect lens then close valve'
        cfg=ContextSegmentationConfig(action_verbs=('inspect','close'),split_conjunctions=True)
        self.assertEqual([x['text'] for x in segment_irregular_text(s,cfg)['segments']],['open valve','inspect lens','close valve'])
        self.assertEqual(len(segment_irregular_text(s)['segments']),1)
    def test_unicode_offsets(self):
        s='🔬 calibrate "café; A"; vérifier état'
        for x in segment_irregular_text(s)['segments']:
            self.assertEqual(s[x['start']:x['end']],x['text'])
    def test_unbalanced_diagnostics(self):
        self.assertEqual(segment_irregular_text('open (valve; close')['diagnostics'][0]['kind'],'unclosed_bracket')
        with self.assertRaises(ContractError): segment_irregular_text('open (valve; close',ContextSegmentationConfig(strict_context=True))
    def test_corpus_null_and_determinism(self):
        c=TextCorpus('test',(TextRecord.from_text(NativeTextRef('local','a','1'),'open; close'),TextRecord(NativeTextRef('local','a','2'),ResultStatus.NULL)))
        result=segment_irregular_corpus(c)
        self.assertEqual([len(x['segments']) for x in result['records']],[2,0])
        self.assertEqual(result,segment_irregular_corpus(c))
    def test_invalid_configuration(self):
        with self.assertRaises(ContractError): ContextSegmentationConfig(action_verbs=['open'])
        with self.assertRaises(ContractError): ContextSegmentationConfig(trim=1)
    def test_many_segments(self):
        self.assertEqual(len(segment_irregular_text('open;'*10001+'close')['segments']),10002)
    def test_doubled_quotes(self):
        self.assertEqual(len(segment_irregular_text('open "A"";B"; close')['segments']),2)

if __name__=='__main__': unittest.main()
