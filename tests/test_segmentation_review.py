import unittest
from nlp_lab.segmentation_review import SpanCorrection, inspect_segments, review_segments
from nlp_lab.context_segmentation import ContextSegmentationConfig
from nlp_lab.contracts import NativeTextRef, ContractError, ResultStatus
from nlp_lab.corpus import TextRecord, TextCorpus

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.a = TextRecord.from_text(NativeTextRef('local','a','1'), 'open "A;B"; inspect café')
        self.b = TextRecord.from_text(NativeTextRef('local','a','2'), 'close valve')
        self.c = TextRecord(NativeTextRef('local','a','3'), ResultStatus.NULL)
        self.corpus = TextCorpus('review', (self.a,self.b,self.c))
    def test_page(self):
        p=inspect_segments(self.corpus, offset=1,limit=1)
        self.assertEqual((p['total'],len(p['records']),p['records'][0]['record_id']),(3,1,self.b.record_id))
    def test_accept_reject(self):
        r=review_segments(self.corpus,accept_record_ids=(self.a.record_id,),reject_record_ids=(self.b.record_id,))
        self.assertEqual(r['counts'],dict(pending=1,accepted=1,corrected=0,rejected=1))
        self.assertEqual(r['records'][1]['segments'],[])
    def test_correction(self):
        s=self.a.original_text
        r=review_segments(self.corpus,corrections=(SpanCorrection(self.a.record_id,((0,4),(5,len(s))), 'reviewed'),))
        self.assertEqual([x['text'] for x in r['records'][0]['segments']],[s[:4],s[5:]])
        self.assertEqual(r,review_segments(self.corpus,corrections=(SpanCorrection(self.a.record_id,((0,4),(5,len(s))), 'reviewed'),)))
    def test_empty_correction(self):
        r=review_segments(self.corpus,corrections=(SpanCorrection(self.c.record_id,()),))
        self.assertEqual(r['records'][2]['review_status'],'corrected')
    def test_missing_cannot_segment(self):
        with self.assertRaises(ContractError): review_segments(self.corpus,corrections=(SpanCorrection(self.c.record_id,((0,1),)),))
    def test_conflicts_and_unknown(self):
        with self.assertRaises(ContractError): review_segments(self.corpus,accept_record_ids=(self.a.record_id,),reject_record_ids=(self.a.record_id,))
        with self.assertRaises(ContractError): review_segments(self.corpus,accept_record_ids=('unknown',))
    def test_bad_spans(self):
        for spans in (((3,2),),((0,5),(4,7)),((-1,2),),((0,999),)):
            with self.subTest(spans=spans),self.assertRaises(ContractError):
                review_segments(self.corpus,corrections=(SpanCorrection(self.a.record_id,spans),))
    def test_invalid_page(self):
        with self.assertRaises(ContractError): inspect_segments(self.corpus,offset=-1)
        with self.assertRaises(ContractError): inspect_segments(self.corpus,limit=0)
    def test_large_review(self):
        corpus=TextCorpus('many',tuple(TextRecord.from_text(NativeTextRef('local','many',str(i)), 'a;b') for i in range(1001)))
        self.assertEqual(len(review_segments(corpus)['records']),1001)

if __name__=='__main__': unittest.main()
