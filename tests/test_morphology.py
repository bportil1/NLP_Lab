import unittest
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextRecord, TextCorpus
from nlp_lab.morphology import MorphologyConfig, transform_tokens, transform_corpus

class MorphologyTests(unittest.TestCase):
    def test_default_lossless(self):
        t='Café running and valves'
        out=transform_tokens(t)
        self.assertEqual([x['derived'] for x in out],['Café','running','and','valves'])
        self.assertTrue(all(t[x['start']:x['end']]==x['text'] for x in out))
    def test_explicit_lemma(self):
        out=transform_tokens('MICE mice',MorphologyConfig(mode='dictionary',lemmas=(('mice','mouse'),)))
        self.assertEqual([x['derived'] for x in out],['mouse','mouse'])
    def test_english_suffix_is_heuristic(self):
        out=transform_tokens('valves parties running',MorphologyConfig(mode='english_suffix'))
        self.assertEqual([x['derived'] for x in out],['valve','party','runn'])
    def test_stopword_mark_and_exclude(self):
        c=MorphologyConfig(stop_words=('AND',))
        self.assertEqual([x['is_stop_word'] for x in transform_tokens('Go and stop',c)],[False,True,False])
        c=MorphologyConfig(stop_words=('AND',),stop_word_policy='exclude')
        self.assertEqual([x['text'] for x in transform_tokens('Go and stop',c)],['Go','stop'])
    def test_unicode_source_spans(self):
        t='🔬 e\u0301 café'
        self.assertTrue(all(t[x['start']:x['end']]==x['text'] for x in transform_tokens(t)))
    def test_invalid(self):
        for kw in ({'mode':'magic'},{'stop_word_policy':'delete'},{'lemmas':(('A','a'),('a','b'))},{'stop_words':('',)},{'casefold_lookup':1}):
            with self.assertRaises(ContractError): MorphologyConfig(**kw)
        with self.assertRaises(ContractError): transform_tokens(None)
    def test_corpus_null_empty_revision(self):
        corpus=TextCorpus('morph',(
            TextRecord.from_text(NativeTextRef('local','r1','1'),'Mice and valves'),
            TextRecord(NativeTextRef('local','r1','2'),ResultStatus.NULL),
            TextRecord.from_text(NativeTextRef('local','r1','3'),'')))
        before=corpus.corpus_sha256
        c=MorphologyConfig(mode='dictionary',lemmas=(('mice','mouse'),))
        out=transform_corpus(corpus,c)
        self.assertEqual([len(r['tokens']) for r in out['records']],[3,0,0])
        self.assertEqual([r['source_status'] for r in out['records']],['ok','null','empty'])
        self.assertEqual(corpus.corpus_sha256,before)
        self.assertEqual(out,transform_corpus(corpus,c))
    def test_large(self):
        self.assertEqual(len(transform_tokens('valves '*10001)),10001)
