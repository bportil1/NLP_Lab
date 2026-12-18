import unittest
from nlp_lab.terminology import TermEntry, TerminologyConfig, annotate_terms, annotate_corpus
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord

class TerminologyTests(unittest.TestCase):
    def test_default_no_annotations(self):
        self.assertEqual(annotate_terms('open valve'),[])
    def test_abbreviation_expansion_is_annotation(self):
        t='Check PSU and PSU.'
        cfg=TerminologyConfig((TermEntry('PSU','power supply unit','abbreviation','hardware'),))
        a=annotate_terms(t,cfg)
        self.assertEqual([x['canonical'] for x in a],['power supply unit']*2)
        self.assertEqual([t[x['start']:x['end']] for x in a],['PSU','PSU'])
        self.assertEqual(t,'Check PSU and PSU.')
    def test_longest_first(self):
        c=TerminologyConfig((TermEntry('power','power'),TermEntry('power supply','PSU')))
        self.assertEqual([(x['text'],x['canonical']) for x in annotate_terms('power supply power',c)], [('power supply','PSU'),('power','power')])
    def test_word_boundary(self):
        c=TerminologyConfig((TermEntry('valve','component'),))
        self.assertEqual([x['text'] for x in annotate_terms('valves valve',c)],['valve'])
    def test_case_and_whitespace(self):
        c=TerminologyConfig((TermEntry('shut off','close'),))
        self.assertEqual([x['text'] for x in annotate_terms('SHUT\noff',c)],['SHUT\noff'])
        c=TerminologyConfig((TermEntry('PSU','power'),),case_sensitive=True)
        self.assertEqual([x['text'] for x in annotate_terms('psu PSU',c)],['PSU'])
    def test_invalid(self):
        for kw in ({'entries':(TermEntry('A','a'),TermEntry('a','b'))}, {'entries':[TermEntry('a','a')]}, {'whole_word':1}):
            with self.assertRaises(ContractError):TerminologyConfig(**kw)
        for args in (('','x'),('x',' '),('x','y','other')):
            with self.assertRaises(ContractError):TermEntry(*args)
    def test_null_empty_and_provenance(self):
        c=TextCorpus('terms',(TextRecord.from_text(NativeTextRef('local','r1','1'),'PSU'),
              TextRecord(NativeTextRef('local','r1','2'),ResultStatus.NULL),
              TextRecord.from_text(NativeTextRef('local','r1','3'),'')))
        before=c.corpus_sha256
        cfg=TerminologyConfig((TermEntry('PSU','power supply unit','abbreviation'),))
        a=annotate_corpus(c,cfg)
        self.assertEqual([len(x['annotations']) for x in a['records']],[1,0,0])
        self.assertEqual([x['source_status'] for x in a['records']],['ok','null','empty'])
        self.assertEqual(before,c.corpus_sha256)
        self.assertEqual(a,annotate_corpus(c,cfg))
    def test_large_no_ceiling(self):
        c=TerminologyConfig((TermEntry('PSU','power'),))
        self.assertEqual(len(annotate_terms('PSU '*10001,c)),10001)
    def test_unicode_exact_spans(self):
        t='🔬 café Café'
        c=TerminologyConfig((TermEntry('café','coffee'),))
        a=annotate_terms(t,c)
        self.assertEqual([t[x['start']:x['end']] for x in a],['café','Café'])
