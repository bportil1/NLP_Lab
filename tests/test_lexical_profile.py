import unittest
from nlp_lab.lexical_profile import LexicalProfileConfig, profile_lexical_corpus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.contracts import NativeTextRef, ResultStatus, ContractError


def corpus(*texts):
    records=[]
    for i, text in enumerate(texts):
        ref=NativeTextRef(source_id='lexical-test', revision='rev-1', unit_id=str(i))
        records.append(TextRecord(ref, ResultStatus.NULL, None) if text is None else TextRecord.from_text(ref,text))
    return TextCorpus.create('lexical-test',records)


class LexicalTests(unittest.TestCase):
    def test_coverage(self):
        result=profile_lexical_corpus(corpus('A a beta', '', None, '  '))
        self.assertEqual(result['summary']['status_counts']['null'],1)
        self.assertEqual(result['summary']['status_counts']['empty'],1)
        self.assertEqual(result['summary']['whitespace_only_record_count'],1)
        self.assertEqual(result['summary']['token_count'],3)
        self.assertEqual(result['summary']['unique_token_count'],2)
        self.assertEqual(result['summary']['hapax_type_count'],1)
        self.assertIsNone(result['records'][2]['metrics'])
    def test_casefold(self):
        c=corpus('Foo foo')
        self.assertEqual(profile_lexical_corpus(c)['summary']['unique_token_count'],1)
        self.assertEqual(profile_lexical_corpus(c,LexicalProfileConfig(casefold=False))['summary']['unique_token_count'],2)
    def test_unicode_and_determinism(self):
        c=corpus('naïve 東京 😀\r\nnext')
        a=profile_lexical_corpus(c)
        self.assertEqual(a,profile_lexical_corpus(c))
        self.assertEqual(a['summary']['line_break_count'],1)
        self.assertGreater(a['summary']['utf8_byte_count'],a['summary']['codepoint_count'])
    def test_invalid(self):
        with self.assertRaises(ContractError): LexicalProfileConfig(casefold=1)
        with self.assertRaises(ContractError): profile_lexical_corpus(None)
    def test_original_preserved(self):
        c=corpus('HELLO hello')
        before=c.corpus_sha256
        profile_lexical_corpus(c)
        self.assertEqual(c.corpus_sha256,before)
        self.assertEqual(c.records[0].original_text,'HELLO hello')
    def test_empty_corpus(self):
        result=profile_lexical_corpus(corpus())
        self.assertEqual(result['summary']['token_count'],0)
        self.assertIsNone(result['summary']['type_token_ratio'])
