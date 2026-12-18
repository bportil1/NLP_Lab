"""NLP-02B source-aligned tokenization regression tests."""
import unittest
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextRecord, TextCorpus
from nlp_lab.tokenization import TokenizationConfig, tokenize_text, tokenize_corpus


class TokenizationTests(unittest.TestCase):
    def corpus(self):
        return TextCorpus('tokens', (
            TextRecord.from_text(NativeTextRef('local','rev1','1'), 'A café. Next!'),
            TextRecord(NativeTextRef('local','rev1','2'),ResultStatus.NULL),
            TextRecord.from_text(NativeTextRef('local','rev1','3'),'')))

    def test_unicode_exact_spans(self):
        text='🔬 Café don’t e\u0301'
        tokens=tokenize_text(text)
        self.assertEqual([t['text'] for t in tokens],['Café','don’t','e\u0301'])
        self.assertTrue(all(text[t['start']:t['end']]==t['text'] for t in tokens))

    def test_word_punctuation_opt_in(self):
        self.assertEqual([t['text'] for t in tokenize_text('A; B!',TokenizationConfig(include_punctuation=True))],['A',';','B','!'])
        self.assertEqual([t['text'] for t in tokenize_text('A; B!')],['A','B'])

    def test_sentence_boundaries(self):
        text='One. Two! Three? Four'
        self.assertEqual([t['text'] for t in tokenize_text(text,TokenizationConfig(level='sentence'))],['One.','Two!','Three?','Four'])

    def test_newline_sentence_option(self):
        text='First\r\nSecond'
        self.assertEqual(len(tokenize_text(text,TokenizationConfig(level='sentence'))),1)
        self.assertEqual([t['text'] for t in tokenize_text(text,TokenizationConfig(level='sentence',sentence_newlines=True))],['First','Second'])

    def test_paragraphs(self):
        text='  First line\ncontinues\r\n\r\n Second paragraph  '
        self.assertEqual([t['text'] for t in tokenize_text(text,TokenizationConfig(level='paragraph'))],['First line\ncontinues','Second paragraph'])

    def test_missing_and_empty(self):
        corpus=self.corpus(); before=corpus.corpus_sha256
        view=tokenize_corpus(corpus)
        self.assertEqual([len(r['tokens']) for r in view['records']],[3,0,0])
        self.assertEqual([r['source_status'] for r in view['records']],['ok','null','empty'])
        self.assertEqual(corpus.corpus_sha256,before)

    def test_deterministic_provenance(self):
        corpus=self.corpus()
        self.assertEqual(tokenize_corpus(corpus),tokenize_corpus(corpus))
        self.assertNotEqual(tokenize_corpus(corpus)['result_sha256'],tokenize_corpus(corpus,TokenizationConfig(level='sentence'))['result_sha256'])

    def test_invalid_config(self):
        with self.assertRaises(ContractError): TokenizationConfig(level='actions')
        with self.assertRaises(ContractError): TokenizationConfig(include_punctuation=1)
        with self.assertRaises(ContractError): tokenize_text(None)

    def test_large_record(self):
        tokens=tokenize_text('step ' * 10001)
        self.assertEqual(len(tokens),10001)
