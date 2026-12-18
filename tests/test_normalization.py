"""NLP-02A normalization contract tests; no optional providers needed."""
import unittest
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.normalization import NormalizationConfig, normalize_corpus, normalize_text


class NormalizationTests(unittest.TestCase):
    def corpus(self, values):
        records=[]
        for i,v in enumerate(values):
            ref=NativeTextRef('local', 'rev1', str(i))
            records.append(TextRecord(ref,v) if isinstance(v,ResultStatus) else TextRecord.from_text(ref,v))
        return TextCorpus('fixture',tuple(records))

    def test_default_preserves_every_character(self):
        text=' A\r\n\tB  e\u0301  '
        self.assertEqual(normalize_text(text,NormalizationConfig()),text)

    def test_explicit_unicode_and_case(self):
        self.assertEqual(normalize_text(' E\u0301 STRASSE ',NormalizationConfig(unicode_form='NFC',case='casefold',strip_edges=True)), 'é strasse')
        self.assertEqual(normalize_text('Straße',NormalizationConfig(case='upper')), 'STRASSE')

    def test_newlines_and_horizontal_whitespace(self):
        text='a\r\n\t b\r c\n\n d'
        self.assertEqual(normalize_text(text,NormalizationConfig(newline='lf',whitespace='collapse_horizontal')),'a\n b\n c\n\n d')

    def test_missing_and_blank_remain_distinct(self):
        corpus=self.corpus([ResultStatus.NULL,ResultStatus.ABSENT,'','  ','Hello'])
        before=corpus.corpus_sha256
        view=normalize_corpus(corpus,NormalizationConfig(strip_edges=True))
        self.assertEqual([r['derived_status'] for r in view['records']],['null','absent','empty','empty','ok'])
        self.assertEqual(view['records'][3]['source_status'],'ok')
        self.assertTrue(view['records'][3]['changed'])
        self.assertEqual(corpus.corpus_sha256,before)
        self.assertEqual(corpus.records[3].original_text,'  ')

    def test_literal_export_tokens_not_interpreted(self):
        view=normalize_corpus(self.corpus([r'\N',r'\E','Do X; then Y']),NormalizationConfig())
        self.assertEqual([r['derived_text'] for r in view['records']],[r'\N',r'\E','Do X; then Y'])

    def test_provenance_determinism(self):
        c=self.corpus(['ABC','abc'])
        config=NormalizationConfig(case='lower')
        first=normalize_corpus(c,config)
        self.assertEqual(first,normalize_corpus(c,config))
        self.assertNotEqual(first['result_sha256'],normalize_corpus(c,NormalizationConfig())['result_sha256'])
        self.assertNotEqual(first['records'][0]['record_id'],first['records'][1]['record_id'])

    def test_controls_and_whitespace_opt_in(self):
        self.assertEqual(normalize_text('A\x00\tB\nC',NormalizationConfig(remove_control_characters=True)),'A\tB\nC')
        self.assertEqual(normalize_text('A \n B',NormalizationConfig(whitespace='collapse_all')),'A B')

    def test_invalid_configuration_rejected(self):
        for kwargs in ({'unicode_form':'BAD'},{'case':'title'},{'newline':'crlf'},{'whitespace':'collapse'},{'strip_edges':1}):
            with self.assertRaises(ContractError):
                NormalizationConfig(**kwargs)
        with self.assertRaises(ContractError):
            normalize_text(None,NormalizationConfig())
