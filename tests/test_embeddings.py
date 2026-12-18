import copy
import math
import unittest
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.embeddings import LocalWordEmbeddingProvider, embed_text, embed_corpus


def corpus():
    refs = [NativeTextRef(source_id='src', revision='rev', unit_id=str(i)) for i in range(3)]
    return TextCorpus('embedding-test', (TextRecord.from_text(refs[0], 'Open valve. Close valve.'),
        TextRecord(refs[1], ResultStatus.NULL), TextRecord.from_text(refs[2], '')))


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.provider = LocalWordEmbeddingProvider({'open': [1, 0], 'close': [0, 1], 'valve': [1, 1]})

    def test_document_mean_and_coverage(self):
        row = embed_text('Open valve unknown', self.provider)[0]
        self.assertEqual(row['vector'], [1.0, 0.5])
        self.assertEqual((row['matched_tokens'], row['total_tokens']), (2, 3))

    def test_word_spans(self):
        rows = embed_text('Open valve', self.provider, level='word')
        self.assertEqual([(r['start'], r['end']) for r in rows], [(0, 4), (5, 10)])

    def test_sentence_units(self):
        rows = embed_text('Open valve. Close valve.', self.provider, level='sentence')
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['matched_tokens'] for r in rows], [2, 2])

    def test_null_empty_and_unknown(self):
        result = embed_corpus(corpus(), self.provider)
        self.assertIsNone(result['rows'][1]['units'])
        self.assertIsNone(result['rows'][2]['units'][0]['vector'])
        self.assertIsNone(embed_text('unknown', self.provider)[0]['vector'])

    def test_provenance_determinism(self):
        a = embed_corpus(corpus(), self.provider)
        b = embed_corpus(corpus(), self.provider)
        self.assertEqual(a, b)
        self.assertEqual(a['dimensions'], 2)
        self.assertEqual(a['rows'][0]['units'][0]['start'], 0)

    def test_no_mutation(self):
        vectors = {'open': [1, 0]}
        provider = LocalWordEmbeddingProvider(vectors)
        vectors['open'][0] = 9
        self.assertEqual(provider.word('open'), [1.0, 0.0])

    def test_invalid_vectors(self):
        for vectors in ({}, {'x': [math.nan]}, {'x': [1], 'y': [1, 2]}, {'X': [1], 'x': [2]}):
            with self.assertRaises(ContractError):
                LocalWordEmbeddingProvider(vectors)

    def test_normalization(self):
        vector = embed_text('open', self.provider, normalize=True)[0]['vector']
        self.assertAlmostEqual(sum(x*x for x in vector), 1.0)

    def test_unicode_offsets(self):
        provider = LocalWordEmbeddingProvider({'café': [2, 3]})
        row = embed_text('café', provider, level='word')[0]
        self.assertEqual((row['start'], row['end']), (0, 4))

if __name__ == '__main__':
    unittest.main()
