import unittest
from nlp_lab.unusual_records import unusual_text, unusual_procedures
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.contracts import ContractError
from test_action_matrix import fixture


class UnusualTests(unittest.TestCase):
    def test_text_scores_and_missing(self):
        corpus, procedural = fixture()
        _, counts = fit_transform_count_corpus(corpus)
        result = unusual_text(corpus, counts, min_distance=0.5)
        self.assertEqual(len(result['scores']), 3)
        self.assertEqual(len(result['excluded']), 3)
        self.assertTrue(all(0 <= r['distance'] <= 1 for r in result['scores']))
        with self.assertRaises(ContractError):
            unusual_text(corpus, counts, min_distance=-1)

    def test_unordered_procedures_excluded(self):
        corpus, procedural = fixture()
        result = unusual_procedures(corpus, procedural, max_permutations=100)
        self.assertEqual(result['variants'], [])
        self.assertTrue(result['excluded'])
