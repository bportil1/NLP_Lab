import unittest
from nlp_lab.action_cooccurrence import (CooccurrenceOptions, analyze_action_combinations,
                                         validate_action_combinations)
from nlp_lab.action_matrix import build_action_matrix
from nlp_lab.contracts import ContractError
from test_action_matrix import fixture


class CooccurrenceTests(unittest.TestCase):
    def test_counts_and_exclusions(self):
        corpus, procedural = fixture()
        matrix = build_action_matrix(corpus, procedural)
        options = CooccurrenceOptions(max_size=2, min_count=1)
        result = analyze_action_combinations(corpus, procedural, matrix, options=options)
        self.assertEqual(result['eligible_count'], 3)
        self.assertEqual(len(result['excluded']), 3)
        pair = result['pairs'][0]
        self.assertEqual(pair['count'], 1)
        self.assertAlmostEqual(pair['support'], 1/3)
        self.assertAlmostEqual(pair['lift'], 3)
        self.assertEqual(validate_action_combinations(result, corpus, procedural, matrix, options=options), result)
        with self.assertRaises(ContractError):
            validate_action_combinations(result, corpus, procedural, matrix)

    def test_repeated_actions_count_once(self):
        corpus, procedural = fixture()
        result = analyze_action_combinations(corpus, procedural, build_action_matrix(corpus, procedural),
                                             options=CooccurrenceOptions(min_count=1))
        single = next(i for i in result['itemsets'] if i['actions'] == ['inspect'])
        self.assertEqual(single['count'], 1)
