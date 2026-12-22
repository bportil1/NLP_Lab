import unittest
from nlp_lab.process_discovery import _signature, discover_process_variants, validate_process_variants
from nlp_lab.contracts import ContractError
from test_action_matrix import fixture


class ProcessTests(unittest.TestCase):
    def test_graph_identity_and_budget(self):
        a = _signature({'a':'x','b':'x','c':'y'}, [('a','c')], 2)
        b = _signature({'z':'x','q':'x','p':'y'}, [('q','p')], 2)
        self.assertEqual(a, b)
        self.assertIsNone(_signature({'a':'x','b':'x'}, [], 1))

    def test_no_inferred_order(self):
        corpus, procedural = fixture()
        report = discover_process_variants(corpus, procedural, max_permutations=100)
        self.assertEqual(report['variants'], [])
        validate_process_variants(report, corpus, procedural, max_permutations=100)
        with self.assertRaises(ContractError):
            discover_process_variants(corpus, procedural, max_permutations=0)
