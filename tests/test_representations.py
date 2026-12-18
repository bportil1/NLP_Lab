import copy
import unittest

from nlp_lab.contracts import ContractError, _json_digest
from nlp_lab.representations import as_dense, as_sparse, validate_representation


def fixture():
    result = {'schema': 'nlp-lab.sparse-count-matrix@1', 'shape': [3, 4],
              'corpus_id': 'test', 'rows': [
                  {'record_id': 'a', 'text_sha256': 'hash', 'entries': [[0, 2], [3, 1]]},
                  {'record_id': 'b', 'text_sha256': None, 'entries': None},
                  {'record_id': 'c', 'text_sha256': 'hash', 'entries': []}]}
    result['result_sha256'] = _json_digest(result)
    return result


class RepresentationTests(unittest.TestCase):
    def test_dense_sparse_round_trip(self):
        original = fixture()
        dense = as_dense(original)
        self.assertEqual(dense['rows'][0]['entries'], [2, 0, 0, 1])
        self.assertIsNone(dense['rows'][1]['entries'])
        self.assertEqual(dense['rows'][2]['entries'], [0, 0, 0, 0])
        self.assertEqual(as_sparse(dense)['rows'][0]['entries'], original['rows'][0]['entries'])
        self.assertEqual(original, fixture())

    def test_budget_is_optional(self):
        with self.assertRaises(ContractError):
            as_dense(fixture(), max_cells=11)
        self.assertEqual(as_dense(fixture(), max_cells=12)['shape'], [3, 4])

    def test_invalid_budget(self):
        for limit in (-1, True, 1.5):
            with self.assertRaises(ContractError):
                as_dense(fixture(), max_cells=limit)

    def test_checksum_tamper(self):
        value = fixture()
        value['rows'][0]['entries'][0][1] = 9
        with self.assertRaises(ContractError):
            validate_representation(value)

    def test_bad_indices(self):
        for entries in ([[3, 1], [2, 1]], [[4, 1]], [[0, 'nan']], [[0, True]]):
            value = fixture()
            value['rows'][0]['entries'] = entries
            value['result_sha256'] = _json_digest({k:v for k,v in value.items() if k != 'result_sha256'})
            with self.assertRaises(ContractError):
                validate_representation(value)

    def test_duplicate_ids(self):
        value = fixture()
        value['rows'][2]['record_id'] = 'a'
        value['result_sha256'] = _json_digest({k:v for k,v in value.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            validate_representation(value)

    def test_dense_width_validation(self):
        value = as_dense(fixture())
        value['rows'][0]['entries'].pop()
        value['result_sha256'] = _json_digest({k:v for k,v in value.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            validate_representation(value)

    def test_zero_pruning(self):
        value = fixture()
        value['rows'][0]['entries'] = [[0, 0], [3, 2]]
        value['result_sha256'] = _json_digest({k:v for k,v in value.items() if k != 'result_sha256'})
        self.assertEqual(as_sparse(value)['rows'][0]['entries'], [[3, 2]])


if __name__ == '__main__':
    unittest.main()
