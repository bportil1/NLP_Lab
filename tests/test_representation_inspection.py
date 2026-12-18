import copy
import unittest

from nlp_lab.contracts import ContractError, _json_digest
from nlp_lab.representation_inspection import inspect_representation, compare_representations


def artifact(schema='nlp-lab.sparse-count-matrix@1'):
    value = {'schema': schema, 'corpus_id': 'c', 'corpus_sha256': 'revision',
             'shape': [3, 2], 'rows': [
                 {'record_id': 'a', 'status': 'observed', 'text_sha256': 'hash', 'entries': [[0, 2], [1, 3]]},
                 {'record_id': 'b', 'status': 'missing', 'text_sha256': None, 'entries': None},
                 {'record_id': 'c', 'status': 'empty', 'text_sha256': 'hash2', 'entries': []}]}
    value['result_sha256'] = _json_digest(value)
    return value


class InspectionTests(unittest.TestCase):
    def test_sparse_counts_and_missing(self):
        result = inspect_representation(artifact())
        self.assertEqual((result['observed_count'], result['missing_count'], result['zero_row_count']), (2, 1, 1))
        self.assertEqual(result['nonzero_value_count'], 2)
        self.assertEqual(result['rows'][0]['l2_norm'], 13 ** .5)
        self.assertIsNone(result['rows'][1]['l2_norm'])

    def test_pagination_does_not_change_totals(self):
        result = inspect_representation(artifact(), offset=1, limit=1)
        self.assertEqual(result['record_count'], 3)
        self.assertEqual([r['record_id'] for r in result['rows']], ['b'])

    def test_dense(self):
        value = artifact('nlp-lab.numeric-dense@1')
        value['rows'][0]['entries'] = [2, 3]
        value['rows'][2]['entries'] = [0, 0]
        value['result_sha256'] = _json_digest({k:v for k,v in value.items() if k != 'result_sha256'})
        self.assertEqual(inspect_representation(value)['nonzero_value_count'], 2)

    def test_compare_order_independent(self):
        first = artifact()
        second = copy.deepcopy(first)
        second['rows'].reverse()
        second['result_sha256'] = _json_digest({k:v for k,v in second.items() if k != 'result_sha256'})
        result = compare_representations({'counts': first, 'alternate': second})
        self.assertEqual(len(result['chart']), 2)

    def test_reject_mismatched_corpus(self):
        second = artifact()
        second['corpus_sha256'] = 'different'
        second['result_sha256'] = _json_digest({k:v for k,v in second.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            compare_representations({'a': artifact(), 'b': second})

    def test_reject_mismatched_record_ids(self):
        second = artifact()
        second['rows'][0]['record_id'] = 'other'
        second['result_sha256'] = _json_digest({k:v for k,v in second.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            compare_representations({'a': artifact(), 'b': second})

    def test_reject_tampering(self):
        value = artifact()
        value['rows'][0]['entries'][0][1] = 999
        with self.assertRaises(ContractError):
            inspect_representation(value)

    def test_reject_invalid_pagination(self):
        with self.assertRaises(ContractError):
            inspect_representation(artifact(), limit=0)

    def test_embedding(self):
        value = {'schema': 'nlp-lab.local-embedding-matrix@1', 'corpus_id': 'c',
                 'corpus_sha256': 'revision', 'dimensions': 2, 'level': 'document',
                 'rows': [{'record_id': 'a', 'status': 'observed', 'text_sha256': 'hash',
                           'units': [{'start': 0, 'end': 4, 'vector': [3., 4.]}]},
                          {'record_id': 'b', 'status': 'missing', 'text_sha256': None, 'units': None}]}
        value['result_sha256'] = _json_digest(value)
        result = inspect_representation(value)
        self.assertEqual(result['rows'][0]['l2_norm'], 5)
        self.assertEqual(result['missing_count'], 1)


if __name__ == '__main__':
    unittest.main()
