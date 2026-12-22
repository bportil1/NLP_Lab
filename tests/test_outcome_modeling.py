import importlib.util
import unittest
from nlp_lab.contracts import ContractError
from nlp_lab.outcome_modeling import RegressionTarget, _target_value, model_outcome
from nlp_lab.combined_classification import PredictorColumns
from nlp_lab.ml_supervised import SupervisedOptions


class TargetTests(unittest.TestCase):
    def test_duration_and_validation(self):
        target = RegressionTarget(start_column_id='start', end_column_id='end', unit='minutes')
        self.assertEqual(_target_value({'start': '2026-01-01T10:00:00+02:00',
                                        'end': '2026-01-01T08:30:00Z'}, target), 30)
        for values in ({'start': '2026-01-01T10:00:00', 'end': '2026-01-01T11:00:00Z'},
                       {'start': '2026-01-02T10:00:00Z', 'end': '2026-01-01T11:00:00Z'}):
            with self.assertRaises(ContractError):
                _target_value(values, target)
        with self.assertRaises(ContractError):
            RegressionTarget(start_column_id='x')
        with self.assertRaises(ContractError):
            _target_value({'y': True}, RegressionTarget(column_id='y'))


@unittest.skipUnless(importlib.util.find_spec('pah_shared') and importlib.util.find_spec('ml_lab'),
                     'Local Shared and ML_Lab required')
class RegressionIntegrationTests(unittest.TestCase):
    def test_numeric_and_duration(self):
        import pah_shared as shared
        from nlp_lab.ml_transfer import open_ml_lab_transfer
        from threadpoolctl import threadpool_limits
        snapshot = {'schema_version': '1.0', 'source': {'owner': 'ml_lab', 'artifact_id': 'test', 'revision': '1'},
            'columns': [{'id': 'text', 'title': 'Text', 'kind': 'text'},
                        {'id': 'n', 'title': 'Number', 'kind': 'integer'},
                        {'id': 'y', 'title': 'Outcome', 'kind': 'integer'},
                        {'id': 'start', 'title': 'Start', 'kind': 'text'},
                        {'id': 'end', 'title': 'End', 'kind': 'text'}],
            'rows': [{'id': str(i), 'values': {'text': 'inspect valve' if i < 3 else 'close lid',
                     'n': i, 'y': 2*i+1, 'start': '2026-01-01T00:00:00Z',
                     'end': f'2026-01-01T00:{i+1:02d}:00Z'}} for i in range(6)],
            'capabilities': {'select': True, 'export': True, 'transform': True}}
        preview = shared.matrix_workbench_preview(snapshot, {'source': snapshot['source'], 'operations': [],
                                                              'page': 0, 'page_size': 1})
        payload = shared.matrix_workbench_export(snapshot, {
            'source': snapshot['source'], 'working_source': preview['working_source'], 'operations': [],
            'column_ids': ['text', 'n', 'y', 'start', 'end'], 'row_ids': None, 'format': 'tsv'},
            value_encoding=shared.MATRIX_NULL_ENCODING_SCHEMA)
        source = open_ml_lab_transfer(payload)
        corpus = source.workspace.materialize({'source': source.workspace.profile()['source'], 'column_ids': ['text']},
                                             corpus_id='test', row_ids=['5', '4', '3', '2', '1', '0'])
        ids = {r.reference.row_id: r.record_id for r in corpus.records}
        options = SupervisedOptions('ridge', tuple(ids[str(i)] for i in range(4)),
                                    (ids['4'], ids['5']), 1000)
        kwargs = dict(predictors=PredictorColumns(numeric=('n',)), text_column_id='text',
                      parameter_grid={'alpha': [1.0]})
        with threadpool_limits(limits=1):
            numeric = model_outcome(source, corpus, options, target=RegressionTarget(column_id='y'), **kwargs)
            duration = model_outcome(source, corpus, options, target=RegressionTarget(
                start_column_id='start', end_column_id='end', unit='minutes'), **kwargs)
        self.assertEqual([p['observed'] for p in numeric['predictions']], [9, 11])
        self.assertEqual([p['observed'] for p in duration['predictions']], [5, 6])
        with self.assertRaises(ContractError):
            model_outcome(source, corpus, options, target=RegressionTarget(column_id='n'), **kwargs)
