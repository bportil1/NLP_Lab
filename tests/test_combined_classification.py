import importlib.util
import unittest
from nlp_lab.combined_classification import PredictorColumns, _fit_columns, _encode, classify_combined
from nlp_lab.contracts import ContractError
from nlp_lab.classification_targets import TargetLabel, TargetSpec, TargetDecision
from nlp_lab.ml_supervised import SupervisedOptions


class EncoderTests(unittest.TestCase):
    def test_training_only_encoding(self):
        rows = {'a': {'n': 2, 'c': 'red'}, 'b': {'n': 4, 'c': 'blue'},
                'c': {'n': None, 'c': 'new'}}
        config = PredictorColumns(('n',), ('c',), ('target',), 'indicator')
        features = _fit_columns(rows, ['a', 'b'], config)
        self.assertEqual(features[0]['mean'], 3)
        self.assertEqual(features[1]['levels'], ['blue', 'red'])
        entries, width = _encode(rows['c'], features, 'indicator')
        self.assertEqual(width, 6)
        self.assertEqual(entries, [[0, 3], [1, 1], [5, 1]])

    def test_invalid_and_missing(self):
        with self.assertRaises(ContractError):
            PredictorColumns(('target',), excluded_targets=('target',))
        with self.assertRaises(ContractError):
            _fit_columns({'a': {'n': None}}, ['a'], PredictorColumns(('n',), missing='indicator'))
        with self.assertRaises(ContractError):
            _fit_columns({'a': {'n': True}}, ['a'], PredictorColumns(('n',)))


@unittest.skipUnless(importlib.util.find_spec('pah_shared') and importlib.util.find_spec('ml_lab'),
                     'Local Shared and ML_Lab required')
class CombinedIntegrationTests(unittest.TestCase):
    def test_real_matrix_join(self):
        import pah_shared as shared
        from nlp_lab.ml_transfer import open_ml_lab_transfer
        from threadpoolctl import threadpool_limits
        snapshot = {'schema_version': '1.0', 'source': {'owner': 'ml_lab', 'artifact_id': 'test', 'revision': '1'},
            'columns': [{'id': 'text', 'title': 'Text', 'kind': 'text'},
                        {'id': 'n', 'title': 'Number', 'kind': 'integer'},
                        {'id': 'c', 'title': 'Category', 'kind': 'text'}],
            'rows': [{'id': str(i), 'values': {'text': t, 'n': i, 'c': 'x' if i < 3 else 'y'}}
                     for i, t in enumerate(['inspect valve', 'inspect seal', 'inspect rareword',
                                            'close lid', 'close hatch', 'close rareother'])],
            'capabilities': {'select': True, 'export': True, 'transform': True}}
        preview = shared.matrix_workbench_preview(snapshot, {'source': snapshot['source'], 'operations': [],
                                                              'page': 0, 'page_size': 1})
        payload = shared.matrix_workbench_export(snapshot, {
            'source': snapshot['source'], 'working_source': preview['working_source'], 'operations': [],
            'column_ids': ['text', 'n', 'c'], 'row_ids': None, 'format': 'tsv'},
            value_encoding=shared.MATRIX_NULL_ENCODING_SCHEMA)
        source = open_ml_lab_transfer(payload)
        corpus = source.workspace.materialize({'source': source.workspace.profile()['source'], 'column_ids': ['text']},
                                             corpus_id='test', row_ids=['5', '4', '3', '2', '1', '0'])
        ids = {r.reference.row_id: r.record_id for r in corpus.records}
        spec = TargetSpec('type', (TargetLabel('a', 'A'), TargetLabel('b', 'B')))
        decisions = tuple(TargetDecision(ids[str(i)], ('a' if i < 3 else 'b',), 'reviewer') for i in range(6))
        options = SupervisedOptions('ridge', tuple(ids[str(i)] for i in (0, 1, 3, 4)),
                                    (ids['2'], ids['5']), 1000)
        with threadpool_limits(limits=1):
            result = classify_combined(source, corpus, spec, decisions, options,
                predictors=PredictorColumns(('n',), ('c',)), text_column_id='text',
                parameter_grid={'alpha': [1.0]})
        self.assertEqual(result['structured_features'][0]['mean'], 2)
        self.assertNotIn('rareword', {t['term'] for t in result['text_model']['terms']})
        self.assertEqual(len(result['classification']['test_predictions']), 2)
