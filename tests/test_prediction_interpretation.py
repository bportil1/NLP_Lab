import importlib.util
import unittest
from nlp_lab.contracts import ContractError
from nlp_lab.prediction_interpretation import interpret_classification, interpret_outcome
from nlp_lab.classification_targets import TargetLabel, TargetSpec, TargetDecision
from nlp_lab.combined_classification import PredictorColumns
from nlp_lab.ml_supervised import SupervisedOptions
from nlp_lab.outcome_modeling import RegressionTarget


@unittest.skipUnless(importlib.util.find_spec('pah_shared') and importlib.util.find_spec('ml_lab'),
                     'Local Shared and ML_Lab required')
class InterpretationTests(unittest.TestCase):
    def test_local_classification_and_regression(self):
        import pah_shared as shared
        from nlp_lab.ml_transfer import open_ml_lab_transfer
        from threadpoolctl import threadpool_limits
        snapshot = {'schema_version': '1.0', 'source': {'owner': 'ml_lab', 'artifact_id': 'test', 'revision': '1'},
            'columns': [{'id': 'text', 'title': 'Text', 'kind': 'text'},
                        {'id': 'n', 'title': 'Number', 'kind': 'integer'},
                        {'id': 'y', 'title': 'Outcome', 'kind': 'integer'}],
            'rows': [{'id': str(i), 'values': {'text': 'inspect valve' if i < 3 else 'close lid',
                                              'n': i, 'y': 2*i+1}} for i in range(6)],
            'capabilities': {'select': True, 'export': True, 'transform': True}}
        preview = shared.matrix_workbench_preview(snapshot, {'source': snapshot['source'], 'operations': [],
                                                              'page': 0, 'page_size': 1})
        payload = shared.matrix_workbench_export(snapshot, {
            'source': snapshot['source'], 'working_source': preview['working_source'], 'operations': [],
            'column_ids': ['text', 'n', 'y'], 'row_ids': None, 'format': 'tsv'},
            value_encoding=shared.MATRIX_NULL_ENCODING_SCHEMA)
        source = open_ml_lab_transfer(payload)
        corpus = source.workspace.materialize({'source': source.workspace.profile()['source'], 'column_ids': ['text']},
                                             corpus_id='test', row_ids=['0', '1', '2', '3', '4', '5'])
        ids = tuple(r.record_id for r in corpus.records)
        options = SupervisedOptions('ridge', tuple(ids[i] for i in (0, 1, 3, 4)),
                                    (ids[2], ids[5]), 1000)
        spec = TargetSpec('type', (TargetLabel('a', 'A'), TargetLabel('b', 'B')))
        decisions = tuple(TargetDecision(rid, ('a' if i < 3 else 'b',), 'reviewer')
                          for i, rid in enumerate(ids))
        kwargs = dict(predictors=PredictorColumns(numeric=('n',)), text_column_id='text',
                      parameter_grid={'alpha': [1.0]})
        with threadpool_limits(limits=1):
            classification = interpret_classification(source, corpus, spec, decisions, options, **kwargs)
            regression = interpret_outcome(source, corpus, options, target=RegressionTarget(column_id='y'), **kwargs)
            with self.assertRaises(ContractError):
                interpret_outcome(source, corpus, options, target=RegressionTarget(column_id='y'),
                                  max_features_per_record=0, **kwargs)
        for result in (classification, regression):
            rows = result['interpretation']['records']
            self.assertEqual([r['record_id'] for r in rows], list(options.test_ids))
            for row, record in zip(rows, (corpus.records[2], corpus.records[5])):
                self.assertTrue(row['text_attributions'])
                for attribution in row['text_attributions']:
                    self.assertAlmostEqual(attribution['score_change'],
                                           row['baseline_score'] - attribution['masked_score'])
                    for span in attribution['spans']:
                        self.assertEqual(record.original_text[span['start']:span['end']], span['text'])
