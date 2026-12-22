import copy
import importlib.util
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.reference_datasets import ReferenceSpec, create_reference_dataset, append_reference_event
from nlp_lab.model_evaluation import (build_evaluation_predictions, validate_evaluation_predictions,
    import_ml_predictions, evaluate_model, validate_model_evaluation, ModelEvaluationConfig,
    parse_model_evaluation_config)
from nlp_lab.reference_routes import handle_reference
from nlp_lab.web import create_server

try:
    from ml_lab.classification.evaluation import classification_metrics
    from ml_lab.clustering.evaluation import external_metrics
    OWNER = True
except ImportError:
    OWNER = False


def fixture(task='single_label'):
    corpus = TextCorpus.create('test', [TextRecord.from_text(NativeTextRef('test', '1', str(i)), text)
                                       for i,text in enumerate(['one','two','three','four'])])
    gold = create_reference_dataset(corpus, ReferenceSpec('gold', task, ('a','b'), 1),
                                    tuple(r.record_id for r in corpus.records))
    values = ['a','a','b','b'] if task == 'single_label' else [['a'],['a','b'],['b'],[]]
    for record, value in zip(corpus.records, values):
        gold = append_reference_event(gold, corpus, record_id=record.record_id, reviewer='r',
                                      role='annotator', state='annotated', value=value)
    return corpus, gold


def predictions(corpus, kind, values):
    field = 'cluster' if kind == 'cluster' else 'labels'
    return build_evaluation_predictions(corpus, kind,
        [{'record_id':r.record_id, field:v} for r,v in zip(corpus.records, values)],
        provenance={'source':'test'})


class ModelEvaluationTests(unittest.TestCase):
    def test_validation_and_import(self):
        corpus, _ = fixture()
        result = predictions(corpus, 'single', [['a'],['a'],['b'],['b']])
        validate_evaluation_predictions(result, corpus)
        altered = copy.deepcopy(result)
        altered['rows'][0]['labels'] = ['b']
        with self.assertRaises(ContractError):
            validate_evaluation_predictions(altered, corpus)
        with self.assertRaises(ContractError):
            predictions(corpus, 'single', [[]])
        ml = {'schema':'nlp-lab.supervised-result@1','corpus_sha256':corpus.corpus_sha256,
              'test_predictions':[{'record_id':corpus.records[0].record_id,'label':'a'}]}
        ml['result_sha256'] = _json_digest(ml)
        imported = import_ml_predictions(corpus, ml)
        self.assertEqual(imported['rows'][0]['labels'], ['a'])
        ml['test_predictions'][0]['label'] = 'b'
        with self.assertRaises(ContractError):
            import_ml_predictions(corpus, ml)
        with self.assertRaises(ContractError):
            parse_model_evaluation_config({'noise':'guess'})

    @unittest.skipUnless(OWNER, 'local ML_Lab metrics unavailable')
    def test_classification_owner_metrics_and_route(self):
        corpus, gold = fixture()
        pred = predictions(corpus, 'single', [['a'],['b'],['b'],['b']])
        report = evaluate_model(corpus, gold, pred)
        self.assertEqual(report['metrics']['accuracy'], 0.75)
        self.assertEqual(report['per_label']['b']['fp'], 1)
        self.assertEqual(sum(r['count'] for r in report['confusion']), 4)
        validate_model_evaluation(report, corpus, gold, pred)
        with create_server(corpus=corpus) as server:
            response = handle_reference(server, '/api/references/evaluate-model', {
                'corpus_sha256':corpus.corpus_sha256, 'dataset':gold, 'predictions':pred, 'config':{}})
            self.assertEqual(response, report)

    @unittest.skipUnless(OWNER, 'local ML_Lab metrics unavailable')
    def test_cluster_label_permutation_noise_and_missing(self):
        corpus, gold = fixture()
        pred = predictions(corpus, 'cluster', [8,8,3,-1])
        report = evaluate_model(corpus, gold, pred, ModelEvaluationConfig(noise='exclude'))
        self.assertEqual(report['metrics']['adjusted_rand'], 1)
        self.assertEqual(report['excluded'][0]['reason'], 'prediction:noise')
        with self.assertRaises(ContractError):
            evaluate_model(corpus, gold, pred, ModelEvaluationConfig(noise='error'))
        short = predictions(corpus, 'cluster', [8,8])
        with self.assertRaises(ContractError):
            evaluate_model(corpus, gold, short)
        self.assertEqual(len(evaluate_model(corpus, gold, short,
                                           ModelEvaluationConfig(missing='exclude'))['excluded']), 2)

    @unittest.skipUnless(OWNER, 'local ML_Lab metrics unavailable')
    def test_predicted_class_absent_from_truth(self):
        from nlp_lab.model_evaluation import _owner_metrics
        metrics = _owner_metrics('single', ['a','a','b'], ['a','c','b'], None)
        self.assertAlmostEqual(metrics['accuracy'], 2/3)
        self.assertIsNone(metrics['roc_auc'])

    @unittest.skipUnless(OWNER, 'local ML_Lab metrics unavailable')
    def test_multilabel(self):
        corpus, gold = fixture('multi_label')
        pred = predictions(corpus, 'multi', [['a'],['b'],['b'],[]])
        report = evaluate_model(corpus, gold, pred)
        self.assertAlmostEqual(report['metrics']['micro_f1'], 6/7)
        self.assertEqual(report['metrics']['subset_accuracy'], 0.75)
        self.assertEqual(report['per_label']['a']['fn'], 1)

    def test_task_and_taxonomy_mismatch(self):
        corpus, gold = fixture()
        with self.assertRaises(ContractError):
            evaluate_model(corpus, gold, predictions(corpus, 'multi', [['a']]))
        with self.assertRaises(ContractError):
            evaluate_model(corpus, gold, predictions(corpus, 'single', [['unknown']]))


if __name__ == '__main__':
    unittest.main()
