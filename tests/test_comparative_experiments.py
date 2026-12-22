import copy
import importlib.util
import unittest
from unittest.mock import patch

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.comparative_experiments import (parse_variant, _project, run_comparative_experiment,
    validate_comparative_experiment)
from nlp_lab.experiment_routes import handle_experiment
from nlp_lab.normalization import NormalizationConfig
from nlp_lab.web import create_server
from test_modeling_workbench import fixture, config


def variants():
    return [
        {'name':'counts','normalization':{},'morphology':None,'representation':'count','vectorizer':{}},
        {'name':'tfidf','normalization':{'case':'casefold','strip_edges':True},
         'morphology':{'mode':'english_suffix','stop_words':['the'],'stop_word_policy':'exclude'},
         'representation':'tfidf','vectorizer':{}},
    ]


class ComparisonTests(unittest.TestCase):
    def test_validation_and_projection(self):
        corpus = TextCorpus.create('test', [
            TextRecord.from_text(NativeTextRef('test','1','a'), ' The VALVES! '),
            TextRecord(NativeTextRef('test','1','b'), ResultStatus.NULL, None)])
        normal, morph, _ = parse_variant(variants()[1])
        derived, links = _project(corpus, 'variant', normal, morph)
        self.assertEqual(derived.records[0].original_text, 'valve')
        self.assertIsNone(derived.records[1].original_text)
        self.assertEqual(links[0]['record_id'], corpus.records[0].record_id)
        self.assertEqual(corpus.records[0].original_text, ' The VALVES! ')
        bad = variants()[0]
        bad['morphology'] = {'lemmas':[['bad']]}
        with self.assertRaises(ContractError):
            parse_variant(bad)

    def test_invalid_comparison_rejected_before_training(self):
        corpus = fixture()
        with patch('nlp_lab.comparative_experiments.run_ml_supervised', side_effect=AssertionError('trained')):
            with self.assertRaises(ContractError):
                run_comparative_experiment(corpus, config(corpus), variants()[:1])
            duplicate = variants()
            duplicate[1]['name'] = duplicate[0]['name']
            with self.assertRaises(ContractError):
                run_comparative_experiment(corpus, config(corpus), duplicate)
            bad = config(corpus)
            bad['options']['test_ids'] = bad['options']['train_ids']
            with self.assertRaises(ContractError):
                run_comparative_experiment(corpus, bad, variants())

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_real_comparison_training_only_and_route(self):
        from threadpoolctl import threadpool_limits
        corpus = fixture()
        records = list(corpus.records)
        records[2] = TextRecord.from_text(records[2].reference, 'inspect valve heldoutonly')
        corpus = TextCorpus.create(corpus.corpus_id, records)
        with create_server(corpus=corpus) as server, threadpool_limits(limits=1):
            request = {'corpus_sha256':corpus.corpus_sha256,'config':config(corpus),'variants':variants()}
            report = handle_experiment(server, '/api/experiments/compare', request)
            self.assertEqual(report['baseline'], 'counts')
            self.assertEqual(len(report['results']), 2)
            for result in report['results']:
                self.assertNotIn('heldoutonly', {t['term'] for t in result['model']['terms']})
                self.assertEqual(len(result['predictions']), 2)
                self.assertGreater(result['selected_unknown_tokens'], 0)
            validate_comparative_experiment(report, corpus, config(corpus), variants())
            with self.assertRaises(ContractError):
                handle_experiment(server, '/api/experiments/compare', {**request,'corpus_sha256':'stale'})


if __name__ == '__main__':
    unittest.main()
