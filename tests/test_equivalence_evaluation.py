import copy
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.normalization import NormalizationConfig
from nlp_lab.reference_datasets import ReferenceSpec, create_reference_dataset, append_reference_event
from nlp_lab.embeddings import LocalWordEmbeddingProvider
from nlp_lab.equivalence_evaluation import (EquivalenceConfig, build_equivalence_reference,
    evaluate_equivalence, evaluate_normalization, validate_equivalence_reference,
    validate_equivalence_evaluation, parse_equivalence_config)
from nlp_lab.reference_routes import handle_reference
from nlp_lab.web import create_server


def corpus_fixture():
    return TextCorpus.create('test', [
        TextRecord.from_text(NativeTextRef('test', '1', str(i)), text)
        for i, text in enumerate(['  OPEN valve ', 'open valve', 'close valve', ''])])


def pair(corpus, i, j, equivalent):
    return {'left':corpus.records[i].record_id, 'right':corpus.records[j].record_id,
            'equivalent':equivalent, 'reviewer':'reviewer-1'}


class EquivalenceTests(unittest.TestCase):
    def test_normalization_reviewed_and_incomplete(self):
        corpus = corpus_fixture()
        gold = create_reference_dataset(corpus, ReferenceSpec('canonical', 'single_label', ('open valve',), 1),
                                        tuple(r.record_id for r in corpus.records[:2]))
        gold = append_reference_event(gold, corpus, record_id=corpus.records[0].record_id,
                                      reviewer='r', role='annotator', state='annotated', value='open valve')
        config = NormalizationConfig(case='casefold', whitespace='collapse_all', strip_edges=True)
        with self.assertRaises(ContractError):
            evaluate_normalization(corpus, gold, config)
        report = evaluate_normalization(corpus, gold, config, incomplete='exclude')
        self.assertEqual(report['metrics']['accuracy'], 1)
        self.assertEqual(report['metrics']['changed'], 1)
        self.assertEqual(len(report['excluded']), 1)
        self.assertEqual(evaluate_normalization(corpus, gold, NormalizationConfig(),
                         incomplete='exclude')['metrics']['accuracy'], 0)

    def test_pair_metrics_and_validation(self):
        corpus = corpus_fixture()
        ref = build_equivalence_reference(corpus, [pair(corpus,0,1,True), pair(corpus,1,2,False)])
        config = EquivalenceConfig(method='normalized_exact', threshold=1)
        report = evaluate_equivalence(corpus, ref, config)
        self.assertEqual(report['metrics']['tp'], 1)
        self.assertEqual(report['metrics']['tn'], 1)
        self.assertEqual(report['metrics']['accuracy'], 1)
        validate_equivalence_evaluation(report, corpus, ref, config)
        altered = copy.deepcopy(ref)
        altered['pairs'][0]['equivalent'] = False
        with self.assertRaises(ContractError):
            validate_equivalence_reference(altered, corpus)
        with self.assertRaises(ContractError):
            build_equivalence_reference(corpus, [pair(corpus,0,1,True), pair(corpus,1,0,True)])
        with self.assertRaises(ContractError):
            build_equivalence_reference(corpus, [pair(corpus,0,0,True)])
        with self.assertRaises(ContractError):
            validate_equivalence_evaluation({}, corpus, ref, config)

    def test_jaccard_and_unavailable(self):
        corpus = corpus_fixture()
        ref = build_equivalence_reference(corpus, [pair(corpus,1,2,False), pair(corpus,1,3,True)])
        with self.assertRaises(ContractError):
            evaluate_equivalence(corpus, ref)
        result = evaluate_equivalence(corpus, ref, EquivalenceConfig(unavailable='exclude'))
        self.assertAlmostEqual(result['records'][0]['score'], 1/3)
        self.assertEqual(result['metrics']['tn'], 1)
        self.assertIsNone(result['metrics']['f1'])
        self.assertEqual(len(result['excluded']), 1)

    def test_local_cosine_and_coverage(self):
        corpus = corpus_fixture()
        ref = build_equivalence_reference(corpus, [pair(corpus,0,1,True), pair(corpus,1,2,False)])
        config = EquivalenceConfig(method='embedding_cosine', threshold=0.9)
        with self.assertRaises(ContractError):
            evaluate_equivalence(corpus, ref, config)
        provider = LocalWordEmbeddingProvider({'open':[1,0], 'close':[0,1]})
        result = evaluate_equivalence(corpus, ref, config, provider=provider)
        self.assertEqual(result['metrics']['accuracy'], 1)
        self.assertEqual(result['records'][0]['coverage']['left']['matched_tokens'], 1)
        self.assertEqual(result['provider_sha256'], provider.descriptor()['model_sha256'])
        zero = LocalWordEmbeddingProvider({'open':[0,0], 'close':[0,0]})
        with self.assertRaises(ContractError):
            evaluate_equivalence(corpus, ref, config, provider=zero)

    def test_options_and_routes(self):
        for config in ({'threshold':True}, {'threshold':float('nan')}, {'threshold':0},
                       {'method':'remote'}, {'normalization':{'case':'invalid'}}, {'extra':1}):
            with self.assertRaises(ContractError):
                parse_equivalence_config(config)
        corpus = corpus_fixture()
        with create_server(corpus=corpus) as server:
            data = {'corpus_sha256':corpus.corpus_sha256, 'pairs':[pair(corpus,0,1,True)],
                    'config':{'method':'normalized_exact','threshold':1}, 'vectors':None}
            report = handle_reference(server, '/api/references/evaluate-equivalence', data)
            self.assertEqual(report['metrics']['tp'], 1)
            with self.assertRaises(ContractError):
                handle_reference(server, '/api/references/evaluate-equivalence', {**data, 'corpus_sha256':'stale'})
            gold = create_reference_dataset(corpus, ReferenceSpec('canonical', 'single_label', ('open valve',), 1),
                                            (corpus.records[0].record_id,))
            gold = append_reference_event(gold, corpus, record_id=corpus.records[0].record_id,
                                          reviewer='r', role='annotator', state='annotated', value='open valve')
            report = handle_reference(server, '/api/references/evaluate-normalization', {
                'corpus_sha256':corpus.corpus_sha256, 'dataset':gold,
                'config':{'case':'casefold','strip_edges':True}, 'incomplete':'error'})
            self.assertEqual(report['metrics']['accuracy'], 1)


if __name__ == '__main__':
    unittest.main()
