import copy
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.context_segmentation import ContextSegmentationConfig, segment_irregular_corpus
from nlp_lab.segmentation import SegmentationConfig
from nlp_lab.reference_datasets import ReferenceSpec, create_reference_dataset, append_reference_event
from nlp_lab.segmentation_evaluation import (SegmentationEvaluationConfig, run_segmentation_evaluation,
    evaluate_segmentation, parse_candidate_config, validate_segmentation_evaluation, _boundary_matches)
from nlp_lab.reference_routes import handle_reference
from nlp_lab.web import create_server


def fixture():
    corpus = TextCorpus.create('test', [
        TextRecord.from_text(NativeTextRef('test', '1', 'a'), 'one;two'),
        TextRecord.from_text(NativeTextRef('test', '1', 'b'), 'single')])
    data = create_reference_dataset(corpus, ReferenceSpec('segments', 'spans', ('segment',), 1),
                                    tuple(r.record_id for r in corpus.records))
    for record, spans in zip(corpus.records, [[(0, 3), (5, 7)], [(0, 6)]]):
        data = append_reference_event(data, corpus, record_id=record.record_id, reviewer='r',
            role='annotator', state='annotated',
            value=[{'start':a,'end':b,'label':'segment'} for a,b in spans])
    return corpus, data


class EvaluationTests(unittest.TestCase):
    def test_exact_and_tolerant_metrics(self):
        corpus, reference = fixture()
        candidate = ContextSegmentationConfig()
        options = SegmentationEvaluationConfig('segment', 1)
        result = run_segmentation_evaluation(corpus, reference, candidate, options)
        self.assertEqual(result['micro']['exact_spans']['true_positive'], 2)
        self.assertAlmostEqual(result['micro']['exact_spans']['f1'], 2/3)
        self.assertEqual(result['micro']['exact_boundaries']['f1'], 0)
        self.assertEqual(result['micro']['tolerant_boundaries']['f1'], 1)
        self.assertIsNone(result['records'][1]['metrics']['exact_boundaries']['f1'])
        self.assertEqual(result['records'][0]['boundary_matches'][0]['distance'], 1)
        validate_segmentation_evaluation(result, corpus, reference, candidate, options)

    def test_incomplete_and_tampered_candidates(self):
        corpus, reference = fixture()
        empty = create_reference_dataset(corpus, ReferenceSpec('segments', 'spans', ('segment',), 1),
                                         tuple(r.record_id for r in corpus.records))
        with self.assertRaises(ContractError):
            run_segmentation_evaluation(corpus, empty, ContextSegmentationConfig(),
                                        SegmentationEvaluationConfig('segment'))
        result = run_segmentation_evaluation(corpus, empty, ContextSegmentationConfig(),
                                              SegmentationEvaluationConfig('segment', incomplete='exclude'))
        self.assertEqual(len(result['excluded']), 2)
        candidate = segment_irregular_corpus(corpus)
        candidate = copy.deepcopy(candidate)
        candidate['records'][0]['segments'][0]['end'] = 1
        with self.assertRaises(ContractError):
            evaluate_segmentation(corpus, reference, candidate, candidate_config=ContextSegmentationConfig(),
                                  options=SegmentationEvaluationConfig('segment'))
        self.assertEqual(len(_boundary_matches([2, 4], [3, 5], 1)), 2)

    def test_delimiter_config(self):
        corpus, reference = fixture()
        cfg = parse_candidate_config({'engine':'delimiter','options':{'pattern':';','keep_delimiters':True}})
        self.assertIsInstance(cfg, SegmentationConfig)
        result = run_segmentation_evaluation(corpus, reference, cfg, SegmentationEvaluationConfig('segment'))
        self.assertEqual(len(result['records'][0]['predicted_spans']), 2)
        with self.assertRaises(ContractError):
            parse_candidate_config({'engine':'context','options':{'unknown':True}})

    def test_local_route(self):
        corpus, reference = fixture()
        with create_server(corpus=corpus) as server:
            request = {'corpus_sha256':corpus.corpus_sha256, 'dataset':reference,
                'candidate':{'engine':'context','options':{}},
                'options':{'reference_label':'segment','boundary_tolerance':1,'incomplete':'error'}}
            result = handle_reference(server, '/api/references/evaluate', request)
            self.assertEqual(result['micro']['tolerant_boundaries']['f1'], 1)
            with self.assertRaises(ContractError):
                handle_reference(server, '/api/references/evaluate', {**request, 'corpus_sha256':'stale'})
