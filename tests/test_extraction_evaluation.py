import copy
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.reference_datasets import ReferenceSpec, create_reference_dataset, append_reference_event
from nlp_lab.named_entities import LocalRuleNERProvider, recognize_entities
from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.extraction_evaluation import (ExtractionEvaluationConfig, evaluate_entity_extraction,
    evaluate_action_extraction, validate_extraction_evaluation, _match)
from nlp_lab.reference_routes import handle_reference
from nlp_lab.web import create_server


def fixture(texts, values, labels):
    corpus = TextCorpus.create('test', [
        TextRecord.from_text(NativeTextRef('test', '1', str(i)), text)
        for i, text in enumerate(texts)])
    data = create_reference_dataset(corpus, ReferenceSpec('gold', 'spans', tuple(labels), 1, True),
                                    tuple(r.record_id for r in corpus.records))
    for record, spans in zip(corpus.records, values):
        data = append_reference_event(data, corpus, record_id=record.record_id, reviewer='r',
            role='annotator', state='annotated', value=[
                {'start': a, 'end': b, 'label': label} for a, b, label in spans])
    return corpus, data


class ExtractionEvaluationTests(unittest.TestCase):
    def test_entities_typed_and_overlap(self):
        corpus, gold = fixture(['Pump A and Pump B'], [[(0, 6, 'PRODUCT'), (11, 17, 'ORG')]],
                               ['PRODUCT', 'ORG'])
        candidate = recognize_entities(corpus, LocalRuleNERProvider(
            gazetteer={'Pump A': 'PRODUCT', 'Pump B': 'PRODUCT'}))
        result = evaluate_entity_extraction(corpus, gold, candidate)
        self.assertEqual(result['micro']['exact']['true_positive'], 1)
        self.assertEqual(result['per_label']['PRODUCT']['exact']['false_positive'], 1)
        untyped = evaluate_entity_extraction(corpus, gold, candidate, ExtractionEvaluationConfig(label_mode='span'))
        self.assertEqual(untyped['micro']['exact']['f1'], 1)
        validate_extraction_evaluation(result, corpus, gold, candidate, ExtractionEvaluationConfig(), kind='entities')
        altered = copy.deepcopy(candidate)
        altered['rows'][0]['annotations'][0]['end'] = 1
        with self.assertRaises(ContractError):
            evaluate_entity_extraction(corpus, gold, altered)

    def test_matching_reassigns_and_preserves_multiplicity(self):
        def span(a,b): return {'start':a,'end':b,'label':'x'}
        pairs = _match([span(0, 4), span(0, 2)], [span(0, 3), span(2, 4)], 0.5, True)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(len(_match([span(0, 2), span(0, 2)], [span(0, 2)], 1, True)), 1)

    def test_actions_and_ambiguous_policy(self):
        corpus, gold = fixture(['Open valve, close valve'], [[(0, 10, 'open'), (12, 23, 'close')]],
                               ['open', 'close'])
        candidate = extract_action_candidates(corpus, ActionExtractionConfig(('open', 'close')))
        result = evaluate_action_extraction(corpus, gold, candidate,
                                             ExtractionEvaluationConfig(label_mode='span', ambiguous='include'))
        self.assertEqual(result['micro']['exact']['true_positive'], 2)
        with self.assertRaises(ContractError):
            evaluate_action_extraction(corpus, gold, candidate,
                ExtractionEvaluationConfig(label_mode='label', ambiguous='include'))

    def test_incomplete_and_failed(self):
        corpus, gold = fixture(['Pump'], [[(0, 4, 'PRODUCT')]], ['PRODUCT'])
        candidate = recognize_entities(corpus, LocalRuleNERProvider(), settings={'language':'xx'})
        with self.assertRaises(ContractError):
            evaluate_entity_extraction(corpus, gold, candidate)
        result = evaluate_entity_extraction(corpus, gold, candidate,
                                             ExtractionEvaluationConfig(unsuccessful='exclude'))
        self.assertEqual(result['excluded'][0]['reason'], 'candidate:unsupported')
        self.assertIsNone(result['micro']['exact']['f1'])
        pending = create_reference_dataset(corpus, ReferenceSpec('pending', 'spans', ('PRODUCT',), 1),
                                           tuple(r.record_id for r in corpus.records))
        with self.assertRaises(ContractError):
            evaluate_entity_extraction(corpus, pending, candidate)

    def test_local_route_and_options(self):
        corpus, gold = fixture(['Pump'], [[(0, 4, 'PRODUCT')]], ['PRODUCT'])
        with create_server(corpus=corpus) as server:
            request = {'corpus_sha256':corpus.corpus_sha256, 'dataset':gold,
                       'candidate':{'kind':'entities','options':{'gazetteer':{'Pump':'PRODUCT'}}},
                       'options':{}}
            result = handle_reference(server, '/api/references/evaluate-extraction', request)
            self.assertEqual(result['micro']['exact']['f1'], 1)
            with self.assertRaises(ContractError):
                handle_reference(server, '/api/references/evaluate-extraction',
                                 {**request, 'options':{'min_iou':0}})
            with self.assertRaises(ContractError):
                handle_reference(server, '/api/references/evaluate-extraction',
                                 {**request, 'corpus_sha256':'stale'})

    def test_invalid_options(self):
        for kwargs in ({'min_iou':0}, {'min_iou':float('nan')}, {'min_iou':True},
                       {'label_mode':'unknown'}, {'ambiguous':'ignore'}):
            with self.assertRaises(ContractError):
                ExtractionEvaluationConfig(**kwargs)


if __name__ == '__main__':
    unittest.main()
