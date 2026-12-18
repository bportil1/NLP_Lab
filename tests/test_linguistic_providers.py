"""NLP-04A offline, version-pinned linguistic analysis boundary tests."""
import copy
import unittest

from nlp_lab.contracts import (ContractError, EvidenceKind, NativeTextRef,
                               ProviderDescriptor, ResultStatus, _json_digest)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.linguistic_providers import (
    CAPABILITIES, REQUEST_SCHEMA, RESPONSE_SCHEMA, RESULT_SCHEMA,
    LinguisticProviderRegistry, analyze_linguistic_corpus,
    prepare_linguistic_request, validate_linguistic_result,
)
from nlp_lab.runtime import RuntimeRestrictionError

POS = 'nlp-lab.pos-tag@1'
DEP = 'nlp-lab.dependency-parse@1'


def corpus():
    return TextCorpus.create('source-1', [
        TextRecord.from_text(NativeTextRef('local', 'rev-a', 'u1'), '🔬 Inspect valve'),
        TextRecord(NativeTextRef('local', 'rev-a', 'u2'), ResultStatus.NULL),
        TextRecord.from_text(NativeTextRef('local', 'rev-a', 'u3'), ''),
        TextRecord(NativeTextRef('local', 'rev-a', 'u4'), ResultStatus.ABSENT),
    ])


class Stub:
    def __init__(self, capability=POS, version='1', execution='local'):
        self.capability = capability
        self.version = version
        self.execution = execution
        self.calls = 0

    def describe(self):
        return ProviderDescriptor('fixture-linguistic', self.version, (self.capability,),
                                  EvidenceKind.STATISTICAL, execution=self.execution,
                                  model_id='sample-model', model_revision='sample-rev',
                                  model_sha256='a' * 64)

    def analyze(self, request):
        self.calls += 1
        assert request['schema'] == REQUEST_SCHEMA
        rows = []
        for r in request['records']:
            text = r['text']
            spans = ([{'id': 'a1', 'start': 2, 'end': 9, 'text': 'Inspect',
                       'label': 'VERB', 'score': 0.92, 'attributes': {'method': 'fixture'}},
                      {'id': 'a2', 'start': 10, 'end': 15, 'label': 'NOUN'}]
                     if text else [])
            rows.append({'record_id': r['record_id'], 'text_sha256': r['text_sha256'],
                         'status': 'ok' if spans else 'no_match', 'annotations': spans,
                         'relations': ([{'source_id': 'a1', 'target_id': 'a2', 'label': 'obj'}]
                                       if spans else [])})
        return {'schema': RESPONSE_SCHEMA, 'request_sha256': request['request_sha256'], 'records': rows}


class LinguisticBoundaryTests(unittest.TestCase):
    def test_request_only_observed_and_immutable_source(self):
        source = corpus()
        original = source.corpus_sha256
        req = prepare_linguistic_request(source, POS, settings={'lang': 'en', 'params': ['x', 1]})
        self.assertEqual([r['text'] for r in req['records']], ['🔬 Inspect valve', ''])
        self.assertEqual(req['records'][0]['text_sha256'], source.records[0].text_sha256)
        self.assertEqual(req['settings']['lang'], 'en')
        self.assertEqual(original, source.corpus_sha256)
        self.assertEqual(req, prepare_linguistic_request(source, POS, settings={'params': ['x', 1], 'lang': 'en'}))

    def test_analyze_result_and_source_spans(self):
        c, p = corpus(), Stub()
        out = analyze_linguistic_corpus(c, p, capability=POS, settings={'language': 'en'})
        self.assertEqual(p.calls, 1)
        self.assertEqual(out['schema'], RESULT_SCHEMA)
        self.assertEqual(out['rows'][0]['annotations'][0]['text'], 'Inspect')
        self.assertEqual(out['rows'][0]['annotations'][0]['start'], 2)
        self.assertEqual([r['analysis_status'] for r in out['rows']],
                         ['ok', 'not_processed', 'no_match', 'not_processed'])
        self.assertEqual([r['source_status'] for r in out['rows']], ['ok', 'null', 'empty', 'absent'])
        self.assertIsNone(out['rows'][1]['annotations'])
        self.assertEqual(out['rows'][2]['annotations'], [])
        self.assertEqual(validate_linguistic_result(out, c, expected_provider=p.describe(), expected_capability=POS), out)
        self.assertEqual(out, analyze_linguistic_corpus(c, p, capability=POS, settings={'language': 'en'}))

    def test_no_implicit_fallback_or_silent_replacement(self):
        reg = LinguisticProviderRegistry()
        p = Stub()
        reg.register(p)
        self.assertEqual(reg.resolve('fixture-linguistic', POS), p)
        with self.assertRaises(ContractError):
            reg.register(Stub(version='2'))
        with self.assertRaises(ContractError):
            reg.resolve('other', POS)
        with self.assertRaises(ContractError):
            reg.resolve('fixture-linguistic', DEP)
        p.version = '2'
        with self.assertRaises(ContractError):
            reg.resolve('fixture-linguistic', POS)
        self.assertEqual(len(reg.descriptors()), 1)

    def test_external_descriptor_denied_before_call(self):
        p = Stub(execution='external')
        with self.assertRaises(RuntimeRestrictionError):
            analyze_linguistic_corpus(corpus(), p, capability=POS)
        self.assertEqual(p.calls, 0)
        with self.assertRaises(ContractError):
            LinguisticProviderRegistry().register(p)

    def test_unsupported_capability_rejected(self):
        self.assertIn(POS, CAPABILITIES)
        p = Stub()
        for cap in (DEP, 'nlp-lab.no-such-cap@1', 'nlp-lab.pos-tag', '', None):
            with self.assertRaises(ContractError):
                analyze_linguistic_corpus(corpus(), p, capability=cap)
        self.assertEqual(p.calls, 0)

    def test_provider_must_cover_each_observed_record(self):
        class Partial(Stub):
            def analyze(self, request):
                response = super().analyze(request)
                response['records'].pop()
                return response
        with self.assertRaises(ContractError):
            analyze_linguistic_corpus(corpus(), Partial(), capability=POS)

    def test_malformed_spans_and_relation_refs_rejected(self):
        for mutation in ('bad-span', 'bad-surface', 'missing-ref', 'same-id', 'nan-score', 'dup-id'):
            class Bad(Stub):
                def analyze(self, request):
                    response = super().analyze(request)
                    row = response['records'][0]
                    if mutation == 'bad-span':
                        row['annotations'][0]['end'] = 99999
                    elif mutation == 'bad-surface':
                        row['annotations'][0]['text'] = 'unknown'
                    elif mutation == 'missing-ref':
                        row['relations'][0]['target_id'] = 'missing'
                    elif mutation == 'same-id':
                        row['relations'][0]['target_id'] = 'a1'
                    elif mutation == 'nan-score':
                        row['annotations'][0]['score'] = float('nan')
                    else:
                        row['annotations'][1]['id'] = 'a1'
                    return response
            with self.subTest(mutation=mutation), self.assertRaises(ContractError):
                analyze_linguistic_corpus(corpus(), Bad(), capability=POS)

    def test_unexpected_row_states_and_ids_rejected(self):
        for mutation in ('duplicate-id', 'wrong-hash', 'failed-with-results', 'extra-row', 'old-request'):
            class Bad(Stub):
                def analyze(self, request):
                    response = super().analyze(request)
                    if mutation == 'duplicate-id':
                        response['records'][1]['record_id'] = response['records'][0]['record_id']
                    elif mutation == 'wrong-hash':
                        response['records'][0]['text_sha256'] = 'a' * 64
                    elif mutation == 'failed-with-results':
                        response['records'][0]['status'] = 'failed'
                    elif mutation == 'extra-row':
                        response['records'].append(copy.deepcopy(response['records'][0]))
                    else:
                        response['request_sha256'] = '0'*64
                    return response
            with self.subTest(mutation=mutation), self.assertRaises(ContractError):
                analyze_linguistic_corpus(corpus(), Bad(), capability=POS)

    def test_provider_mutates_request_or_its_description(self):
        class Mutate(Stub):
            def analyze(self, request):
                response = super().analyze(request)
                request['records'][0]['text'] = 'rewritten'
                return response
        with self.assertRaises(ContractError):
            analyze_linguistic_corpus(corpus(), Mutate(), capability=POS)

        class ModelSwap(Stub):
            def analyze(self, request):
                response = super().analyze(request)
                self.version = '2'
                return response
        with self.assertRaises(ContractError):
            analyze_linguistic_corpus(corpus(), ModelSwap(), capability=POS)

    def test_tamper_detection_and_revision_binding(self):
        c, p = corpus(), Stub()
        out = analyze_linguistic_corpus(c, p, capability=POS)
        tampered = copy.deepcopy(out)
        tampered['rows'][0]['annotations'][0]['label'] = 'ALTERED'
        with self.assertRaises(ContractError):
            validate_linguistic_result(tampered, c)
        tampered['result_sha256'] = _json_digest({k: v for k, v in tampered.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            validate_linguistic_result(tampered, c, expected_provider=Stub(version='2').describe())
        stale = TextCorpus.create('source-1', [TextRecord.from_text(
            NativeTextRef('local', 'rev-a', 'u1'), '🔬 inspect valve')])
        with self.assertRaises(ContractError):
            validate_linguistic_result(out, stale)

    def test_empty_corpus_and_large_corpus_have_no_ceiling(self):
        empty = TextCorpus.create('empty', [])
        p = Stub()
        self.assertEqual(analyze_linguistic_corpus(empty, p, capability=POS)['rows'], [])
        huge = TextCorpus.create('large', [TextRecord.from_text(NativeTextRef('local', 'r', f'u{i}'), '')
                                              for i in range(10001)])
        out = analyze_linguistic_corpus(huge, p, capability=POS)
        self.assertEqual(len(out['rows']), 10001)
        validate_linguistic_result(out, huge)

    def test_settings_and_protocol_validation(self):
        for invalid in ({'x': object()}, {'x': float('inf')}, {'x': {'y': {1, 2}}}, ['not-json-object']):
            with self.subTest(invalid=repr(invalid)), self.assertRaises(ContractError):
                prepare_linguistic_request(corpus(), POS, settings=invalid)
        with self.assertRaises(ContractError):
            LinguisticProviderRegistry().register(object())


if __name__ == '__main__':
    unittest.main()
