"""NLP-04F explicit domain entity provider and structural validation."""
import copy
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.domain_entities import (
    DOMAIN_NER_CAPABILITY, LocalDomainEntityProvider,
    recognize_domain_entities, validate_domain_entity_result,
)
from nlp_lab.linguistic_providers import LinguisticProviderRegistry


def corpus():
    return TextCorpus.create('domain-text', [
        TextRecord.from_text(NativeTextRef('native', 'v1', 'a'),
                             '🔧 Replace the PSU; record ERR-204; inspect power supply.'),
        TextRecord(NativeTextRef('native', 'v1', 'b'), ResultStatus.NULL),
        TextRecord.from_text(NativeTextRef('native', 'v1', 'c'), ''),
        TextRecord(NativeTextRef('native', 'v1', 'd'), ResultStatus.ABSENT),
    ])


def provider():
    return LocalDomainEntityProvider(entity_types={
        'COMPONENT': {'PSU': 'power-supply', 'power supply': 'power-supply'},
        'FAULT_CODE': {},
    }, code_rules={
        'FAULT_CODE': {'prefix': 'ERR-', 'min_digits': 2, 'max_digits': 6},
    })


def resign(artifact):
    artifact['result_sha256'] = _json_digest({k: v for k, v in artifact.items()
                                              if k != 'result_sha256'})
    return artifact


class DomainNERTests(unittest.TestCase):
    def setUp(self):
        self.c = corpus()
        self.p = provider()

    def test_emoji_offsets_typed_aliases_and_canonical_synonyms(self):
        result = recognize_domain_entities(self.c, self.p)
        anns = result['rows'][0]['annotations']
        self.assertEqual([(a['text'], a['label'], a['attributes']['canonical_id']) for a in anns], [
            ('PSU', 'DOMAIN_COMPONENT', 'power-supply'),
            ('ERR-204', 'DOMAIN_FAULT_CODE', 'ERR-204'),
            ('power supply', 'DOMAIN_COMPONENT', 'power-supply'),
        ])
        for ann in anns:
            self.assertEqual(self.c.records[0].original_text[ann['start']:ann['end']], ann['text'])
            self.assertEqual(ann['attributes']['interpretation'], 'deterministic_candidate')
            self.assertNotIn('score', ann)
        self.assertEqual(validate_domain_entity_result(result, self.c, expected_provider=self.p.describe()), result)

    def test_absent_null_empty_and_unmatched_are_distinct(self):
        rows = recognize_domain_entities(self.c, self.p)['rows']
        self.assertEqual([r['analysis_status'] for r in rows],
                         ['ok', 'not_processed', 'no_match', 'not_processed'])
        self.assertIsNone(rows[1]['annotations'])
        self.assertIsNone(rows[3]['relations'])
        self.assertEqual(rows[2]['annotations'], [])

    def test_explicit_type_selection_never_activates_other_type(self):
        result = recognize_domain_entities(self.c, self.p,
                                           settings={'entity_types': ['FAULT_CODE']})
        self.assertEqual([a['label'] for a in result['rows'][0]['annotations']],
                         ['DOMAIN_FAULT_CODE'])
        self.assertEqual(recognize_domain_entities(
            self.c, self.p, settings={'entity_types': []})['rows'][0]['analysis_status'], 'no_match')

    def test_case_boundaries_and_non_inferred_entities(self):
        c = TextCorpus.create('boundaries', [TextRecord.from_text(
            NativeTextRef('native', 'v1', 'a'), 'xPSU PSU psu PSU9 ERR-203 ERR-20A xERR-10')])
        result = recognize_domain_entities(c, self.p)
        self.assertEqual([a['text'] for a in result['rows'][0]['annotations']],
                         ['PSU', 'psu', 'ERR-203'])
        p = LocalDomainEntityProvider(entity_types={'COMPONENT': {'PSU': 'psu'}},
                                      case_sensitive=True)
        self.assertEqual([a['text'] for a in recognize_domain_entities(c, p)['rows'][0]['annotations']],
                         ['PSU'])

    def test_overlapping_aliases_choose_leftmost_longest(self):
        c = TextCorpus.create('longest', [TextRecord.from_text(
            NativeTextRef('native', 'v1', 'a'), 'test station is a station; station two')])
        p = LocalDomainEntityProvider(entity_types={
            'LOCATION': {'station': 'station', 'test station': 'test-station'},
        })
        anns = recognize_domain_entities(c, p)['rows'][0]['annotations']
        self.assertEqual([a['text'] for a in anns], ['test station', 'station', 'station'])

    def test_numeric_codes_validate_caller_bounds_without_truncation(self):
        c = TextCorpus.create('codes', [TextRecord.from_text(
            NativeTextRef('native', 'v1', 'a'), 'ERR-1 ERR-23 ERR-1234567 ERR-0002 ERR-45X')])
        anns = recognize_domain_entities(c, self.p)['rows'][0]['annotations']
        self.assertEqual([a['text'] for a in anns], ['ERR-23', 'ERR-0002'])
        self.assertEqual(anns[1]['attributes']['canonical_id'], 'ERR-0002')

    def test_bad_taxonomies_and_code_rules_rejected(self):
        bad = (
            {}, {'bad label': {}}, {'9PART': {}}, {'PART': ['PSU']},
            {'PART': {'': 'part'}}, {'PART': {'PSU': ''}},
            {'PART': {'PSU': 'part'}, 'SECOND': {'psu': 'part2'}},
        )
        for entry in bad:
            with self.subTest(entry=entry), self.assertRaises(ContractError):
                LocalDomainEntityProvider(entity_types=entry)
        bad_rules = (
            {'CODE': {'prefix': '', 'min_digits': 1, 'max_digits': 3}},
            {'CODE': {'prefix': 'ERR-', 'min_digits': 0, 'max_digits': 3}},
            {'CODE': {'prefix': 'ERR-', 'min_digits': 4, 'max_digits': 3}},
            {'CODE': {'prefix': 'ERR-', 'min_digits': True, 'max_digits': 3}},
            {'CODE': {'prefix': 'ERR-', 'min_digits': 1, 'max_digits': 3, 'other': 1}},
            {'WRONG': {'prefix': 'ERR-', 'min_digits': 1, 'max_digits': 3}},
        )
        for rules in bad_rules:
            with self.subTest(rules=rules), self.assertRaises(ContractError):
                LocalDomainEntityProvider(entity_types={'CODE': {}}, code_rules=rules)
        with self.assertRaises(ContractError):
            LocalDomainEntityProvider(entity_types={'PART': {}}, case_sensitive='false')
        with self.assertRaises(ContractError):
            LocalDomainEntityProvider(entity_types={'PART': {}, 'CODE': {}}, code_rules={
                'PART': {'prefix': 'ERR-', 'min_digits': 1, 'max_digits': 2},
                'CODE': {'prefix': 'err-', 'min_digits': 1, 'max_digits': 2},
            })

    def test_settings_errors_do_not_auto_fallback(self):
        for opts in ({'language': None}, {'entity_types': 'COMPONENT'},
                     {'entity_types': ['COMPONENT', 'COMPONENT']},
                     {'entity_types': ['UNKNOWN']}, {'other': True}):
            with self.subTest(opts=opts), self.assertRaises(ContractError):
                recognize_domain_entities(self.c, self.p, settings=opts)
        unsupported = recognize_domain_entities(self.c, self.p, settings={'language': 'de'})
        self.assertEqual([r['analysis_status'] for r in unsupported['rows']],
                         ['unsupported', 'not_processed', 'unsupported', 'not_processed'])
        validate_domain_entity_result(unsupported, self.c)

    def test_registry_descriptor_and_model_pin(self):
        registry = LinguisticProviderRegistry()
        registry.register(self.p)
        self.assertIs(registry.resolve(self.p.describe().provider_id, DOMAIN_NER_CAPABILITY), self.p)
        artifact = recognize_domain_entities(self.c, self.p)
        changed = LocalDomainEntityProvider(entity_types={'COMPONENT': {'PSU': 'other'}})
        with self.assertRaisesRegex(ContractError, 'revision'):
            validate_domain_entity_result(artifact, self.c, expected_provider=changed.describe())
        with self.assertRaises(ContractError):
            registry.register(changed)

    def test_tampered_annotated_type_attributes_and_overlap_rejected(self):
        original = recognize_domain_entities(self.c, self.p, settings={
            'entity_types': ['COMPONENT', 'FAULT_CODE']})
        for name in ('label', 'canonical', 'evidence', 'relation', 'overlap', 'selected', 'empty_ok'):
            with self.subTest(name=name):
                bad = copy.deepcopy(original)
                anns = bad['rows'][0]['annotations']
                if name == 'label':
                    anns[0]['label'] = 'PERSON'
                elif name == 'canonical':
                    anns[0]['attributes']['canonical_id'] = ''
                elif name == 'evidence':
                    anns[0]['attributes']['evidence'] = 'trained_model'
                elif name == 'relation':
                    bad['rows'][0]['relations'].append({
                        'source_id': anns[0]['id'], 'target_id': anns[1]['id'], 'label': 'related'})
                elif name == 'overlap':
                    anns[1]['start'] = anns[0]['start']
                    anns[1]['text'] = self.c.records[0].original_text[anns[1]['start']:anns[1]['end']]
                elif name == 'selected':
                    bad['method']['settings_json'] = '{"entity_types":["FAULT_CODE"]}'
                elif name == 'empty_ok':
                    anns.clear()
                with self.assertRaises(ContractError):
                    validate_domain_entity_result(resign(bad), self.c)

    def test_source_revision_and_determinism(self):
        self.assertEqual(recognize_domain_entities(self.c, self.p),
                         recognize_domain_entities(self.c, self.p))
        other = TextCorpus.create('different', list(self.c.records))
        with self.assertRaisesRegex(ContractError, 'revision'):
            validate_domain_entity_result(recognize_domain_entities(self.c, self.p), other)

    def test_input_dictionaries_are_copied(self):
        types = {'PART': {'PSU': 'power-supply'}}
        p = LocalDomainEntityProvider(entity_types=types)
        before = p.describe()
        types['PART']['PSU'] = 'tampered'
        types['PART']['NEW'] = 'new'
        self.assertEqual(before, p.describe())
        self.assertEqual(p._types['PART'], {'PSU': 'power-supply'})

    def test_stress_over_ten_thousand_entities_without_cap(self):
        c = TextCorpus.create('stress', [TextRecord.from_text(
            NativeTextRef('native', 'r1', 'x'), ' '.join(['PSU'] * 10007))])
        p = LocalDomainEntityProvider(entity_types={'COMPONENT': {'PSU': 'part'}})
        result = recognize_domain_entities(c, p)
        self.assertEqual(len(result['rows'][0]['annotations']), 10007)
        validate_domain_entity_result(result, c)


if __name__ == '__main__':
    unittest.main()
