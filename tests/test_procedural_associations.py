import importlib.util
import unittest

from nlp_lab.contracts import ContractError, EvidenceKind
from nlp_lab.procedural_associations import (AssociationConfig, _pearson, _cramers_v,
    analyze_procedural_associations, validate_procedural_associations)
from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.procedures import build_procedural_artifact


class AssociationStatisticsTests(unittest.TestCase):
    def test_statistics(self):
        self.assertAlmostEqual(_pearson([(0, 1), (0, 2), (1, 3), (1, 4)]), 0.89442719)
        self.assertIsNone(_pearson([(1, 2), (1, 3)]))
        score, counts = _cramers_v([(0, 'a'), (0, 'a'), (1, 'b'), (1, 'b')])
        self.assertAlmostEqual(score, 1)
        self.assertIsNone(_cramers_v([(0, 'a'), (0, 'b')])[0])
        with self.assertRaises(ContractError):
            AssociationConfig(('x',), ('x',))


@unittest.skipUnless(importlib.util.find_spec('pah_shared'), 'Local Shared required')
class AssociationIntegrationTests(unittest.TestCase):
    def test_source_join_and_membership(self):
        import pah_shared as shared
        from nlp_lab.ml_transfer import open_ml_lab_transfer
        snapshot = {'schema_version': '1.0', 'source': {'owner': 'ml_lab', 'artifact_id': 'test', 'revision': '1'},
            'columns': [{'id': 'text', 'title': 'Text', 'kind': 'text'},
                        {'id': 'n', 'title': 'Number', 'kind': 'integer'},
                        {'id': 'c', 'title': 'Category', 'kind': 'text'}],
            'rows': [{'id': str(i), 'values': {'text': 'inspect valve' if i < 2 else 'close lid',
                      'n': i, 'c': 'x' if i < 2 else 'y'}} for i in range(4)],
            'capabilities': {'select': True, 'export': True, 'transform': True}}
        preview = shared.matrix_workbench_preview(snapshot, {'source': snapshot['source'], 'operations': [],
                                                              'page': 0, 'page_size': 1})
        payload = shared.matrix_workbench_export(snapshot, {
            'source': snapshot['source'], 'working_source': preview['working_source'], 'operations': [],
            'column_ids': ['text', 'n', 'c'], 'row_ids': None, 'format': 'tsv'},
            value_encoding=shared.MATRIX_NULL_ENCODING_SCHEMA)
        source = open_ml_lab_transfer(payload)
        corpus = source.workspace.materialize({'source': source.workspace.profile()['source'], 'column_ids': ['text']},
                                             corpus_id='test', row_ids=['3', '2', '1', '0'])
        extracted = extract_action_candidates(corpus, ActionExtractionConfig(('inspect', 'close')))
        for row in extracted['records']:
            for action in row['actions']:
                action['canonical_id'] = action['text'].split()[0]
        procedural = build_procedural_artifact(corpus, extracted['records'], producer_id='fixture',
            producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        settings = dict(text_column_id='text', config=AssociationConfig(('n',), ('c',), ('candidate',)),
                        procedure_membership=tuple((r.record_id, 'p' if r.reference.row_id in ('0', '1') else 'q')
                                                   for r in corpus.records))
        result = analyze_procedural_associations(source, corpus, procedural, **settings)
        pair = next(a for a in result['associations'] if a['feature_id'] == 'inspect'
                    and a['measure'] == 'presence' and a['variable_id'] == 'c')
        self.assertEqual(pair['n'], 4)
        self.assertAlmostEqual(pair['score'], 1)
        self.assertTrue(any(a['feature_kind'] == 'procedure' for a in result['associations']))
        validate_procedural_associations(result, source, corpus, procedural, **settings)
        result['associations'][0]['n'] = 100
        with self.assertRaises(ContractError):
            validate_procedural_associations(result, source, corpus, procedural, **settings)
