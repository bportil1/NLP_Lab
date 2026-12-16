"""Boundary tests; optional real-source exchange tests never install anything."""
import copy
from hashlib import sha256
import unittest

from nlp_lab.contracts import (
    ContractError, MatrixTextBinding, TextSelection, SourceSpan, ResultStatus,
    EvidenceKind, ProviderDescriptor, MethodProvenance, NLPArtifactDescriptor,
    bind_matrix_text_selection, SharedContractUnavailable,
)

try:
    import pah_shared as shared
    SHARED = all(hasattr(shared, name) for name in (
        'matrix_workbench_export', 'matrix_workbench_preview', 'MATRIX_NULL_ENCODING_SCHEMA',
        'MATRIX_TRANSFORM_PLAN_SCHEMA', 'matrix_null_encoding', 'validate_snapshot'))
except ImportError:
    SHARED = False


def digest(value):
    return sha256(value.encode('utf-8')).hexdigest()


def selection():
    return TextSelection(MatrixTextBinding('ml_lab', 'artifact', 'r1', digest('text'), digest('manifest')),
                         ['procedure', 'notes'], ['r2', 'r1'])


def provider():
    return ProviderDescriptor('fixture', '1', ('nlp-lab.segment@1',), EvidenceKind.DETERMINISTIC)


class ContractTests(unittest.TestCase):
    def test_identity_and_order(self):
        s = selection()
        self.assertNotEqual(s.selection_sha256, TextSelection(s.binding, s.column_ids, ['r1', 'r2']).selection_sha256)
        self.assertNotEqual(s.cell('r1', 'procedure'), s.cell('r1', 'notes'))
        self.assertEqual(s.row_ids, ('r2', 'r1'))
        self.assertEqual(TextSelection(s.binding, ['procedure'], []).row_ids, ())
        for cols, rows in [([], ['r1']), (['a', 'a'], ['r1']), (['a'], ['r1', 'r1']), ('a', ['r1'])]:
            with self.subTest(cols=cols, rows=rows), self.assertRaises(ContractError):
                TextSelection(s.binding, cols, rows)
        with self.assertRaises(ContractError):
            s.cell('unknown', 'procedure')

    def test_unicode_offsets_and_original_text_pin(self):
        text = '⚡, pins 1, 2\r\nreset 🛠'
        start = text.index('reset')
        span = SourceSpan(selection().cell('r1', 'procedure'), start, len(text), digest(text))
        self.assertEqual(span.extract(text), 'reset 🛠')
        for changed in (text.replace('\r\n', '\n'), text + ' ', ''):
            with self.assertRaises(ContractError):
                span.extract(changed)
        for start, end in [(True, 2), (-1, 1), (1, 1), (2, 1)]:
            with self.assertRaises(ContractError):
                SourceSpan(span.cell, start, end, digest(text))
        with self.assertRaises(ContractError):
            SourceSpan(span.cell, 0, len(text)+1, digest(text)).extract(text)

    def test_result_states_distinct(self):
        self.assertEqual(len({ResultStatus.ABSENT, ResultStatus.NULL, ResultStatus.EMPTY,
                              ResultStatus.NO_MATCH, ResultStatus.FAILED, ResultStatus.AMBIGUOUS,
                              ResultStatus.NOT_PROCESSED}), 7)

    def test_provider_metadata_not_authority(self):
        p = provider()
        self.assertEqual(p.execution, 'local')
        with self.assertRaises(ContractError):
            p.require_capability('nlp-lab.segment@2')
        for kwargs in ({'capabilities': ['unversioned']}, {'execution': 'auto'}, {'model_id': 'model'},
                       {'model_sha256': digest('model')}, {'evidence_kind': 'confidence'}):
            args = dict(provider_id='p', provider_version='1', capabilities=['nlp-lab.segment@1'],
                        evidence_kind=EvidenceKind.STATISTICAL)
            args.update(kwargs)
            with self.assertRaises(ContractError):
                ProviderDescriptor(**args)

    def test_method_configuration_pinned(self):
        settings = {'separators': [',', ';'], 'flag': True}
        method = MethodProvenance.create(provider(), 'nlp-lab.segment@1', settings)
        settings['separators'].clear()
        self.assertEqual(method.settings_json, '{"flag":true,"separators":[",",";"]}')
        for settings in ({'x': float('nan')}, {1: 'x'}, {'x': (1, 2)}):
            with self.assertRaises(ContractError):
                MethodProvenance.create(provider(), 'nlp-lab.segment@1', settings)
        with self.assertRaises(ContractError):
            MethodProvenance.create(provider(), 'nlp-lab.segment@2', {})
        with self.assertRaises(ContractError):
            MethodProvenance(provider(), 'nlp-lab.segment@1', '{"a":1,"a":2}')

    def test_derived_artifact_pin(self):
        s = selection()
        artifact = NLPArtifactDescriptor('output', '1', 'linked_annotations', s.selection_sha256,
                                         MethodProvenance.create(provider(), 'nlp-lab.segment@1', {}), digest('result'))
        artifact.verify_binding(s, b'result')
        with self.assertRaises(ContractError):
            artifact.verify_binding(s, b'other')
        with self.assertRaises(ContractError):
            artifact.verify_binding(TextSelection(s.binding, s.column_ids, ['r1']), b'result')

    @unittest.skipIf(SHARED, 'Shared available: real-source tests cover dependency')
    def test_missing_shared_fails_explicitly(self):
        with self.assertRaises(SharedContractUnavailable):
            bind_matrix_text_selection({}, column_ids=['a'])


@unittest.skipUnless(SHARED, 'Compatible local PAH_Shared source required; no acquisition')
class SharedBindingTests(unittest.TestCase):
    def export(self, fmt='csv'):
        snapshot = {'schema_version': '1.0', 'source': {'owner': 'ml_lab', 'artifact_id': 'a', 'revision': '1'},
                    'columns': [{'id': 'procedure', 'title': 'Procedure', 'kind': 'text'},
                                {'id': 'notes', 'title': 'Notes', 'kind': 'text'},
                                {'id': 'n', 'title': 'Count', 'kind': 'integer'}],
                    'rows': [{'id': 'r1', 'values': {'procedure': 'Checked pins 1, 2\nreset ⚡', 'notes': '', 'n': 2}},
                             {'id': 'r2', 'values': {'procedure': None, 'n': 0}},
                             {'id': 'r3', 'values': {'notes': r'\N', 'n': 1}}],
                    'capabilities': {'select': True, 'export': True, 'transform': True}}
        p = shared.matrix_workbench_preview(snapshot, {'source': snapshot['source'], 'operations': [], 'page': 0, 'page_size': 1})
        request = {'source': snapshot['source'], 'working_source': p['working_source'], 'operations': [],
                   'column_ids': ['notes', 'procedure', 'n'], 'row_ids': None, 'format': fmt}
        return shared.matrix_workbench_export(snapshot, request, value_encoding=shared.MATRIX_NULL_ENCODING_SCHEMA)

    def test_real_shared_export_and_selection(self):
        for fmt in ('csv', 'tsv'):
            with self.subTest(fmt=fmt):
                payload = self.export(fmt)
                before = copy.deepcopy(payload)
                s = bind_matrix_text_selection(payload, column_ids=['procedure', 'notes'], row_ids=['r3', 'r1'])
                self.assertEqual(s.row_ids, ('r3', 'r1'))
                self.assertEqual(s.column_ids, ('procedure', 'notes'))
                self.assertEqual(s.binding.revision, '1')
                self.assertEqual(payload, before)
                self.assertEqual(bind_matrix_text_selection(payload, column_ids=['notes'], expected_binding=s.binding).row_ids,
                                 ('r1', 'r2', 'r3'))

    def test_tampering_and_stale_selection(self):
        payload = self.export()
        binding = bind_matrix_text_selection(payload, column_ids=['notes']).binding
        for mutate in (lambda p: p.update(text=p['text']+'x'),
                       lambda p: p['manifest']['row_ids'].__setitem__(1, 'r1'),
                       lambda p: p['manifest']['provenance']['plan']['column_ids'].reverse(),
                       lambda p: p['manifest'].pop('null_encoding'),
                       lambda p: p['manifest']['provenance']['plan']['source'].update(revision='2'),
                       lambda p: p['manifest'].update(predictor_metadata_ids=['notes'])):
            changed = copy.deepcopy(payload); mutate(changed)
            with self.assertRaises(ContractError):
                bind_matrix_text_selection(changed, column_ids=['notes'], expected_binding=binding)
        for cols, rows in [(['n'], None), (['unknown'], None), (['notes'], ['unknown'])]:
            with self.assertRaises(ContractError):
                bind_matrix_text_selection(payload, column_ids=cols, row_ids=rows)
        with self.assertRaises(ContractError):
            bind_matrix_text_selection({'text': payload['text']}, column_ids=['notes'])

    def test_no_implicit_corpus_decode(self):
        # Metadata binding is not full content validation: the next ingestion
        # stage MUST decode and reject malformed rows even with a valid hash.
        payload = self.export(); payload['text'] = 'malformed\n'
        payload['manifest']['sha256'] = digest(payload['text'])
        s = bind_matrix_text_selection(payload, column_ids=['notes'])
        self.assertEqual(s.row_ids, ('r1', 'r2', 'r3'))
        import csv
        from io import StringIO
        with self.assertRaises(shared.TableContractError):
            shared.decode_matrix_delimited_records(csv.reader(StringIO(payload['text'])), payload['manifest'])


@unittest.skipUnless(SHARED, 'Compatible local PAH_Shared source required')
class MLOwnerBindingTests(unittest.TestCase):
    def test_actual_ml_owner_export(self):
        try:
            from ml_lab.data import preview_owned_matrix, finalize_owned_matrix
            from ml_lab.data.matrix_exchange import decode_working_matrix_export
        except ImportError as exc:
            self.skipTest(f'Local ML_Lab source or dependencies unavailable: {exc}')
        import csv
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'procedure.csv'
            with path.open('w', encoding='utf-8', newline='') as file:
                csv.writer(file).writerows([['Procedure', 'Notes'],
                    ['Check pins 1, 2; reset ⚡', 'observed'], ['Retest\nthen inspect', '']])
            original = path.read_bytes()
            preview = preview_owned_matrix(path, header_mode='present')
            ids = {c['title']: c['id'] for c in preview['columns']}
            req = dict(source=preview['source'], working_source=preview['working_source'],
                       operations=[], column_ids=[ids['Notes'], ids['Procedure']], row_ids=None, format='tsv')
            payload = finalize_owned_matrix(path, req, header_mode='present')
            decoded = decode_working_matrix_export(payload)
            binding = bind_matrix_text_selection(payload, column_ids=[ids['Procedure']])
            self.assertEqual(binding.row_ids, tuple(r['id'] for r in decoded['rows']))
            self.assertEqual(binding.binding.revision, preview['source']['revision'])
            text = decoded['rows'][0]['values'][ids['Procedure']]
            self.assertEqual(text, 'Check pins 1, 2; reset ⚡')
            span = SourceSpan(binding.cell(binding.row_ids[0], ids['Procedure']), text.index('reset'), len(text), digest(text))
            self.assertEqual(span.extract(text), 'reset ⚡')
            self.assertEqual(path.read_bytes(), original)
