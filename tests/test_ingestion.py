"""Native ingestion and actual Shared/ML owner decoder regressions."""
import copy
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nlp_lab.contracts import ContractError, ResultStatus, SharedContractUnavailable
from nlp_lab.ingestion import (ingest_native_bytes, ingest_native_file,
                               ingest_matrix_export, ingest_matrix_files)
import test_contracts as fixtures


def native(data, fmt, cols=None, **options):
    return ingest_native_bytes(data, corpus_id='c', source_id='source',
                               format=fmt, columns=cols, **options)


class NativeIngestionTests(unittest.TestCase):
    def test_native_delimited_exact_fields_and_order(self):
        action = '  check pins 1, 2; reset ⚡\r\nthen inspect\x00  '
        for fmt, delim in (('csv', ','), ('tsv', '\t')):
            with self.subTest(fmt=fmt):
                buf = StringIO(newline='')
                csv.writer(buf, delimiter=delim).writerows([
                    ['Procedure', 'Notes', 'Count'], [action, r'\N', '001'],
                    ['', r'\E', '3'], ['  ', '001', '4']])
                data = buf.getvalue().encode('utf-8')
                result = native(data, fmt, ['Notes', 'Procedure'])
                records = result.corpus.records
                self.assertEqual([r.original_text for r in records],
                                 [r'\N', action, r'\E', '', '001', '  '])
                self.assertEqual([r.status for r in records],
                                 [ResultStatus.OK] * 3 + [ResultStatus.EMPTY] + [ResultStatus.OK] * 2)
                self.assertEqual(result.raw_sha256, sha256(data).hexdigest())
                self.assertEqual(result.byte_count, len(data))
                self.assertEqual(records[1].extract(records[1].span(2, 7)), 'check')
                subset = native(data, fmt, ['Procedure'])
                self.assertEqual(subset.revision, result.revision)
                self.assertEqual(subset.corpus.records, records[1::2])
                self.assertNotEqual(native(data + b'\r\n', 'text').revision, result.revision)
                self.assertEqual(native(data, fmt, ['Notes', 'Procedure']), result)

    def test_delimited_invalid_shape_and_selection(self):
        for data, cols in (
            (b'', ['a']), (b'a,a\nx,y', ['a']), (b'a,\nx,y', ['a']),
            (b'a,b\nx', ['a']), (b'a,b\nx,y,z', ['a']),
            (b'a\n"unterminated', ['a']), (b'a\n"x"trailing', ['a']),
            (b'a\n\n', ['a']), (b'a\nx', ['b']), (b'a\nx', ['a', 'a']),
            (b'a\nx', []), (b'a\nx', None), (b'a\nx', 'a'),
        ):
            with self.subTest(data=data, cols=cols), self.assertRaises(ContractError):
                native(data, 'csv', cols)
        self.assertEqual(native(b'a,b\r\n', 'csv', ['a']).corpus.records, ())

    def test_json_object_missing_and_literal_text(self):
        rows = [{'proc': None, 'notes': ' '}, {'notes': r'\N'},
                {'proc': '', 'notes': 'x'}, {'proc': 'a; b, c\r\n⚡', 'n': 2}]
        data = json.dumps(rows).encode()
        result = native(data, 'json', ['proc', 'notes'])
        self.assertEqual([r.status for r in result.corpus.records],
                         [ResultStatus.NULL, ResultStatus.OK, ResultStatus.ABSENT, ResultStatus.OK,
                          ResultStatus.EMPTY, ResultStatus.OK, ResultStatus.OK, ResultStatus.ABSENT])
        self.assertEqual(result.corpus.records[3].original_text, r'\N')
        self.assertEqual(result.corpus.records[6].original_text, rows[3]['proc'])
        self.assertEqual(native(data, 'json', ['notes']).corpus.records, result.corpus.records[1::2])
        self.assertEqual(native(b'[]', 'json', ['a']).corpus.records, ())
        array = native(b'["a",null,""," "]', 'json')
        self.assertEqual([r.status for r in array.corpus.records],
                         [ResultStatus.OK, ResultStatus.NULL, ResultStatus.EMPTY, ResultStatus.OK])
        for data, cols in (
            (b'{"a":"x"}', ['a']), (b'[{"a":"x","a":"y"}]', ['a']),
            (b'[{"a":42}]', ['a']), (b'[{"a":false}]', ['a']),
            (b'[{"a":[]}]', ['a']), (b'["x"]', ['a']),
            (b'[{"a":NaN}]', ['a']), (b'[{"a":"x","nested":{"x":0,"x":1}}]', ['a']),
            (b'[1]', None), (b'[{"a":null}]', None), (b'["\\ud800"]', None),
            (b'["x",]', None),
        ):
            with self.subTest(data=data, cols=cols), self.assertRaises(ContractError):
                native(data, 'json', cols)

    def test_plain_text_encoding_revision_and_file_immutability(self):
        data = '\ufeffFirst\r\n  second; third ⚡\n'.encode()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'procedures.txt'
            path.write_bytes(data)
            raw = ingest_native_file(path, corpus_id='c', source_id='s', format='text')
            self.assertEqual(raw.corpus.records[0].original_text, data.decode())
            stripped = ingest_native_file(path, corpus_id='c', source_id='s',
                                          format='text', encoding='utf-8-sig')
            self.assertEqual(stripped.corpus.records[0].original_text, data.decode('utf-8-sig'))
            self.assertNotEqual(raw.revision, stripped.revision)
            path.write_bytes(data + b' ')
            changed = ingest_native_file(path, corpus_id='c', source_id='s', format='text')
            self.assertNotEqual(raw.revision, changed.revision)
            self.assertEqual(path.read_bytes(), data + b' ')
            for bad in (Path(directory), path.with_suffix('.missing')):
                with self.assertRaises(ContractError):
                    ingest_native_file(bad, corpus_id='c', source_id='s', format='text')
        self.assertEqual(native(b'', 'text').corpus.records[0].status, ResultStatus.EMPTY)
        for data, fmt, cols, opts in ((b'\xff', 'text', None, {}), (b'x', 'text', ['a'], {}),
                                     (b'x', 'auto', None, {}), ('x', 'text', None, {}),
                                     (b'x', 'text', None, {'encoding': 'ignore'})):
            with self.assertRaises(ContractError):
                native(data, fmt, cols, **opts)

    def test_no_artificial_field_or_row_limit_and_restore_parser(self):
        previous = csv.field_size_limit()
        try:
            csv.field_size_limit(128)
            long_text = '⚡ check; ' * 30000
            data = ('a\n"' + long_text + '"\n' + 'x\n' * 10001).encode()
            corpus = native(data, 'csv', ['a']).corpus
            self.assertEqual(len(corpus.records), 10002)
            self.assertEqual(corpus.records[0].original_text, long_text)
            self.assertEqual(csv.field_size_limit(), 128)
            with self.assertRaises(ContractError):
                native(b'a\n"x', 'csv', ['a'])
            self.assertEqual(csv.field_size_limit(), 128)
        finally:
            csv.field_size_limit(previous)

    def test_missing_shared_explicit_no_native_fallback(self):
        with patch.dict('sys.modules', {'pah_shared': None}):
            with self.assertRaises(SharedContractUnavailable):
                ingest_matrix_export({}, corpus_id='c', column_ids=['a'])
            self.assertEqual(native(b'a\n\\N', 'csv', ['a']).corpus.records[0].original_text, r'\N')


@unittest.skipUnless(fixtures.SHARED, 'Compatible local PAH_Shared required')
class MatrixIngestionTests(unittest.TestCase):
    def test_actual_shared_csv_tsv_and_sidecar_files(self):
        for fmt in ('csv', 'tsv'):
            with self.subTest(fmt=fmt), TemporaryDirectory() as directory:
                payload = fixtures.SharedBindingTests().export(fmt)
                before = copy.deepcopy(payload)
                opts = dict(corpus_id='m', column_ids=['procedure', 'notes'],
                            row_ids=['r3', 'r2', 'r1'])
                corpus = ingest_matrix_export(payload, **opts)
                self.assertEqual([r.status for r in corpus.records],
                                 [ResultStatus.ABSENT, ResultStatus.OK, ResultStatus.NULL,
                                  ResultStatus.ABSENT, ResultStatus.OK, ResultStatus.EMPTY])
                self.assertEqual(corpus.records[1].original_text, r'\N')
                self.assertEqual(corpus.records[4].original_text, 'Checked pins 1, 2\nreset ⚡')
                self.assertEqual(payload, before)
                self.assertEqual(corpus.selection.column_ids, ('procedure', 'notes'))
                self.assertEqual(corpus.selection.row_ids, ('r3', 'r2', 'r1'))
                path, sidecar = Path(directory) / ('data.' + fmt), Path(directory) / 'manifest.json'
                raw, manifest = payload['text'].encode(), json.dumps(payload['manifest']).encode()
                path.write_bytes(raw)
                sidecar.write_bytes(manifest)
                self.assertEqual(ingest_matrix_files(path, sidecar, **opts), corpus)
                self.assertEqual(path.read_bytes(), raw)
                self.assertEqual(sidecar.read_bytes(), manifest)
                path.write_bytes(raw.replace(b'\r\n', b'\n'))
                with self.assertRaises(ContractError):
                    ingest_matrix_files(path, sidecar, **opts)
                self.assertEqual(ingest_matrix_export(payload, corpus_id='m',
                                                      column_ids=['notes'], row_ids=[]).records, ())
                with self.assertRaises(ContractError):
                    ingest_matrix_export(payload, corpus_id='m', column_ids=['n'])

    def test_complete_decode_rejects_invalid_unselected_data_and_stale_pin(self):
        original = fixtures.SharedBindingTests().export()
        opts = dict(corpus_id='m', column_ids=['notes'], row_ids=['r1'])
        binding = ingest_matrix_export(original, **opts).selection.binding
        for mutate in (
            lambda p: p.update(text=p['text'] + 'extra'),
            lambda p: p['manifest']['missing_cells']['absent'].pop(),
            lambda p: p['manifest']['missing_cells']['null'].append([0, 0]),
            lambda p: p['manifest'].pop('null_encoding'),
            lambda p: p['manifest']['provenance']['plan']['column_ids'].reverse(),
        ):
            payload = copy.deepcopy(original)
            mutate(payload)
            with self.assertRaises(ContractError):
                ingest_matrix_export(payload, **opts)
        # Even with a matching recomputed text hash, an invalid unselected
        # integer is rejected by the actual Shared decoder.
        for suffix in ('wrong\r\n', '"unterminated\r\n', '1,extra\r\n'):
            payload = copy.deepcopy(original)
            self.assertTrue(payload['text'].endswith('1\r\n'))
            payload['text'] = payload['text'][:-3] + suffix
            payload['manifest']['sha256'] = sha256(payload['text'].encode()).hexdigest()
            with self.assertRaises(ContractError):
                ingest_matrix_export(payload, **opts)
        changed = copy.deepcopy(original)
        changed['manifest']['provenance']['plan']['source']['revision'] = 'other'
        with self.assertRaises(ContractError):
            ingest_matrix_export(changed, **opts, expected_binding=binding)

    def test_actual_ml_owner_export(self):
        try:
            from ml_lab.data import preview_owned_matrix, finalize_owned_matrix
        except ImportError as exc:
            self.skipTest(f'Local ML_Lab source/dependencies unavailable: {exc}')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'procedure.csv'
            with path.open('w', encoding='utf-8', newline='') as file:
                csv.writer(file).writerows([['Procedure', 'Notes'],
                                           ['Check, reset; then inspect ⚡', 'yes'],
                                           ['Retest\r\nnext', '']])
            original = path.read_bytes()
            preview = preview_owned_matrix(path, header_mode='present')
            ids = {c['title']: c['id'] for c in preview['columns']}
            request = dict(source=preview['source'], working_source=preview['working_source'],
                           operations=[], column_ids=[ids['Notes'], ids['Procedure']],
                           row_ids=None, format='tsv')
            payload = finalize_owned_matrix(path, request, header_mode='present')
            corpus = ingest_matrix_export(payload, corpus_id='ml', column_ids=[ids['Procedure']])
            self.assertEqual([r.original_text for r in corpus.records],
                             ['Check, reset; then inspect ⚡', 'Retest\r\nnext'])
            self.assertEqual(corpus.selection.binding.revision, preview['source']['revision'])
            self.assertEqual(path.read_bytes(), original)
