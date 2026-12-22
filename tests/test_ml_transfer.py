"""Explicit ML owner replay and publication using actual local source APIs."""
import copy
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nlp_lab.contracts import ContractError, ResultStatus
from nlp_lab.ml_transfer import (MLLabUnavailable, MLTransferPublicationError,
                                 open_ml_lab_transfer, open_ml_lab_transfer_files,
                                 preview_ml_lab_transfer, ml_lab_transfer_request,
                                 finalize_ml_lab_transfer, publish_ml_lab_transfer)
import test_contracts as fixtures


class OptionalOwnerTests(unittest.TestCase):
    def test_optional_import_fails_without_acquisition(self):
        with patch.dict('sys.modules', {'ml_lab': None}):
            with self.assertRaises(MLLabUnavailable):
                preview_ml_lab_transfer('never-read.csv', header_mode='present')

    def test_cli_requires_explicit_source_header_and_columns(self):
        for args, expected in (
            (['--ml-source', 'never-read.csv'], 'requires --ml-header-mode'),
            (['--ml-column', 'A'], 'require --ml-source'),
            (['--ml-source', 'never-read.csv', '--ml-header-mode', 'present',
              '--ml-all-columns', '--check'], 'does not open matrix data'),
            (['--ml-source', 'never-read.csv', '--matrix', 'other.csv',
              '--manifest', 'other.json'], 'Choose one explicit import source'),
        ):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, '-m', 'nlp_lab', *args],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stderr)


@unittest.skipUnless(fixtures.SHARED, 'Actual local Shared source required')
class PortableMLTransferTests(unittest.TestCase):
    def test_portable_transfer_without_ml_import_and_independent_manifest(self):
        with patch.dict('sys.modules', {'ml_lab': None}), TemporaryDirectory() as directory:
            payload = fixtures.SharedBindingTests().export('tsv')
            payload['manifest']['predictor_metadata_ids'] = ['notes']
            original = copy.deepcopy(payload)
            transfer = open_ml_lab_transfer(payload)
            self.assertEqual(transfer.payload(), original)
            payload['manifest']['predictor_metadata_ids'].clear()
            self.assertEqual(transfer.payload(), original)
            exposed = transfer.payload()
            exposed['manifest']['row_ids'].reverse()
            self.assertEqual(transfer.payload(), original)
            table, sidecar = Path(directory)/'matrix.tsv', Path(directory)/'matrix.tsv.matrix.json'
            table.write_bytes(original['text'].encode())
            sidecar.write_text(json.dumps(original['manifest']), encoding='utf-8')
            reopened = open_ml_lab_transfer_files(table, sidecar, expected_binding=transfer.binding)
            corpus = reopened.workspace.materialize({'source': reopened.workspace.profile()['source'],
                                                     'column_ids': ['procedure', 'notes']},
                                                    corpus_id='c', row_ids=['r3','r2','r1'])
            self.assertEqual([r.status for r in corpus.records],
                             [ResultStatus.ABSENT, ResultStatus.OK, ResultStatus.NULL,
                              ResultStatus.ABSENT, ResultStatus.OK, ResultStatus.EMPTY])
            self.assertEqual(corpus.records[1].original_text, r'\N')
            self.assertEqual(reopened.binding, transfer.binding)
            self.assertEqual(reopened.payload()['manifest'], original['manifest'])

    def test_wrong_owner_preview_subset_and_changed_binding_rejected(self):
        payload = fixtures.SharedBindingTests().export()
        transfer = open_ml_lab_transfer(payload)
        for change in (
            lambda p: p['manifest']['provenance']['plan']['source'].update(owner='other'),
            lambda p: p['manifest']['provenance']['plan'].update(row_ids=p['manifest']['row_ids']),
            lambda p: p.update(text=p['text'] + 'bad'),
        ):
            changed = copy.deepcopy(payload)
            change(changed)
            with self.assertRaises(ContractError):
                open_ml_lab_transfer(changed)
        with self.assertRaises(ContractError):
            open_ml_lab_transfer(fixtures.SharedBindingTests().export('tsv'),
                                 expected_binding=transfer.binding)
        with self.assertRaises(ContractError):
            open_ml_lab_transfer({'schema': 'pah-shared.matrix-workbench-preview@1', 'rows': []})


def _owner_available():
    try:
        from ml_lab.data import preview_owned_matrix, finalize_owned_matrix, register_owned_matrix
        return fixtures.SHARED
    except ImportError:
        return False


@unittest.skipUnless(_owner_available(), 'Actual local ML_Lab and Shared sources/dependencies required')
class LiveMLTransferTests(unittest.TestCase):
    def source(self, root, count=103):
        path = root / 'procedures.csv'
        with path.open('w', encoding='utf-8', newline='') as file:
            csv.writer(file).writerows([['Procedure', 'Notes', 'identifier'],
                *[('Check pins 1, 2; reset ⚡\r\nthen inspect' if i == 0 else 'retest',
                   r'\N' if i == 0 else '', f'{i:05d}') for i in range(count)]])
        return path

    def test_owner_replays_layout_full_rows_and_preserves_procedure_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.source(root)
            original = path.read_bytes()
            header = {'header_mode': 'present'}
            initial = preview_ml_lab_transfer(path, **header)
            self.assertLess(len(initial['rows']), 103)
            ids = {c['title']: c['id'] for c in initial['columns']}
            ops = [{'op':'set_cells', 'edits':[{'row_id':initial['rows'][1]['id'],
                                              'column_id':ids['Notes'], 'value':None}]}]
            working = preview_ml_lab_transfer(path, request={'source': initial['source'],
                                                'operations': ops, 'page': 0, 'page_size': 1}, **header)
            for fmt in ('csv', 'tsv'):
                q = ml_lab_transfer_request(working, column_ids=[ids['Notes'], ids['Procedure']],
                                            format=fmt)
                transfer = finalize_ml_lab_transfer(path, q, **header)
                manifest = transfer.payload()['manifest']
                self.assertEqual(manifest['provenance']['plan']['operations'], ops)
                self.assertEqual(manifest['provenance']['plan']['source'], initial['source'])
                self.assertEqual([c['id'] for c in manifest['columns']], q['column_ids'])
                self.assertEqual(len(manifest['row_ids']), 103)
                corpus = transfer.workspace.materialize({'source':transfer.workspace.profile()['source'],
                                                         'column_ids':[ids['Procedure'],ids['Notes']]},
                                                        corpus_id='full')
                self.assertEqual(len(corpus.records), 206)
                self.assertEqual(corpus.records[0].original_text, 'Check pins 1, 2; reset ⚡\r\nthen inspect')
                self.assertEqual(corpus.records[1].original_text, r'\N')
                self.assertEqual(corpus.records[3].status, ResultStatus.NULL)
                self.assertEqual(corpus.records[5].status, ResultStatus.EMPTY)
                self.assertEqual(corpus.selection.binding.revision, initial['source']['revision'])
                self.assertEqual(path.read_bytes(), original)
                self.assertFalse((root/'analysis').exists())

    def test_stale_source_and_forged_request_rejected_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.source(root, 3)
            header = {'header_mode':'present'}
            p = preview_ml_lab_transfer(path, **header)
            ids = [c['id'] for c in p['columns']]
            q = ml_lab_transfer_request(p, column_ids=ids)
            transfer = finalize_ml_lab_transfer(path, q, **header)
            for request in (dict(q, row_ids=[p['rows'][0]['id']]), dict(q, text='forged'),
                            dict(q, working_source=dict(q['working_source'], revision='wrong'))):
                with self.assertRaises(ContractError):
                    publish_ml_lab_transfer(path, request, project_root=root, **header)
                self.assertFalse((root/'analysis').exists())
            other = ml_lab_transfer_request(p, column_ids=ids, format='csv')
            with self.assertRaises(ContractError):
                publish_ml_lab_transfer(path, other, project_root=root, expected_binding=transfer.binding, **header)
            self.assertFalse((root/'analysis').exists())
            path.write_bytes(path.read_bytes()+b'retest,,123\r\n')
            with self.assertRaises(ContractError):
                finalize_ml_lab_transfer(path, q, **header)
            with self.assertRaises(ContractError):
                publish_ml_lab_transfer(path, q, project_root=root, **header)
            self.assertFalse((root/'analysis').exists())

    def test_explicit_project_publication_reopen_and_registered_source_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.source(root, 3)
            original = path.read_bytes()
            header = {'header_mode':'present'}
            p = preview_ml_lab_transfer(path, **header)
            ids = [c['id'] for c in p['columns']]
            q = ml_lab_transfer_request(p, column_ids=ids)
            transfer = finalize_ml_lab_transfer(path, q, **header)
            first = publish_ml_lab_transfer(path, q, project_root=root,
                                            expected_binding=transfer.binding, **header)
            receipt = first.receipt()
            table, manifest = Path(receipt['path']), Path(receipt['manifest_path'])
            self.assertTrue(table.is_relative_to(root/'analysis/data/derived'))
            lineage = Path(str(table)+'.provenance.json')
            self.assertEqual(sha256(manifest.read_bytes()).hexdigest(), first.matrix_manifest_sha256)
            self.assertEqual(sha256(lineage.read_bytes()).hexdigest(), first.provenance_sha256)
            self.assertEqual(first.transfer.binding, transfer.binding)
            first_bytes = {f: f.read_bytes() for f in (table,manifest,lineage)}
            # Portable replay needs only Shared; no ML_Lab import.
            with patch.dict('sys.modules', {'ml_lab':None}):
                self.assertEqual(open_ml_lab_transfer_files(table, manifest,
                                                             expected_binding=transfer.binding).payload(),
                                 transfer.payload())
            second = publish_ml_lab_transfer(path,q,project_root=root,**header)
            self.assertNotEqual(second.receipt()['path'], receipt['path'])
            self.assertEqual({f:f.read_bytes() for f in first_bytes}, first_bytes)
            self.assertEqual(path.read_bytes(), original)
            # Re-finalizing the registered file uses its *own* ML_Lab identity,
            # not the parent export label, while retaining stable row IDs.
            registered = preview_ml_lab_transfer(table, **header)
            request = ml_lab_transfer_request(registered, column_ids=ids)
            derived = finalize_ml_lab_transfer(table, request, **header)
            self.assertNotEqual(derived.binding.artifact_id, transfer.binding.artifact_id)
            self.assertEqual(derived.workspace.available.row_ids, transfer.workspace.available.row_ids)

    def test_publication_verification_failure_retains_receipt_and_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.source(root, 2)
            p = preview_ml_lab_transfer(path, header_mode='present')
            request = ml_lab_transfer_request(p, column_ids=[p['columns'][0]['id']])
            with patch('nlp_lab.ml_transfer.open_ml_lab_transfer_files',
                       side_effect=ContractError('simulated downstream verification failure')):
                with self.assertRaises(MLTransferPublicationError) as caught:
                    publish_ml_lab_transfer(path, request, project_root=root, header_mode='present')
            self.assertTrue(Path(caught.exception.receipt['path']).is_file())
            self.assertTrue(Path(caught.exception.receipt['manifest_path']).is_file())

    def test_cli_adapter_uses_exact_titles_and_no_implicit_publication(self):
        from nlp_lab.launch_sources import sources_from_args, open_launch_sources
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.source(root, 3)
            args = SimpleNamespace(native_file=None, matrix=None, ml_source=str(path), ml_header_mode='present', ml_collection_manifest=None,
                                  ml_all_columns=False, ml_column=['Notes','Procedure'],
                                  ml_format=None, ml_publish_project=None)
            transfer = open_launch_sources(sources_from_args(args)).transfer
            self.assertEqual([c['title'] for c in transfer.workspace.profile()['columns']], ['Notes','Procedure'])
            self.assertFalse((root/'analysis').exists())
            args.ml_column = ['Nonexistent']
            with self.assertRaises(ContractError):
                open_launch_sources(sources_from_args(args))

    @unittest.skipUnless(sys.platform != 'win32', 'POSIX subprocess pipe polling required')
    def test_cli_launches_loopback_with_actual_owner_transfer(self):
        import http.client
        import select
        from urllib.parse import urlsplit
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.source(root, 3)
            process = subprocess.Popen([sys.executable, '-m', 'nlp_lab', '--ml-source', str(path),
                                        '--ml-header-mode', 'present', '--ml-column', 'Procedure'],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                ready, _, _ = select.select([process.stdout], [], [], 15)
                self.assertTrue(ready, 'CLI did not print its local URL')
                line = process.stdout.readline()
                self.assertTrue(line.startswith('NLP_Lab: http://127.0.0.1:'), line)
                port = urlsplit(line.split(' ',1)[1].strip()).port
                connection = http.client.HTTPConnection('127.0.0.1',port,timeout=5)
                try:
                    connection.request('GET','/api/matrix/profile')
                    result = connection.getresponse()
                    self.assertEqual(result.status,200)
                    profile = json.loads(result.read())
                    self.assertEqual(profile['binding']['owner'],'ml_lab')
                    self.assertEqual(len(profile['profile']['columns']),1)
                    self.assertEqual(profile['profile']['columns'][0]['title'],'Procedure')
                    self.assertEqual(profile['profile']['coverage']['row_count'],3)
                finally:
                    connection.close()
                self.assertFalse((root/'analysis').exists())
            finally:
                process.terminate()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=5)
