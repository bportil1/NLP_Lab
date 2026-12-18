"""Actual Shared consumer tests; no external requests or package acquisition."""
from contextlib import contextmanager
import copy
from hashlib import sha256
import http.client
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from nlp_lab.contracts import ContractError, ResultStatus, SharedContractUnavailable
from nlp_lab.ingestion import ingest_matrix_export
from nlp_lab.matrix_selection import open_matrix_text_workspace, open_matrix_text_files
from nlp_lab.web import create_server
import test_contracts as fixtures


def layout(workspace, columns):
    return {'source': workspace.profile()['source'], 'column_ids': columns}


@contextmanager
def running(workspace=None):
    with create_server(matrix_workspace=workspace) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(port, path, *, method='GET', data=None, headers=None):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        connection.request(method, path, body=data, headers=headers or {})
        response = connection.getresponse()
        return response.status, json.loads(response.read()) if response.getheader('Content-Type', '').startswith('application/json') else None
    finally:
        connection.close()


class MatrixUnavailableTests(unittest.TestCase):
    def test_missing_shared_does_not_fallback(self):
        with patch.dict('sys.modules', {'pah_shared': None}):
            with self.assertRaises(SharedContractUnavailable):
                open_matrix_text_workspace({})

    def test_no_implicit_open_and_cli_requires_pair(self):
        with running() as port:
            self.assertEqual(request(port, '/api/matrix/profile')[0], 404)
            self.assertEqual(request(port, '/api/matrix/selection', method='POST',
                                     data='{}', headers={'Origin': f'http://127.0.0.1:{port}',
                                                         'Content-Type': 'application/json'})[0], 404)
        result = subprocess.run([sys.executable, '-m', 'nlp_lab', '--matrix', 'never-read.csv'],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn('must be supplied together', result.stderr)
        result = subprocess.run([sys.executable, '-m', 'nlp_lab', '--check',
                                 '--matrix', 'never-read.csv', '--manifest', 'never-read.json'],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn('does not open matrix data', result.stderr)


@unittest.skipUnless(fixtures.SHARED, 'Compatible actual Shared source required')
class SharedMatrixSelectionTests(unittest.TestCase):
    def test_profile_and_selection_reuse_actual_shared_contract(self):
        for fmt in ('csv', 'tsv'):
            payload = fixtures.SharedBindingTests().export(fmt)
            original = copy.deepcopy(payload)
            workspace = open_matrix_text_workspace(payload)
            profile = workspace.profile()
            self.assertEqual(profile['schema'], 'pah-shared.matrix-column-profile@1')
            self.assertEqual(profile['coverage'], {'scope': 'complete', 'row_count': 3})
            self.assertEqual(profile['capabilities'], {'select': True, 'export': False})
            self.assertEqual([c['column_id'] for c in profile['columns']], ['notes', 'procedure'])
            procedure = profile['columns'][1]
            self.assertEqual((procedure['absent_count'], procedure['null_count'],
                              procedure['non_missing_count']), (1, 1, 1))
            selected = workspace.materialize(layout(workspace, ['procedure', 'notes']),
                                             corpus_id='c', row_ids=['r3', 'r2', 'r1'])
            direct = ingest_matrix_export(payload, corpus_id='c', column_ids=['procedure', 'notes'],
                                          row_ids=['r3', 'r2', 'r1'])
            self.assertEqual(selected, direct)
            self.assertEqual([r.status for r in selected.records], [
                ResultStatus.ABSENT, ResultStatus.OK, ResultStatus.NULL,
                ResultStatus.ABSENT, ResultStatus.OK, ResultStatus.EMPTY])
            self.assertEqual(payload, original)
            self.assertEqual(workspace.materialize(layout(workspace, ['notes']),
                                                   corpus_id='c', row_ids=[]).records, ())
            self.assertEqual(workspace.materialize(layout(workspace, ['notes']),
                                                   corpus_id='c').selection.row_ids,
                             ('r1', 'r2', 'r3'))
            # Detached profile and caller export mutations do not affect the opened revision.
            profile['source']['revision'] = 'changed'
            profile['columns'].clear()
            payload['manifest']['row_ids'].reverse()
            self.assertEqual(workspace.materialize(layout(workspace, ['procedure', 'notes']),
                                                   corpus_id='c', row_ids=['r3','r2','r1']), direct)

    def test_reject_numeric_duplicate_unknown_and_stale_proposals(self):
        payload = fixtures.SharedBindingTests().export()
        workspace = open_matrix_text_workspace(payload)
        for cols in (['n'], ['unknown'], ['notes','notes'], [], 'notes'):
            with self.subTest(cols=cols), self.assertRaises(ContractError):
                workspace.materialize(layout(workspace, cols), corpus_id='c')
        for rows in (['unknown'], ['r1','r1'], 'r1'):
            with self.assertRaises(ContractError):
                workspace.materialize(layout(workspace, ['notes']), corpus_id='c', row_ids=rows)
        with self.assertRaises(ContractError):
            workspace.materialize(dict(layout(workspace, ['notes']), raw_rows=[]), corpus_id='c')
        # Same original source, different export format => distinct profile revision.
        different = open_matrix_text_workspace(fixtures.SharedBindingTests().export('tsv'))
        with self.assertRaises(ContractError):
            different.materialize(layout(workspace, ['notes']), corpus_id='c')
        with self.assertRaises(ContractError):
            open_matrix_text_workspace(fixtures.SharedBindingTests().export('tsv'),
                                       expected_binding=workspace.available.binding)

    def test_no_text_export_is_explicitly_unavailable(self):
        import pah_shared as shared
        snapshot = {'schema_version': '1.0',
                    'source': {'owner': 'ml_lab', 'artifact_id': 'numeric', 'revision': '1'},
                    'columns': [{'id': 'n', 'kind': 'integer', 'title': 'Count'}],
                    'rows': [{'id': 'r', 'values': {'n': 1}}],
                    'capabilities': {'select': True, 'transform': True, 'export': True}}
        preview = shared.matrix_workbench_preview(snapshot, {'source': snapshot['source'],
                          'operations': [], 'page': 0, 'page_size': 1})
        payload = shared.matrix_workbench_export(snapshot, {
            'source': snapshot['source'], 'working_source': preview['working_source'],
            'operations': [], 'column_ids': ['n'], 'row_ids': None, 'format': 'csv'},
            value_encoding=shared.MATRIX_NULL_ENCODING_SCHEMA)
        with self.assertRaisesRegex(ContractError, 'no visible text columns'):
            open_matrix_text_workspace(payload)

    def test_invalid_unselected_column_fails_before_profile_and_local_pair(self):
        payload = fixtures.SharedBindingTests().export()
        changed = copy.deepcopy(payload)
        changed['text'] = changed['text'][:-3] + 'bad\r\n'
        changed['manifest']['sha256'] = sha256(changed['text'].encode()).hexdigest()
        with self.assertRaises(ContractError):
            open_matrix_text_workspace(changed)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'matrix.csv'
            manifest = Path(directory) / 'manifest.json'
            raw = payload['text'].encode()
            sidecar = json.dumps(payload['manifest']).encode()
            path.write_bytes(raw)
            manifest.write_bytes(sidecar)
            workspace = open_matrix_text_files(path, manifest)
            self.assertEqual(workspace.profile(), open_matrix_text_workspace(payload).profile())
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(manifest.read_bytes(), sidecar)

    def test_actual_shared_javascript_layout_proposal(self):
        node = shutil.which('node')
        if not node:
            self.skipTest('Existing Node runtime required; no installation')
        from pah_shared import static_asset
        workspace = open_matrix_text_workspace(fixtures.SharedBindingTests().export())
        script = """
import {createMatrixColumnSelection} from LOCAL_MODULE;
const data = JSON.parse(process.argv[1]);
const model = createMatrixColumnSelection(data);
model.select(model.order(), false);
model.select(['notes', 'procedure']);
model.setOrder(['procedure', 'notes']);
console.log(JSON.stringify(model.layout()));
""".replace('LOCAL_MODULE', json.dumps(Path(static_asset('matrix_inspector.mjs')).as_uri()))
        result = subprocess.run([node, '--input-type=module', '-e', script,
                                 json.dumps(workspace.profile())], capture_output=True, text=True,
                                timeout=20, check=True)
        proposal = json.loads(result.stdout)
        corpus = workspace.materialize(proposal, corpus_id='c')
        self.assertEqual(corpus.selection.column_ids, ('procedure', 'notes'))

    def test_loopback_endpoint_stateless_and_origin_checked(self):
        workspace = open_matrix_text_workspace(fixtures.SharedBindingTests().export())
        with running(workspace) as port:
            status, data = request(port, '/api/matrix/profile')
            self.assertEqual(status, 200)
            self.assertEqual(data['profile'], workspace.profile())
            self.assertNotIn('rows', data['profile'])
            self.assertEqual(data['binding']['manifest_sha256'], workspace.available.binding.manifest_sha256)
            self.assertTrue(request(port, '/api/shell')[1]['matrix_open'])
            proposal = layout(workspace, ['procedure'])
            body = json.dumps(proposal)
            headers = {'Origin': f'http://127.0.0.1:{port}', 'Content-Type': 'application/json'}
            for bad in ({}, dict(headers, Origin='http://example.invalid'),
                        dict(headers, Host='example.invalid')):
                self.assertEqual(request(port, '/api/matrix/selection', method='POST',
                                         data=body, headers=bad)[0], 403)
            status, result = request(port, '/api/matrix/selection', method='POST',
                                     data=body, headers=headers)
            self.assertEqual(status, 200)
            corpus = workspace.materialize(proposal, corpus_id='matrix-selection')
            self.assertEqual(result['corpus_sha256'], corpus.corpus_sha256)
            self.assertEqual(result['record_count'], 3)
            self.assertEqual(result['states'], {'ok': 1, 'null': 1, 'absent': 1})
            self.assertNotIn('records', result)
            self.assertEqual(request(port, '/api/matrix/selection', method='POST',
                                     data=json.dumps(layout(workspace, ['n'])), headers=headers)[0], 400)
            self.assertEqual(request(port, '/api/matrix/selection', method='POST',
                                     data='{"source":{},"source":{},"column_ids":["notes"]}',
                                     headers=headers)[0], 400)
            self.assertEqual(request(port, '/api/matrix/selection', method='POST',
                                     data=body, headers=headers)[1], result)
            self.assertIsNone(request(port, '/api/shell')[1]['active_dataset'])
            self.assertEqual(request(port, '/api/matrix/profile')[1]['profile'], workspace.profile())

    def test_actual_ml_lab_export_profile_and_selection(self):
        try:
            from ml_lab.data import preview_owned_matrix, finalize_owned_matrix
        except ImportError as exc:
            self.skipTest(f'Local ML_Lab source/dependencies unavailable: {exc}')
        import csv
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'procedure.csv'
            with path.open('w', encoding='utf-8', newline='') as file:
                csv.writer(file).writerows([['Procedure', 'Notes'],
                                          ['Check pins 1, 2; reset ⚡', 'observed'],
                                          ['Retest\r\nthen inspect', '']])
            original = path.read_bytes()
            preview = preview_owned_matrix(path, header_mode='present')
            ids = {c['title']: c['id'] for c in preview['columns']}
            request = dict(source=preview['source'], working_source=preview['working_source'],
                           operations=[], column_ids=[ids['Notes'], ids['Procedure']],
                           row_ids=None, format='csv')
            payload = finalize_owned_matrix(path, request, header_mode='present')
            workspace = open_matrix_text_workspace(payload)
            corpus = workspace.materialize(layout(workspace, [ids['Procedure']]), corpus_id='ml')
            self.assertEqual([r.original_text for r in corpus.records],
                             ['Check pins 1, 2; reset ⚡', 'Retest\r\nthen inspect'])
            self.assertEqual(corpus.selection.binding.revision, preview['source']['revision'])
            self.assertEqual(path.read_bytes(), original)

    def test_browser_column_selection(self):
        """Optional real browser acceptance; no browser acquisition or override."""
        try:
            from playwright.sync_api import Error, sync_playwright
        except ImportError:
            self.skipTest('Existing Playwright required')
        executable = shutil.which('chromium') or shutil.which('chromium-browser')
        if not executable:
            self.skipTest('Existing Chromium required')
        workspace = open_matrix_text_workspace(fixtures.SharedBindingTests().export())
        with running(workspace) as port, sync_playwright() as p:
            try:
                browser = p.chromium.launch(executable_path=executable, args=['--no-sandbox'])
            except Error as exc:
                if 'not found' in str(exc):
                    self.skipTest('Local Chromium executable unavailable')
                raise
            try:
                page = browser.new_page()
                try:
                    page.goto(f'http://127.0.0.1:{port}/')
                except Error as exc:
                    if 'ERR_BLOCKED_BY_ADMINISTRATOR' in str(exc):
                        self.skipTest('Browser policy blocks loopback navigation')
                    raise
                page.locator('#matrix-inspector input[type=checkbox]').first.wait_for()
                self.assertEqual(page.locator('#matrix-inspector input[type=checkbox]').count(), 2)
                page.get_by_role('checkbox', name='Select Procedure (procedure)').check()
                page.get_by_role('button', name='Use proposed column layout').click()
                page.wait_for_function("document.querySelector('#matrix-result').textContent.includes('3 text units')")
                self.assertIn('Not saved.', page.locator('#matrix-result').inner_text())
                page.locator('[data-step-id="preprocessing"]').click()
                self.assertFalse(page.locator('#matrix-selection').is_visible())
                page.locator('[data-step-id="corpus"]').click()
                self.assertTrue(page.locator('#matrix-selection').is_visible())
                self.assertIn('3 text units', page.locator('#matrix-result').inner_text())
            finally:
                browser.close()
