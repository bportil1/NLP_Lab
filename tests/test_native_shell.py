"""Loopback and optional real-browser acceptance; never install test dependencies."""
from contextlib import contextmanager
import http.client
import json
import shutil
import threading
import unittest
from unittest.mock import patch

from nlp_lab.web import create_server, shared_readiness, SHARED_ASSETS, WORKBENCHES


@contextmanager
def running():
    with create_server() as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(port, path, method='GET', headers=None):
    with_connection = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    try:
        with_connection.request(method, path, headers=headers or {})
        response = with_connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        with_connection.close()


class NativeShellTests(unittest.TestCase):
    def test_local_shell_read_only(self):
        with running() as port:
            code, headers, body = request(port, '/')
            self.assertEqual(code, 200)
            self.assertIn(b'workbench-rail', body)
            self.assertIn("frame-ancestors 'none'", headers['Content-Security-Policy'])
            code, _, body = request(port, '/api/shell')
            state = json.loads(body)
            self.assertEqual(code, 200)
            self.assertFalse(state['analysis_ready'])
            self.assertIsNone(state['active_dataset'])
            self.assertEqual(len(state['workbenches']), len(WORKBENCHES))
            self.assertEqual(state['workbenches'][0]['status'], 'Available')
            self.assertEqual(next(w['status'] for w in state['workbenches'] if w['id'] == 'linguistic'), 'Available')
            self.assertTrue(all(w['status'] == 'Planned' for w in state['workbenches'] if w['id'] not in ('corpus', 'linguistic', 'procedural', 'modeling', 'experiments')))
            self.assertEqual(request(port, '/static/app.mjs', 'HEAD')[2], b'')
            self.assertEqual(request(port, '/api/shell', 'POST')[0], 501)
            for path in ['/static/../web.py', '/shared/../../README.md', '/static/%2e%2e/web.py', '/unknown']:
                self.assertEqual(request(port, path)[0], 404)
            self.assertEqual(request(port, '/', headers={'Host': 'untrusted.example'})[0], 403)

    def test_missing_shared_diagnosed(self):
        with patch.dict('sys.modules', {'pah_shared': None}):
            self.assertFalse(shared_readiness()['ready'])
            with running() as port:
                code, _, data = request(port, '/health')
                self.assertEqual(code, 503)
                self.assertFalse(json.loads(data)['shell_ready'])
                self.assertEqual(request(port, '/shared/lab_workflow_rail.mjs')[0], 503)

    def test_shared_assets_are_exact(self):
        if not shared_readiness()['ready']:
            self.skipTest('LCF-01 Shared assets unavailable')
        from pah_shared import static_asset
        with running() as port:
            self.assertEqual(request(port, '/health')[0], 200)
            for name in SHARED_ASSETS:
                code, _, body = request(port, '/shared/' + name)
                self.assertEqual(code, 200)
                self.assertEqual(body, static_asset(name).read_bytes())

    def test_actual_shared_browser(self):
        if not shared_readiness()['ready']:
            self.skipTest('LCF-01 Shared assets unavailable')
        try:
            from playwright.sync_api import Error, sync_playwright
        except ImportError:
            self.skipTest('Existing Playwright required')
        executable = shutil.which('chromium') or shutil.which('chromium-browser')
        if not executable:
            self.skipTest('Existing Chromium required; no downloads')
        with running() as port, sync_playwright() as p:
            browser = p.chromium.launch(executable_path=executable, args=['--no-sandbox'])
            try:
                page = browser.new_page(viewport={'width': 1200, 'height': 800})
                errors, external = [], []
                page.on('pageerror', lambda error: errors.append(str(error)))
                def local_only(route):
                    if route.request.url.startswith(f'http://127.0.0.1:{port}/'):
                        route.continue_()
                    else:
                        external.append(route.request.url)
                        route.abort()
                page.route('**/*', local_only)
                try:
                    page.goto(f'http://127.0.0.1:{port}/')
                except Error as exc:
                    if 'ERR_BLOCKED_BY_ADMINISTRATOR' in str(exc):
                        self.skipTest('Browser policy blocks loopback navigation; live browser acceptance pending')
                    raise
                page.locator('#workspace').wait_for(state='visible')
                self.assertEqual(page.locator('.lab-step-button').count(), len(WORKBENCHES))
                self.assertEqual(page.locator('.ps-table tbody tr').count(), len(WORKBENCHES))
                for key, label, _, _ in WORKBENCHES:
                    page.locator(f'[data-step-id="{key}"]').click()
                    self.assertEqual(page.locator('#workbench-title').inner_text(), label)
                    self.assertEqual(page.locator('[aria-current="step"]').get_attribute('data-step-id'), key)
                    if key == 'linguistic':
                        self.assertIn('Choose a record', page.locator('#workbench-status').inner_text())
                    elif key == 'experiments':
                        self.assertIn('Prepare, validate', page.locator('#workbench-status').inner_text())
                    elif key == 'modeling':
                        self.assertIn('Configure explicit targets', page.locator('#workbench-status').inner_text())
                    else:
                        self.assertIn('No analytical engine', page.locator('#workbench-status').inner_text())
                page.get_by_role('button', name='Collapse workflow rail').click()
                self.assertIn('collapsed', page.locator('#workbench-rail').get_attribute('class'))
                page.get_by_role('button', name='Expand workflow rail').click()
                page.get_by_role('searchbox', name='Search table').fill('Procedural')
                self.assertEqual(page.locator('.ps-table tbody tr').count(), 1)
                self.assertIn('Procedural Analysis', page.locator('.ps-table tbody tr').inner_text())
                page.set_viewport_size({'width': 600, 'height': 800})
                self.assertTrue(page.locator('#workbench-title').is_visible())
                self.assertEqual(errors, [])
                self.assertEqual(external, [])
            finally:
                browser.close()

    def test_browser_missing_shared(self):
        try:
            from playwright.sync_api import Error, sync_playwright
        except ImportError:
            self.skipTest('Existing Playwright required')
        executable = shutil.which('chromium') or shutil.which('chromium-browser')
        if not executable:
            self.skipTest('Existing Chromium required; no downloads')
        with patch.dict('sys.modules', {'pah_shared': None}), running() as port, sync_playwright() as p:
            browser = p.chromium.launch(executable_path=executable, args=['--no-sandbox'])
            try:
                page = browser.new_page()
                try:
                    page.goto(f'http://127.0.0.1:{port}/')
                except Error as exc:
                    if 'ERR_BLOCKED_BY_ADMINISTRATOR' in str(exc):
                        self.skipTest('Browser policy blocks loopback navigation; live browser acceptance pending')
                    raise
                page.get_by_role('alert').wait_for()
                self.assertIn('PAH_Shared unavailable', page.get_by_role('alert').inner_text())
                self.assertFalse(page.locator('#workspace').is_visible())
            finally:
                browser.close()
