import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from nlp_lab.contracts import ContractError
from nlp_lab.instance_scope import InstanceScope
from nlp_lab.launch_sources import launch_native_server, SCHEMA
from nlp_lab.pah_integration import runtime_adapter
from nlp_lab.process_ui import configuration_from_environment
from nlp_lab.web import shared_readiness


def get(url, path):
    with urlopen(url+path, timeout=3) as response:
        return json.load(response)


def post(url, path, data, token):
    headers = {'Content-Type':'application/json', 'Origin':url.rstrip('/')}
    if token is not None:
        headers['X-NLP-Instance-Token'] = token
    request = Request(url+path, data=json.dumps(data).encode(), headers=headers)
    with urlopen(request, timeout=3) as response:
        return json.load(response)


class InstanceScopeTests(unittest.TestCase):
    def test_identity_and_tokens(self):
        a = InstanceScope.create(instance_id='i', workspace_id='w')
        b = InstanceScope.create(instance_id='i', workspace_id='w')
        self.assertEqual(a.public(), b.public())
        self.assertTrue(a.accepts(a.request_token))
        self.assertFalse(a.accepts(b.request_token))
        self.assertFalse(a.accepts('非ASCII'))
        self.assertNotIn(a.request_token, repr(a))
        self.assertNotEqual(InstanceScope.create().workspace_id, InstanceScope.create().workspace_id)
        with self.assertRaises(ContractError):
            InstanceScope.create(workspace_id='')

    def test_supervisor_identity_binding(self):
        adapter = runtime_adapter()
        spec = adapter.process_launch_spec(context={'instance_id':'i', 'workspace_id':'w'})
        with tempfile.TemporaryDirectory() as directory:
            env = {**spec['env'], 'PAH_MODULE_INSTANCE_ID':'i',
                   'PAH_MODULE_RUNTIME_DIR':directory, 'PAH_MODULE_PORT':'1234'}
            self.assertEqual(configuration_from_environment(env)['workspace_id'], 'w')
            with self.assertRaises(ValueError):
                configuration_from_environment({**env, 'PAH_MODULE_INSTANCE_ID':'other'})

    def test_independent_workspaces_and_request_tokens(self):
        if not shared_readiness()['ready']:
            self.skipTest('Compatible local Shared UI unavailable')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'input.csv'
            path.write_text('procedure\nOpen valve.\nClose valve.\n', encoding='utf-8')
            source = {'schema':SCHEMA, 'kind':'native', 'path':str(path), 'format':'csv',
                      'columns':['procedure'], 'corpus_id':'native-workbench', 'source_id':'explicit-native'}
            first, second = runtime_adapter(), runtime_adapter()
            a = {'instance_id':'one', 'workspace_id':'workspace-a', 'nlp_lab_sources':source}
            b = {'instance_id':'two', 'workspace_id':'workspace-b', 'nlp_lab_sources':source}
            try:
                url_a = first.launch(context=a)['url']
                url_b = second.launch(context=b)['url']
                state_a, state_b = get(url_a, 'api/shell'), get(url_b, 'api/shell')
                self.assertNotEqual(state_a['instance_token'], state_b['instance_token'])
                self.assertEqual(state_a['instance']['workspace_id'], 'workspace-a')
                self.assertEqual(state_b['instance']['workspace_id'], 'workspace-b')
                self.assertFalse(first.status(context=b)['running'])
                with self.assertRaises(ContractError):
                    first.shutdown(context=b)
                original = get(url_a, 'api/corpus/profile')['corpus_sha256']
                proposal = {'source_sha256':original, 'contains':'Open'}
                for token in (None, state_b['instance_token']):
                    with self.assertRaises(HTTPError) as caught:
                        post(url_a, 'api/corpus/project', proposal, token)
                    self.assertEqual(caught.exception.code, 403)
                changed = post(url_a, 'api/corpus/project', proposal, state_a['instance_token'])
                self.assertNotEqual(changed['corpus_sha256'], original)
                self.assertEqual(get(url_b, 'api/corpus/profile')['corpus_sha256'], original)
                with self.assertRaises(ContractError):
                    first.launch(context={**a, 'workspace_id':'different'})
            finally:
                first.shutdown()
                second.shutdown()

    def test_cross_site_reads_rejected(self):
        if not shared_readiness()['ready']:
            self.skipTest('Compatible local Shared UI unavailable')
        with launch_native_server(instance_id='i', workspace_id='w') as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}/api/shell'
                with self.assertRaises(HTTPError) as caught:
                    urlopen(Request(url, headers={'Sec-Fetch-Site':'same-site'}), timeout=3)
                self.assertEqual(caught.exception.code, 403)
            finally:
                server.shutdown()
                thread.join(timeout=3)
