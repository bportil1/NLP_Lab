import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import URLError
from urllib.request import urlopen

from nlp_lab.contracts import ContractError
from nlp_lab.launch_sources import (SCHEMA, parse_launch_sources, sources_sha256,
                                    open_launch_sources)
from nlp_lab.pah_integration import runtime_adapter
from nlp_lab.process_ui import configuration_from_environment
from nlp_lab.web import shared_readiness


def native(path):
    return {'schema':SCHEMA, 'kind':'native', 'path':str(path), 'format':'text',
            'columns':None, 'corpus_id':'native-workbench', 'source_id':'explicit-native'}


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def read_json(url):
    with urlopen(url, timeout=2) as response:
        return json.load(response)


def await_server(process, url):
    until = time.monotonic() + 12
    while time.monotonic() < until:
        if process.poll() is not None:
            raise AssertionError(process.stderr.read().decode())
        try:
            return read_json(url+'api/corpus/profile')
        except (URLError, TimeoutError, ConnectionError):
            time.sleep(.05)
    raise AssertionError('Local server did not start')


class LaunchParityTests(unittest.TestCase):
    def test_parse_does_not_open_sources(self):
        source = native('/does/not/exist')
        parsed = parse_launch_sources(source)
        self.assertEqual(parsed['path'], '/does/not/exist')
        with self.assertRaises(ContractError):
            open_launch_sources(parsed)
        with self.assertRaises(ContractError):
            parse_launch_sources({**source, 'publish_project':'anything'})
        self.assertEqual(sources_sha256(source), sources_sha256(parsed))

    def test_supervisor_round_trip(self):
        source = native('/does/not/exist')
        spec = runtime_adapter().process_launch_spec(context={'nlp_lab_sources':source})
        with tempfile.TemporaryDirectory() as directory:
            config = configuration_from_environment({**spec['env'], 'PAH_MODULE_INSTANCE_ID':'test',
                'PAH_MODULE_RUNTIME_DIR':directory, 'PAH_MODULE_PORT':'1234'})
        self.assertEqual(config['sources'], parse_launch_sources(source))

    def test_matrix_and_ml_owner_sources(self):
        import test_contracts as fixtures
        if not fixtures.SHARED:
            self.skipTest('Local Shared matrix APIs unavailable')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = fixtures.SharedBindingTests().export('tsv')
            table, manifest = root/'matrix.tsv', root/'manifest.json'
            table.write_bytes(payload['text'].encode('utf-8'))
            manifest.write_text(json.dumps(payload['manifest']), encoding='utf-8')
            source = {'schema':SCHEMA, 'kind':'matrix', 'path':str(table), 'manifest':str(manifest)}
            opened = open_launch_sources(source)
            self.assertEqual(opened.transfer.payload(), payload)
            try:
                from ml_lab import data
                if not callable(getattr(data, 'preview_owned_matrix', None)):
                    return
            except ImportError:
                return
            table = root/'native.csv'
            table.write_text('procedure,value\nOpen valve,1\nClose valve,2\n', encoding='utf-8')
            source = {'schema':SCHEMA, 'kind':'ml_lab', 'path':str(table), 'header_mode':'present',
                      'collection_manifest':None, 'columns':['procedure'], 'all_columns':False, 'format':'tsv'}
            opened = open_launch_sources(source)
            self.assertIsNotNone(opened.transfer)
            self.assertIsNone(opened.publication_receipt)

    def test_standalone_hosted_and_supervised_parity(self):
        if not shared_readiness()['ready']:
            self.skipTest('Compatible local PAH_Shared unavailable')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'input.txt'
            path.write_text('Open the valve. Close it.\n', encoding='utf-8')
            source = native(path)
            adapter = runtime_adapter()
            context = {'nlp_lab_sources':source}
            processes = []
            try:
                hosted = adapter.launch(context=context)['url']
                expected = read_json(hosted+'api/corpus/profile')
                expected_rail = read_json(hosted+'api/workflow/rail')
                port = free_port()
                standalone = subprocess.Popen([sys.executable, '-m', 'nlp_lab', '--port', str(port),
                    '--native-file', str(path), '--native-format', 'text'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                processes.append(standalone)
                url = f'http://127.0.0.1:{port}/'
                self.assertEqual(await_server(standalone, url), expected)
                self.assertEqual(read_json(url+'api/workflow/rail'), expected_rail)
                spec = adapter.process_launch_spec(context=context)
                port = free_port()
                env = {**os.environ, **spec['env'], 'PAH_MODULE_INSTANCE_ID':'test-instance',
                       'PAH_MODULE_RUNTIME_DIR':directory, 'PAH_MODULE_PORT':str(port)}
                supervised = subprocess.Popen(spec['command'], env=env, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.PIPE)
                processes.append(supervised)
                url = f'http://127.0.0.1:{port}/'
                self.assertEqual(await_server(supervised, url), expected)
                self.assertEqual(read_json(url+'api/computation/config'), read_json(hosted+'api/computation/config'))
                self.assertEqual(read_json(url+'api/scientific-context'), read_json(hosted+'api/scientific-context'))
            finally:
                adapter.shutdown()
                for process in processes:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    process.stderr.close()
