import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nlp_lab import __version__
from nlp_lab.contracts import ContractError
from nlp_lab.pah_integration import (CAPABILITIES, capability_descriptors, module_manifest,
                                     runtime_adapter)
from nlp_lab.process_ui import configuration_from_environment


class NativeRegistrationTests(unittest.TestCase):
    def test_manifest_is_detached_and_local(self):
        manifest = module_manifest()
        self.assertEqual(manifest['module_id'], 'nlp_lab')
        self.assertEqual(manifest['version'], __version__)
        self.assertEqual(len(manifest['capabilities']), len(set(manifest['capabilities'])))
        self.assertEqual(manifest['capabilities'], [d['id'] for d in capability_descriptors()])
        json.dumps(manifest, allow_nan=False)
        manifest['capabilities'].clear()
        self.assertTrue(module_manifest()['capabilities'])

    def test_declared_modules_exist(self):
        import importlib.util
        for _, _, module in CAPABILITIES:
            with self.subTest(module=module):
                self.assertIsNotNone(importlib.util.find_spec(module))

    def test_cli_manifest_without_optional_dependencies(self):
        result = subprocess.run([sys.executable, '-m', 'nlp_lab', '--module-manifest'],
                                text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout), module_manifest())

    def test_entry_points_declared(self):
        project = (Path(__file__).resolve().parents[1]/'pyproject.toml').read_text()
        self.assertIn('nlp_lab = "nlp_lab.pah_integration:module_manifest"', project)
        self.assertIn('nlp_lab = "nlp_lab.pah_integration:runtime_adapter"', project)

    def test_process_spec_and_environment(self):
        adapter = runtime_adapter()
        spec = adapter.process_launch_spec(context={'project_root':'/local/project'})
        self.assertEqual(spec['command'], [sys.executable, '-m', 'nlp_lab.process_ui'])
        self.assertEqual(spec['env']['NLP_LAB_PROJECT_ROOT'], '/local/project')
        with tempfile.TemporaryDirectory() as directory:
            env = {'PAH_MODULE_INSTANCE_ID':'instance:1', 'PAH_MODULE_RUNTIME_DIR':directory,
                   'PAH_MODULE_PORT':'12345', **spec['env']}
            config = configuration_from_environment(env)
            self.assertEqual(config['port'], 12345)
            self.assertEqual(config['project_root'], '/local/project')
            for key in ('PAH_MODULE_INSTANCE_ID', 'PAH_MODULE_RUNTIME_DIR', 'PAH_MODULE_PORT'):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    configuration_from_environment({k:v for k,v in env.items() if k != key})

    def test_invalid_bindings_rejected(self):
        adapter = runtime_adapter()
        for context in ({'host':'0.0.0.0'}, {'ports':{'nlp_lab':-1}},
                        {'ports':{'nlp_lab':True}}, {'ports':[]}):
            with self.subTest(context=context), self.assertRaises(ContractError):
                adapter.process_launch_spec(context=context)
        self.assertEqual(adapter.artifacts(), ())

    def test_missing_shared_blocks_launch(self):
        with patch('nlp_lab.web.shared_readiness', return_value={'ready':False, 'message':'missing'}):
            adapter = runtime_adapter()
            self.assertFalse(adapter.status()['launchable'])
            with self.assertRaisesRegex(RuntimeError, 'missing'):
                adapter.launch()

    def test_independent_native_servers(self):
        from nlp_lab.web import shared_readiness
        if not shared_readiness()['ready']:
            self.skipTest('Compatible local PAH_Shared UI unavailable')
        first, second = runtime_adapter(), runtime_adapter()
        try:
            a = first.launch(context={'project_root':'one'})
            b = second.launch(context={'project_root':'two'})
            self.assertNotEqual(a['url'], b['url'])
            self.assertTrue(first.status(context={'project_root':'one'})['running'])
            self.assertFalse(first.status(context={'project_root':'two'})['running'])
            with self.assertRaises(ContractError):
                first.launch(context={'project_root':'two'})
            self.assertEqual(first.launch(context={'project_root':'one'})['url'], a['url'])
        finally:
            first.shutdown()
            second.shutdown()
        self.assertFalse(first.status()['running'])
