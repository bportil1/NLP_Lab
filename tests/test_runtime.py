"""Local runtime guard tests. No external request or installation is attempted."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nlp_lab.contracts import ContractError, EvidenceKind, ProviderDescriptor
from nlp_lab.runtime import (
    RuntimeRestrictionError, dependency_report, policy_status,
    require_local_provider, require_external_provider, require_external_acquisition,
    shared_ui_compatible,
)
from nlp_lab.web import shared_readiness
from test_native_shell import running, request

CAP = 'nlp-lab.segment@1'


def provider(execution='local'):
    return ProviderDescriptor('fixture', '1', (CAP,), EvidenceKind.DETERMINISTIC, execution=execution)


class RuntimeTests(unittest.TestCase):
    def test_local_path_does_not_require_shared_or_contact_external(self):
        with patch.dict('sys.modules', {'pah_shared': None}):
            self.assertIsNone(require_local_provider(provider(), CAP))
            with self.assertRaises(RuntimeRestrictionError):
                require_local_provider(provider('external'), CAP)
            with self.assertRaises(ContractError):
                require_local_provider(provider(), 'nlp-lab.other@1')
            with self.assertRaises(RuntimeRestrictionError):
                require_external_provider(provider(), CAP, standalone_allow_external=True)

    def test_missing_and_incompatible_policy_fail_closed(self):
        for shared in (None, SimpleNamespace(RUNTIME_POLICY_CONTRACT_VERSION=2),
                       SimpleNamespace(RUNTIME_POLICY_CONTRACT_VERSION=1)):
            with self.subTest(shared=shared), patch.dict('sys.modules', {'pah_shared': shared}):
                state = policy_status(standalone_allow_external=True)
                self.assertFalse(state['available'])
                self.assertFalse(state['base_external_permitted'])
                self.assertFalse(state['execution_authorized'])
                with self.assertRaises(RuntimeRestrictionError):
                    require_external_provider(provider('external'), CAP, standalone_allow_external=True)
                with self.assertRaises(RuntimeRestrictionError):
                    require_external_acquisition(standalone_allow_external=True)
        with self.assertRaises(TypeError):
            policy_status(standalone_allow_external='yes')

    def test_ui_version_gate(self):
        for v in ('0.4.2', '0.4.10'):
            self.assertTrue(shared_ui_compatible(v))
        for v in ('0.4.1', '0.5.0', '0.4.2rc1', None, 42):
            self.assertFalse(shared_ui_compatible(v))
        fake = SimpleNamespace(__version__='0.4.1', static_asset=lambda name: SimpleNamespace(is_file=lambda: True))
        with patch.dict('sys.modules', {'pah_shared': fake}):
            self.assertFalse(shared_readiness()['ready'])

    def test_report_exposes_mismatch_and_no_installer(self):
        with patch('nlp_lab.runtime._installed_version', return_value='0.0.0'):
            report = dependency_report()
            self.assertTrue(report['nlp_lab']['version_mismatch'])
            self.assertTrue(report['pah_shared']['version_mismatch'])
            self.assertFalse(report['automatic_installation'])
            self.assertFalse(report['analysis_ready'])

    def test_check_cli_does_not_start_server(self):
        result = subprocess.run([sys.executable, '-m', 'nlp_lab', '--check'],
                                capture_output=True, text=True, timeout=15)
        state = json.loads(result.stdout)
        self.assertEqual(state['nlp_lab']['loaded_version'], '0.0.104')
        expected = (state['pah_shared']['ui']['ready'] and state['policy']['available']
                    and not state['pah_shared']['version_mismatch'] and not state['nlp_lab']['version_mismatch'])
        self.assertEqual(result.returncode, 0 if expected else 1)
        self.assertFalse(state['automatic_installation'])

    def test_http_policy_readonly(self):
        with patch.dict(os.environ, {}, clear=True), running() as port:
            for path in ('/api/shell', '/health'):
                _, _, body = request(port, path)
                policy = json.loads(body)['policy']
                self.assertFalse(policy['base_external_permitted'])
                self.assertFalse(policy['execution_authorized'])
            self.assertEqual(request(port, '/api/shell', 'POST')[0], 501)
            self.assertNotIn('executable', json.loads(request(port, '/api/shell')[2]))


class SharedPolicyTests(unittest.TestCase):
    def setUp(self):
        try:
            from pah_shared import ExternalPolicyError, RUNTIME_POLICY_CONTRACT_VERSION
        except ImportError:
            self.skipTest('Actual Shared policy API required')
        if RUNTIME_POLICY_CONTRACT_VERSION != 1:
            self.skipTest('Compatible policy required')
        self.denied = ExternalPolicyError

    def test_standalone_permission_and_offline_overrides(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(policy_status()['base_external_permitted'])
            with self.assertRaises(self.denied):
                require_external_provider(provider('external'), CAP)
            with self.assertRaises(self.denied):
                require_external_acquisition()
            self.assertEqual(require_external_provider(provider('external'), CAP, standalone_allow_external=True)['operation'], 'application_service')
            self.assertEqual(require_external_acquisition(standalone_allow_external=True)['operation'], 'dependency_download')
            for key in ('PAH_LOCAL_ONLY', 'PIP_NO_INDEX'):
                with patch.dict(os.environ, {key: '1'}):
                    with self.assertRaises(self.denied):
                        require_external_provider(provider('external'), CAP, standalone_allow_external=True)
                    with self.assertRaises(self.denied):
                        require_external_acquisition(standalone_allow_external=True)

    def test_managed_policy_rechecked_and_launch_denial_sticky(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            policy = Path(folder) / '.pah' / 'external_communication.json'
            policy.parent.mkdir()
            revision = 'a' * 32
            def write(allow, rev):
                policy.write_text(json.dumps({'schema':'pah-external-policy@1', 'allow_external':allow, 'revision':rev}))
            write(True, revision)
            os.environ.update(PAH_HOST_INSTANCE_ID='test', PAH_EXTERNAL_POLICY_FILE=str(policy),
                              PAH_EXTERNAL_POLICY_REVISION=revision, PAH_EXTERNAL_POLICY_ALLOW='1')
            self.assertTrue(require_external_provider(provider('external'), CAP)['permitted'])
            write(False, 'b' * 32)
            with self.assertRaises(self.denied):
                require_external_provider(provider('external'), CAP, standalone_allow_external=True)
            self.assertTrue(policy_status()['policy_changed_since_launch'])
            write(True, 'c' * 32)
            os.environ['PAH_EXTERNAL_POLICY_ALLOW'] = '0'
            with self.assertRaises(self.denied):
                require_external_acquisition(standalone_allow_external=True)
            os.environ['PAH_EXTERNAL_POLICY_ALLOW'] = '1'
            policy.unlink()
            with self.assertRaises(self.denied):
                require_external_provider(provider('external'), CAP, standalone_allow_external=True)
            del os.environ['PAH_EXTERNAL_POLICY_FILE']
            with self.assertRaises(self.denied):
                require_external_acquisition(standalone_allow_external=True)
