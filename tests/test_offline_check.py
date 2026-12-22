import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch
import subprocess as subprocess_module

from nlp_lab.offline_check import run_offline_check


class OfflineTests(unittest.TestCase):
    def test_isolated_probe(self):
        result = run_offline_check()
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['violations'], [])
        self.assertEqual(len(result['checks']), 5)

    def test_cli(self):
        result = subprocess.run([sys.executable, '-m', 'nlp_lab', '--check-offline'],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertTrue(json.loads(result.stdout)['passed'])
        conflict = subprocess.run([sys.executable, '-m', 'nlp_lab', '--check-offline', '--check'],
                                  capture_output=True, text=True, timeout=20)
        self.assertNotEqual(conflict.returncode, 0)

    def test_guard_denials_in_child(self):
        code = """
from nlp_lab.offline_check import install_probe_guards
import socket, subprocess
violations = []
install_probe_guards(violations)
try:
    import torch
except ModuleNotFoundError:
    pass
else:
    raise AssertionError('optional import allowed')
try:
    socket.getaddrinfo('localhost', 80)
except PermissionError:
    pass
else:
    raise AssertionError('DNS allowed')
try:
    subprocess.run(['true'])
except PermissionError:
    pass
else:
    raise AssertionError('subprocess allowed')
assert [v['kind'] for v in violations] == ['optional_import', 'audit_event', 'audit_event'], violations
"""
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_parent_failure_is_reported(self):
        with patch('nlp_lab.offline_check.subprocess.run', side_effect=subprocess_module.TimeoutExpired('probe', 1)):
            self.assertFalse(run_offline_check()['passed'])
        with patch('nlp_lab.offline_check.subprocess.run',
                   return_value=subprocess_module.CompletedProcess([], 1, stdout='invalid')):
            self.assertFalse(run_offline_check()['passed'])
