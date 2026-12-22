import json
import os
import tempfile
import unittest
from pathlib import Path
from urllib.request import urlopen

from nlp_lab.computation_config import (ComputationConfig, SCHEMA, parse_computation_config,
    parse_config_json, config_from_composition)
from nlp_lab.contracts import ContractError
from nlp_lab.pah_integration import runtime_adapter
from nlp_lab.process_ui import configuration_from_environment
from nlp_lab.web import shell_state, create_server


def custom():
    return {'schema':SCHEMA, 'workbench_order':['experiments','corpus','modeling'],
            'initial_workbench':'modeling'}


class ComputationConfigTests(unittest.TestCase):
    def test_defaults_and_round_trip(self):
        default = parse_computation_config()
        self.assertEqual(default.initial_workbench, 'corpus')
        config = parse_computation_config(custom())
        self.assertEqual(parse_config_json(json.dumps(config.to_dict())), config)
        self.assertEqual(config.sha256, parse_computation_config(custom()).sha256)
        self.assertNotEqual(config.sha256, default.sha256)

    def test_invalid_configs(self):
        for value in ({}, {**custom(), 'schema':'unknown'}, {**custom(), 'workbench_order':[]},
                      {**custom(), 'workbench_order':['corpus','corpus']},
                      {**custom(), 'workbench_order':['unknown']},
                      {**custom(), 'initial_workbench':'semantic'},
                      {**custom(), 'allow_external':True}):
            with self.subTest(value=value), self.assertRaises(ContractError):
                parse_computation_config(value)
        for raw in ('null', '{"schema":1,"schema":2}', 'not json'):
            with self.subTest(raw=raw), self.assertRaises(ContractError):
                parse_config_json(raw)
        with self.assertRaises(ContractError):
            config_from_composition({'nlp_lab':None})

    def test_composition_isolates_sibling_settings(self):
        config = config_from_composition({'nlp_lab':custom(), 'ml_lab':{'anything':True}})
        self.assertEqual(config.to_dict(), custom())
        state = shell_state(computation_config=config)
        self.assertEqual([w['id'] for w in state['workbenches']], custom()['workbench_order'])
        self.assertEqual([w['id'] for w in state['workflow']['steps']], custom()['workbench_order'])
        self.assertEqual(state['computation_sha256'], config.sha256)

    def test_process_spec_round_trip(self):
        adapter = runtime_adapter()
        spec = adapter.process_launch_spec(context={'computation_lab':{'nlp_lab':custom()}})
        with tempfile.TemporaryDirectory() as directory:
            env = {**spec['env'], 'PAH_MODULE_INSTANCE_ID':'one',
                   'PAH_MODULE_RUNTIME_DIR':directory, 'PAH_MODULE_PORT':'12345'}
            resolved = configuration_from_environment(env)
            self.assertEqual(resolved['computation_config'].to_dict(), custom())
            with self.assertRaises(ContractError):
                configuration_from_environment({**env, 'NLP_LAB_COMPUTATION_CONFIG':'{}'})

    def test_server_and_adapter_binding(self):
        from nlp_lab.web import shared_readiness
        if not shared_readiness()['ready']:
            self.skipTest('Compatible Shared UI unavailable')
        adapter = runtime_adapter()
        context = {'computation_lab':{'nlp_lab':custom()}}
        try:
            result = adapter.launch(context=context)
            with urlopen(result['url']+'api/computation/config', timeout=3) as response:
                self.assertEqual(json.load(response)['config'], custom())
            with urlopen(result['url']+'api/workflow/rail', timeout=3) as response:
                self.assertEqual([s['id'] for s in json.load(response)['steps']], custom()['workbench_order'])
            self.assertFalse(adapter.status()['running'])
            with self.assertRaises(ContractError):
                adapter.launch()
        finally:
            adapter.shutdown()

    def test_server_rejects_invalid_config_before_binding(self):
        with self.assertRaises(ContractError):
            create_server(computation_config={'schema':'invalid'})
