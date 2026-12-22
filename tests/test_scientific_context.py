from dataclasses import asdict
import json
import tempfile
import unittest
from urllib.request import urlopen

from nlp_lab.contracts import ContractError, _json_digest
from nlp_lab.corpus_workspace import open_corpus_workspace
from nlp_lab.scientific_context import (SCHEMA, parse_scientific_context, parse_context_json,
    context_status, bind_scientific_artifact, validate_scientific_binding)
from nlp_lab.pah_integration import runtime_adapter
from nlp_lab.process_ui import configuration_from_environment
from test_count_vectorization import corpus


def declaration(c):
    return {'schema':SCHEMA, 'project':{'id':'project-1','label':'Study project'},
        'dataset':{'id':'dataset-1','revision':'r1','corpus_sha256':c.corpus_sha256,
                   'selection_sha256':c.selection.selection_sha256 if c.selection else None,
                   'matrix_binding':asdict(c.selection.binding) if c.selection else None},
        'science':{'study_id':'study-1','objectives':['Compare procedures'],
                   'variables':[{'id':'outcome','role':'outcome','description':'Observed outcome'}]}}


def report(c):
    body = {'schema':'nlp-lab.resource-benchmark@1', 'corpus_sha256':c.corpus_sha256}
    return {**body, 'result_sha256':_json_digest(body)}


class ScientificContextTests(unittest.TestCase):
    def test_context_status_and_immutable_declaration(self):
        c = corpus('open','close')
        view = open_corpus_workspace(c).full_view()
        value = declaration(c)
        context = parse_scientific_context(value)
        value['project']['label'] = 'changed'
        self.assertEqual(context.to_dict()['project']['label'], 'Study project')
        self.assertEqual(context_status(context)['status'], 'corpus_required')
        self.assertEqual(context_status(context, view)['status'], 'matched')
        other = open_corpus_workspace(corpus('different')).full_view()
        self.assertEqual(context_status(context, other)['status'], 'mismatch')
        self.assertEqual(context_status(None, view)['status'], 'unconfigured')
        project_only = declaration(c)
        project_only['dataset'] = None
        self.assertEqual(context_status(project_only, view)['status'], 'project_only')

    def test_receipt_pins_context_source_and_artifact(self):
        c = corpus('open','close')
        view = open_corpus_workspace(c).full_view()
        context = declaration(c)
        artifact = report(c)
        receipt = bind_scientific_artifact(context, view, artifact)
        validate_scientific_binding(receipt, context, view, artifact)
        changed = declaration(c)
        changed['science']['study_id'] = 'different'
        with self.assertRaises(ContractError):
            validate_scientific_binding(receipt, changed, view, artifact)
        with self.assertRaises(ContractError):
            bind_scientific_artifact(context, view, report(corpus('other')))
        artifact['corpus_sha256'] = 'a'*64
        with self.assertRaises(ContractError):
            bind_scientific_artifact(context, view, artifact)

    def test_invalid_declarations(self):
        c = corpus('x')
        for change in ('schema','role','duplicate','digest'):
            value = declaration(c)
            if change == 'schema': value['schema'] = 'other'
            if change == 'role': value['science']['variables'][0]['role'] = 'invented'
            if change == 'duplicate': value['science']['variables'] *= 2
            if change == 'digest': value['dataset']['corpus_sha256'] = 'bad'
            with self.subTest(change=change), self.assertRaises(ContractError):
                parse_scientific_context(value)
        with self.assertRaises(ContractError):
            parse_context_json('{"schema":1,"schema":2}')

    def test_process_and_adapter_context(self):
        c = corpus('one')
        context = declaration(c)
        adapter = runtime_adapter()
        spec = adapter.process_launch_spec(context={'scientific_context':context})
        with tempfile.TemporaryDirectory() as directory:
            config = configuration_from_environment({**spec['env'], 'PAH_MODULE_INSTANCE_ID':'one',
                'PAH_MODULE_RUNTIME_DIR':directory, 'PAH_MODULE_PORT':'1234'})
            self.assertEqual(config['scientific_context'].to_dict(), context)
        from nlp_lab.web import shared_readiness
        if not shared_readiness()['ready']:
            self.skipTest('Local Shared UI unavailable')
        try:
            url = adapter.launch(context={'scientific_context':context})['url']
            with urlopen(url+'api/scientific-context', timeout=3) as response:
                self.assertEqual(json.load(response)['status'], 'corpus_required')
            with self.assertRaises(ContractError):
                adapter.launch()
        finally:
            adapter.shutdown()
