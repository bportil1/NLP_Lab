"""NLP-07Q procedural workbench composition and source-bound shell routes."""
import copy
import json
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedural_workbench import (run_procedural_workbench, review_procedural_workbench,
    validate_workbench, export_workbench_ml)
from nlp_lab.procedural_routes import handle_procedural
from nlp_lab.web import create_server
import test_contracts as fixtures


def config():
    return {'verbs': ['inspect', 'reset'], 'terms': [
        {'canonical_id': 'inspect', 'label': 'Inspect', 'aliases': ['inspect']},
        {'canonical_id': 'reset', 'label': 'Reset', 'aliases': ['reset']}],
        'target_markers': {'inspect': [], 'reset': []},
        'detail_cues': [], 'units': [], 'english_execution': False}


def corpus():
    records = [TextRecord.from_text(NativeTextRef('fixture', '1', 'a'),
                                    'inspect valve, reset switch; inspect lid'),
               TextRecord.from_text(NativeTextRef('fixture', '1', 'b'), ''),
               TextRecord(NativeTextRef('fixture', '1', 'c'), ResultStatus.NULL),
               TextRecord(NativeTextRef('fixture', '1', 'd'), ResultStatus.ABSENT)]
    return TextCorpus.create('fixture', records)


class WorkbenchTests(unittest.TestCase):
    def test_pipeline_and_review_are_detached_and_replayable(self):
        source = corpus()
        draft = run_procedural_workbench(source, config())
        bundle = draft.bundle()
        self.assertEqual(validate_workbench(bundle, source), bundle)
        row = bundle['procedural']['records'][0]
        self.assertEqual([a['canonical_id'] for a in row['actions']], ['inspect', 'reset', 'inspect'])
        self.assertEqual(len(bundle['action_matrix']['features']), 4)
        self.assertEqual(len(bundle['linked_tables']['tables']['actions']), 3)
        action_id = row['actions'][0]['id']
        updated = review_procedural_workbench(draft, source, expected_sha256=bundle['result_sha256'],
            reviewer='reviewer', decisions=[{'action_id': action_id, 'status': 'rejected', 'note': 'test'}])
        new = updated.bundle()
        validate_workbench(new, source)
        self.assertEqual(new['procedural']['records'][0]['actions'][0]['review_status'], 'rejected')
        self.assertEqual(len(new['linked_tables']['tables']['excluded_actions']), 1)
        self.assertEqual(draft.bundle(), bundle)
        self.assertEqual(len(new['reviews']), 1)
        self.assertEqual(draft.inspect(source, row['record_id'])['original_text'], source.records[0].original_text)
        with self.assertRaisesRegex(ContractError, 'revision'):
            review_procedural_workbench(updated, source, expected_sha256=bundle['result_sha256'],
                reviewer='reviewer', decisions=[{'action_id': action_id, 'status': 'accepted', 'note': ''}])

    def test_forged_config_or_projection_rejected_even_with_checksum(self):
        source = corpus()
        bundle = run_procedural_workbench(source, config()).bundle()
        for mutate in (lambda b: b['config']['verbs'].append('check'),
                       lambda b: b['action_matrix']['rows'][0].update(status='failed'),
                       lambda b: b['reviews'].append({'reviewer': 'x'})):
            bad = copy.deepcopy(bundle)
            mutate(bad)
            bad['result_sha256'] = _json_digest({k:v for k,v in bad.items() if k != 'result_sha256'})
            with self.assertRaises(ContractError):
                validate_workbench(bad, source)
        with self.assertRaises(ContractError):
            validate_workbench(bundle, TextCorpus.create('other', source.records))

    def test_optional_local_rules_and_review_chain(self):
        source = corpus()
        rules = config()
        rules['english_execution'] = True
        rules['detail_cues'] = [{'role': 'condition', 'text': 'if'}]
        rules['units'] = ['V']
        draft = run_procedural_workbench(source, rules)
        for status in ('accepted', 'needs_review'):
            bundle = draft.bundle()
            action = bundle['procedural']['records'][0]['actions'][0]['id']
            draft = review_procedural_workbench(draft, source, expected_sha256=bundle['result_sha256'],
                reviewer='tester', decisions=[{'action_id':action, 'status':status, 'note':'review'}])
        self.assertEqual(len(draft.bundle()['reviews']), 2)
        validate_workbench(draft.bundle(), source)

    def test_invalid_rules_and_review(self):
        bad = config(); bad['verbs'] = ['inspect', 'INSPECT']
        with self.assertRaises(ContractError):
            run_procedural_workbench(corpus(), bad)
        source = corpus(); draft = run_procedural_workbench(source, config())
        with self.assertRaises(ContractError):
            review_procedural_workbench(draft, source, expected_sha256=draft.bundle()['result_sha256'],
                reviewer='r', decisions=[{'action_id':'unknown','status':'accepted','note':''}])

    def test_http_run_inspect_review_export_and_stale_source(self):
        with create_server(corpus=corpus()) as server:
            thread = Thread(target=server.serve_forever, daemon=True); thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            def post(route, data, origin=None):
                req = Request(base + '/api/procedural/' + route, json.dumps(data).encode(),
                    headers={'Content-Type':'application/json','Origin': origin or base}, method='POST')
                with urlopen(req) as response:
                    return json.load(response)
            try:
                sha = server.corpus_view.corpus.corpus_sha256
                with self.assertRaises(HTTPError) as denied:
                    post('run', {'corpus_sha256':sha,'config':config()}, 'http://example.invalid')
                self.assertEqual(denied.exception.code, 403)
                page = post('run', {'corpus_sha256':sha,'config':config()})
                pin = page['workbench_sha256']; rid = page['records'][0]['record_id']
                inspection = post('inspect', {'workbench_sha256':pin,'offset':0,'record_id':rid})['inspection']
                action = inspection['procedure']['actions'][0]['id']
                reviewed = post('review', {'workbench_sha256':pin,'reviewer':'tester',
                    'decisions':[{'action_id':action,'status':'accepted','note':''}]})
                with self.assertRaises(HTTPError):
                    post('export', {'workbench_sha256':pin,'format':'bundle','text_column_id':None})
                result = post('export', {'workbench_sha256':reviewed['workbench_sha256'],
                                         'format':'tables','text_column_id':None})
                self.assertIn('actions', result['tables'])
                procedural = post('export', {'workbench_sha256':reviewed['workbench_sha256'],
                                            'format':'procedural','text_column_id':None})
                self.assertEqual(procedural['schema'], 'nlp-lab.procedures@1')
                with server.corpus_lock:
                    server.corpus_view = server.corpus_workspace.full_view()
                with self.assertRaises(HTTPError):
                    post('inspect', {'workbench_sha256':reviewed['workbench_sha256'],'offset':0,'record_id':rid})
            finally:
                server.shutdown(); thread.join()

    @unittest.skipUnless(fixtures.SHARED, 'Local Shared required')
    def test_ml_transfer(self):
        from test_feature_transfer import binding
        source, selected = binding(rows=('r1',))
        rules = {'verbs':['checked', 'reset'], 'terms':[
            {'canonical_id':'check','label':'Check','aliases':['checked']},
            {'canonical_id':'reset','label':'Reset','aliases':['reset']}],
            'target_markers':{},'detail_cues':[],'units':[],'english_execution':False}
        draft = run_procedural_workbench(selected, rules)
        transfer = export_workbench_ml(draft, selected, source, text_column_id='procedure')
        self.assertFalse(transfer.manifest()['registered_with_ml_lab'])
        self.assertEqual(len(transfer.verify()['rows']), 3)
