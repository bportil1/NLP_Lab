"""NLP-04H: read-only, revision-bound Shared graph projection and local HTTP tests."""
import copy
import http.client
import json
import threading
import unittest

from nlp_lab.contracts import (ContractError, MatrixTextBinding, NativeTextRef,
                               ResultStatus, TextCellRef, TextSelection)
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.linguistic_graph import (GRAPH_VIEW_SCHEMA, PROJECTION_SCHEMA,
                                      project_linguistic_graph)
from nlp_lab.linguistic_providers import analyze_linguistic_corpus
from nlp_lab.dependency_parsing import LocalRuleDependencyParser, DEPENDENCY_CAPABILITY
from nlp_lab.web import create_server, linguistic_graph_for_record, SHARED_ASSETS


def native():
    return TextCorpus.create('graph-source', [
        TextRecord.from_text(NativeTextRef('local', 'r1', 'a'), '🔧 Inspect the valve; do not start.'),
        TextRecord.from_text(NativeTextRef('local', 'r1', 'b'), ''),
        TextRecord(NativeTextRef('local', 'r1', 'c'), ResultStatus.NULL),
        TextRecord(NativeTextRef('local', 'r1', 'd'), ResultStatus.ABSENT),
    ])


class LinguisticGraphTests(unittest.TestCase):
    def setUp(self):
        self.c = native()
        self.rid = self.c.records[0].record_id

    def test_all_available_analyses_and_pinned_revision(self):
        for kind in ('pos', 'dependency', 'phrase', 'entities', 'context'):
            with self.subTest(kind=kind):
                result = linguistic_graph_for_record(self.c, record_id=self.rid, analysis=kind)
                self.assertEqual(result['schema'], PROJECTION_SCHEMA)
                self.assertEqual(result['graph']['schema'], GRAPH_VIEW_SCHEMA)
                self.assertEqual(result['view_corpus_sha256'], self.c.corpus_sha256)
                self.assertEqual(result['graph']['display']['coverage']['scope'], 'exhaustive')
                self.assertEqual(result['graph']['source_revision'], result['corpus_sha256'])
                self.assertEqual(result, linguistic_graph_for_record(self.c, record_id=self.rid, analysis=kind))

    def test_nodes_match_original_unicode_offsets(self):
        result = linguistic_graph_for_record(self.c, record_id=self.rid, analysis='pos')
        self.assertGreater(len(result['source_nodes']), 0)
        for node in result['source_nodes'].values():
            self.assertEqual(self.c.records[0].original_text[node['start']:node['end']], node['text'])
            self.assertEqual(node['text_sha256'], self.c.records[0].text_sha256)
            self.assertEqual(node['record_id'], self.rid)

    def test_dependency_roots_retained_without_fake_parent(self):
        result = linguistic_graph_for_record(self.c, record_id=self.rid, analysis='dependency')
        self.assertTrue(any('root_relations' in v for v in result['source_nodes'].values()))
        self.assertTrue(result['graph']['edges'])
        ids = {n['id'] for n in result['graph']['nodes']}
        for edge in result['graph']['edges']:
            self.assertIn(edge['source'], ids)
            self.assertIn(edge['target'], ids)
            self.assertTrue(edge['directed'])

    def test_phrase_hierarchy_and_coverage(self):
        result = linguistic_graph_for_record(self.c, record_id=self.rid, analysis='phrase')
        self.assertIn('phrases', result['graph']['display']['group_order'])
        self.assertTrue(result['graph']['edges'])
        self.assertEqual(result['graph']['display']['coverage']['total_edges'], len(result['graph']['edges']))

    def test_empty_null_absent_and_missing_metadata(self):
        for rec in self.c.records[1:]:
            out = linguistic_graph_for_record(self.c, record_id=rec.record_id, analysis='pos')
            self.assertEqual(out['graph']['nodes'], [])
            self.assertEqual(out['graph']['edges'], [])
            self.assertEqual(out['source_status'], rec.status.value)
            self.assertEqual(out['analysis_status'], 'not_processed' if rec.original_text is None else 'no_match')

    def test_unknown_record_and_kind_fail_closed(self):
        with self.assertRaises(ContractError):
            linguistic_graph_for_record(self.c, record_id='not-present', analysis='pos')
        with self.assertRaises(ContractError):
            linguistic_graph_for_record(self.c, record_id=self.rid, analysis='network')

    def test_tampered_and_stale_linguistic_results_rejected(self):
        provider = LocalRuleDependencyParser()
        result = analyze_linguistic_corpus(self.c, provider, capability=DEPENDENCY_CAPABILITY)
        for mutate in ('checksum', 'span', 'relation'):
            with self.subTest(mutate=mutate):
                tampered = copy.deepcopy(result)
                if mutate == 'checksum':
                    tampered['result_sha256'] = '0' * 64
                elif mutate == 'span':
                    tampered['rows'][0]['annotations'][0]['start'] = 1000
                else:
                    tampered['rows'][0]['relations'].append({'source_id':'bogus','target_id':None,'label':'root'})
                with self.assertRaises(ContractError):
                    project_linguistic_graph(self.c, tampered, self.rid)
        other = TextCorpus.create('different', list(self.c.records))
        with self.assertRaises(ContractError):
            project_linguistic_graph(other, result, self.rid)

    def test_matrix_identity_and_single_record_isolation(self):
        binding = MatrixTextBinding('ml_lab', 'table', 'r4', 'a' * 64, 'b' * 64)
        selection = TextSelection(binding, ('procedure',), ('row1', 'row2'))
        texts = ('Inspect valve.', 'Check pressure.')
        records = [TextRecord.from_text(selection.cell(rid, 'procedure'), value)
                   for rid, value in zip(selection.row_ids, texts)]
        corpus = TextCorpus.create('matrix-corpus', records, selection=selection)
        for record in corpus.records:
            out = linguistic_graph_for_record(corpus, record_id=record.record_id, analysis='pos')
            self.assertEqual(out['source_nodes']['n0']['record_id'], record.record_id)
            self.assertEqual(out['view_corpus_sha256'], corpus.corpus_sha256)

    def test_no_arbitrary_graph_record_ceiling(self):
        text = ' '.join(['inspect'] * 2101)
        corpus = TextCorpus.create('many', [TextRecord.from_text(NativeTextRef('local','r1','many'), text)])
        out = linguistic_graph_for_record(corpus, record_id=corpus.records[0].record_id, analysis='pos')
        self.assertGreater(len(out['graph']['nodes']), 2000)
        self.assertEqual(out['graph']['display']['coverage']['scope'], 'exhaustive')

    def test_shared_interactive_asset_declared(self):
        self.assertIn('interactive_graph_view.mjs', SHARED_ASSETS)
        self.assertIn('interactive_graph_view.css', SHARED_ASSETS)

    def test_http_read_only_explicit_request(self):
        with create_server(corpus=self.c) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.server_port
            def call(body=None, origin=True):
                conn = http.client.HTTPConnection('127.0.0.1',port,timeout=10)
                headers = {'Host':f'127.0.0.1:{port}', 'Content-Type':'application/json'}
                if origin: headers['Origin'] = f'http://127.0.0.1:{port}'
                conn.request('POST','/api/linguistic/graph',body=json.dumps(body).encode(),headers=headers)
                response=conn.getresponse();value=json.loads(response.read());code=response.status;conn.close()
                return code,value
            try:
                proposal = {'corpus_sha256':self.c.corpus_sha256, 'record_id':self.rid, 'analysis':'dependency'}
                status,out = call(proposal)
                self.assertEqual(status,200)
                self.assertTrue(out['graph']['edges'])
                self.assertEqual(call({**proposal,'corpus_sha256':'stale'})[0],400)
                self.assertEqual(call({**proposal,'record_id':'unknown'})[0],400)
                self.assertEqual(call({**proposal,'analysis':'remote'})[0],400)
                self.assertEqual(call({**proposal,'path':'/tmp/private'})[0],400)
                self.assertEqual(call(proposal,origin=False)[0],403)
            finally:
                server.shutdown(); thread.join(timeout=10)
