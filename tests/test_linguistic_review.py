"""NLP-04I: source synchronization and immutable, explicit human review."""
import copy
import http.client
import json
import threading
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.linguistic_review import REVIEW_SCHEMA, build_linguistic_review
from nlp_lab.web import create_server, linguistic_graph_for_record


def corpus():
    return TextCorpus.create('review-source', [
        TextRecord.from_text(NativeTextRef('local', 'r1', 'a'), '🔧 Inspect the valve; do not start.'),
        TextRecord.from_text(NativeTextRef('local', 'r1', 'b'), ''),
        TextRecord(NativeTextRef('local', 'r1', 'c'), ResultStatus.NULL),
    ])


class LinguisticReviewTests(unittest.TestCase):
    def setUp(self):
        self.corpus = corpus()
        self.record = self.corpus.records[0]
        self.projection = linguistic_graph_for_record(self.corpus, record_id=self.record.record_id, analysis='dependency')
        self.node_id = next(iter(self.projection['source_nodes']))
        self.edge_id = next(iter(self.projection['source_edges']))

    def test_bidirectional_source_evidence(self):
        self.assertEqual(self.projection['source_original_text'], self.record.original_text)
        self.assertEqual(self.projection['analysis_kind'], 'dependency')
        for node in self.projection['source_nodes'].values():
            self.assertEqual(self.record.original_text[node['start']:node['end']], node['text'])

    def test_accept_reject_uncertain_and_provenance(self):
        decisions = [
            {'kind':'edge','id':self.edge_id,'decision':'reject','note':'unverified relation'},
            {'kind':'node','id':self.node_id,'decision':'accept'},
        ]
        out = build_linguistic_review(self.corpus,self.projection,decisions)
        self.assertEqual(out['schema'],REVIEW_SCHEMA)
        self.assertTrue(out['source_unchanged'])
        self.assertFalse(out['persisted'])
        self.assertEqual(out['source_text_sha256'],self.record.text_sha256)
        self.assertEqual(out['projection_sha256'],self.projection['projection_sha256'])
        self.assertEqual([item['kind'] for item in out['reviewed']], ['node','edge'])
        self.assertEqual(out,build_linguistic_review(self.corpus,self.projection,list(reversed(decisions))))
        self.assertEqual(len(self.corpus.records),3)

    def test_unicode_span_correction_preserves_original(self):
        node=self.projection['source_nodes'][self.node_id]
        new_end = min(node['end'] + 1, len(self.record.original_text))
        if new_end == node['end']: new_end = node['end']
        data=[{'kind':'node','id':self.node_id,'decision':'correct','start':node['start'],
               'end':new_end,'label':'HUMAN_REVIEWED'}]
        out=build_linguistic_review(self.corpus,self.projection,data)
        self.assertEqual(out['reviewed'][0]['original']['text'],node['text'])
        self.assertEqual(out['reviewed'][0]['corrected']['text'],
                         self.record.original_text[node['start']:new_end])
        self.assertEqual(self.record.original_text,'🔧 Inspect the valve; do not start.')

    def test_missing_and_empty_records(self):
        for record in self.corpus.records[1:]:
            projection=linguistic_graph_for_record(self.corpus,record_id=record.record_id,analysis='pos')
            out=build_linguistic_review(self.corpus,projection,[])
            self.assertEqual(out['reviewed'],[])
            self.assertEqual(out['candidate_nodes'],0)
            self.assertEqual(out['source_text_sha256'],record.text_sha256)

    def test_reject_duplicate_unknown_and_wrong_target(self):
        valid={'kind':'node','id':self.node_id,'decision':'accept'}
        candidates=[
            [valid,valid],
            [{**valid,'id':'not-present'}],
            [{**valid,'decision':'automatic'}],
            [{**valid,'start':0}],
            [{'kind':'edge','id':self.edge_id,'decision':'correct','start':0,'end':2,'label':'label'}],
            [{'kind':'edge','id':self.edge_id,'decision':'accept','label':'incorrect'}],
            [{'kind':'node','id':self.node_id,'decision':'correct','start':0,'end':0,'label':'X'}],
            [{'kind':'node','id':self.node_id,'decision':'correct','start':0,'end':1000,'label':'X'}],
            [{**valid,'note':3}],
            [{**valid,'path':'/private'}],
        ]
        for candidate in candidates:
            with self.subTest(candidate=candidate),self.assertRaises(ContractError):
                build_linguistic_review(self.corpus,self.projection,candidate)

    def test_correction_must_change_candidate_and_preserve_valid_bounds(self):
        node=self.projection['source_nodes'][self.node_id]
        value={'kind':'node','id':self.node_id,'decision':'correct',
               'start':node['start'],'end':node['end'],'label':node['label']}
        with self.assertRaises(ContractError):
            build_linguistic_review(self.corpus,self.projection,[value])
        with self.assertRaises(ContractError):
            build_linguistic_review(self.corpus,self.projection,[{**value,'start':True,'label':'human'}])

    def test_revision_and_projection_tampering_fail(self):
        altered=copy.deepcopy(self.projection)
        altered['projection_sha256']='0'*64
        with self.assertRaises(ContractError):
            build_linguistic_review(self.corpus,altered,[])
        other=TextCorpus.create('other',list(self.corpus.records))
        with self.assertRaises(ContractError):
            build_linguistic_review(other,self.projection,[])
        altered=copy.deepcopy(self.projection)
        altered['source_nodes'][self.node_id]['text']='tampered'
        from nlp_lab.contracts import _json_digest
        altered['projection_sha256']=_json_digest({k:v for k,v in altered.items() if k!='projection_sha256'})
        with self.assertRaises(ContractError):
            build_linguistic_review(self.corpus,altered,[])

    def test_http_review_is_explicit_stateless_revision_bound(self):
        with create_server(corpus=self.corpus) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            port=server.server_port
            def post(path,body,origin=True):
                conn=http.client.HTTPConnection('127.0.0.1',port,timeout=8)
                headers={'Host':f'127.0.0.1:{port}','Content-Type':'application/json'}
                if origin:headers['Origin']=f'http://127.0.0.1:{port}'
                conn.request('POST',path,body=json.dumps(body).encode(),headers=headers)
                response=conn.getresponse(); payload=json.loads(response.read());status=response.status
                conn.close();return status,payload
            proposal={'corpus_sha256':self.corpus.corpus_sha256,
                      'record_id':self.record.record_id,'analysis':'dependency',
                      'projection_sha256':self.projection['projection_sha256'],
                      'decisions':[{'kind':'node','id':self.node_id,'decision':'needs_review','note':'check this'}]}
            try:
                self.assertEqual(post('/api/linguistic/review',proposal)[0],200)
                self.assertEqual(post('/api/linguistic/review',proposal)[1]['persisted'],False)
                self.assertEqual(post('/api/linguistic/review',{**proposal,'projection_sha256':'stale'})[0],400)
                self.assertEqual(post('/api/linguistic/review',{**proposal,'record_id':'other'})[0],400)
                self.assertEqual(post('/api/linguistic/review',{**proposal,'analysis':'other'})[0],400)
                self.assertEqual(post('/api/linguistic/review',{**proposal,'path':'/tmp'})[0],400)
                self.assertEqual(post('/api/linguistic/review',proposal,origin=False)[0],403)
            finally:
                server.shutdown();thread.join(timeout=8)


if __name__ == '__main__': unittest.main()
