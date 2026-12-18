"""NLP-01H HTTP acceptance for explicit native corpus, no external services."""
import http.client
import json
import threading
import unittest
from nlp_lab.ingestion import ingest_native_bytes
from nlp_lab.web import create_server

class WorkbenchTests(unittest.TestCase):
    def test_native_profile_inspection_projection_and_export(self):
        corpus = ingest_native_bytes(b'Procedure,Outcome\n"Inspect, reset",Pass\nReplace,Fail\n', corpus_id='test', source_id='test', format='csv', columns=['Procedure']).corpus
        with create_server(corpus=corpus) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.server_port
            def call(path, data=None):
                conn = http.client.HTTPConnection('127.0.0.1',port,timeout=5)
                headers = {'Host':f'127.0.0.1:{port}'}
                if data is not None:
                    headers.update({'Origin':f'http://127.0.0.1:{port}','Content-Type':'application/json'})
                conn.request('POST' if data is not None else 'GET',path,body=json.dumps(data) if data is not None else None,headers=headers)
                response=conn.getresponse(); status=response.status; value=json.loads(response.read()); conn.close()
                return status,value
            try:
                status,profile=call('/api/corpus/profile')
                self.assertEqual(status,200)
                self.assertEqual(len(profile['by_native_source']),1)
                status,rows=call('/api/corpus/records?offset=0&page_size=1')
                self.assertEqual(status,200)
                self.assertEqual(rows['records'][0]['original_text'],'Inspect, reset')
                self.assertEqual(rows['next_offset'],1)
                status,project=call('/api/corpus/project',{'source_sha256':corpus.corpus_sha256,'contains':'Replace'})
                self.assertEqual(status,200)
                self.assertEqual(project['record_count'],1)
                status,bundle=call('/api/corpus/export?format=json')
                self.assertEqual(status,200)
                self.assertIn('manifest',bundle)
                self.assertEqual(call('/api/corpus/records?page_size=999')[0],400)
                self.assertEqual(call('/api/corpus/project',{'source_sha256':'wrong','contains':''})[0],400)
                self.assertEqual(call('/api/corpus/project',{'source_sha256':corpus.corpus_sha256,'contains':''})[1]['record_count'],2)
            finally:
                server.shutdown();thread.join()
