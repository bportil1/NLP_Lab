"""Exact profiles and source-bound, non-mutating inspection."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.documents import group_by_native_source, group_by_matrix_row, group_explicit
from nlp_lab.metadata import MetadataField, associate_native_metadata
from nlp_lab.profiling import profile_corpus, inspect_records
from nlp_lab.matrix_selection import open_matrix_text_workspace
import test_contracts as fixtures


def corpus_of(values):
    records = []
    for i, value in enumerate(values):
        ref = NativeTextRef('report', 'r1', str(i))
        records.append(TextRecord(ref, value) if isinstance(value, ResultStatus)
                       else TextRecord.from_text(ref, value))
    return TextCorpus('corpus', tuple(records))


class ProfileTests(unittest.TestCase):
    def test_exact_observed_missing_and_unicode(self):
        text = 'e\u0301⚡\r\n,;'
        c = corpus_of([text,text,'é','', '\t\u00a0',r'\N',r'\E',ResultStatus.NULL,ResultStatus.ABSENT])
        p = profile_corpus(c)
        o = p['overall']
        self.assertEqual(o['status_counts'], {'ok':6,'empty':1,'null':1,'absent':1})
        self.assertEqual(o['observed_count'],7)
        self.assertEqual(o['nonblank_text_count'],5)
        self.assertEqual(o['missing_rate'],2/9)
        self.assertEqual(o['blank_rate'],2/9)
        self.assertEqual(o['missing_or_blank_count'],4)
        self.assertEqual(o['whitespace_only_count'],1)
        self.assertEqual(o['distinct_observed_text_count'],6)
        self.assertEqual(o['duplicate_observation_count'],1)
        self.assertEqual(o['lengths']['codepoints'],{'count':7,'sum':21,'min':0,'max':7,'mean':3,'median':2})
        self.assertEqual(o['lengths']['utf8_bytes']['sum'],sum(len(r.original_text.encode()) for r in c.records if r.original_text is not None))
        self.assertEqual(o['lengths']['cr_lf_breaks']['sum'],2)
        self.assertEqual(p['by_native_source'][0]['profile'],o)
        self.assertEqual(p['profile_sha256'],_json_digest({k:v for k,v in p.items() if k!='profile_sha256'}))
        json.dumps(p,allow_nan=False)
        o['status_counts']['ok'] = 100
        self.assertEqual(profile_corpus(c)['overall']['status_counts']['ok'],6)

    def test_empty_and_all_missing(self):
        for c in (corpus_of([]), corpus_of([ResultStatus.ABSENT, ResultStatus.NULL])):
            p=profile_corpus(group_by_native_source(c))
            o=p['overall']
            self.assertEqual(o['missing_rate'],1 if c.records else None)
            self.assertEqual(o['distinct_observed_text_count'],0)
            self.assertEqual(o['lengths']['codepoints'],{'count':0,'sum':0,'min':None,'max':None,'mean':None,'median':None})
            self.assertEqual(inspect_records(c,offset=100)['records'],[])
            self.assertIsNone(inspect_records(c,offset=100)['next_offset'])
        o=profile_corpus(corpus_of(['']))['overall']
        self.assertEqual(o['lengths']['codepoints']['min'],0)
        self.assertEqual(o['missing_rate'],0)
        self.assertEqual(o['blank_rate'],1)

    def test_groups_preserve_order_and_coverage(self):
        c=corpus_of(['x',ResultStatus.NULL,' ',ResultStatus.ABSENT,'','a\rb\nc\r\nd'])
        ids=[r.record_id for r in c.records]
        g=group_explicit(c,groups=[('mixed',[ids[1],ids[0]]),('absent',[ids[3]]),
                                  ('blank',[ids[4],ids[2]]),('present',[ids[5]])])
        p=profile_corpus(g)
        self.assertEqual(p['document_coverage'],{'total_units':4,'no_missing':2,
                         'partially_missing':1,'all_missing':1,'no_nonblank_text':2})
        self.assertEqual(p['overall']['lengths']['cr_lf_breaks']['sum'],3)
        self.assertEqual(p['by_document'][0]['profile']['missing_count'],1)
        doc=g.documents[0].document_id
        page=inspect_records(g,document_id=doc,page_size=1,include_text=True)
        self.assertEqual(page['records'][0]['record_id'],ids[1])
        self.assertIsNone(page['records'][0]['original_text'])
        self.assertEqual(page['next_offset'],1)
        page=inspect_records(g,document_id=doc,offset=1,include_text=True)
        self.assertEqual(page['records'][0]['original_text'],'x')
        self.assertIsNone(page['next_offset'])
        self.assertEqual(inspect_records(g)['records'][0]['record_id'],ids[0])
        self.assertNotEqual(p['profile_sha256'],profile_corpus(c)['profile_sha256'])

    def test_metadata_counted_without_coercing_false_or_zero(self):
        c=corpus_of(['a','b','c','d','e','f'])
        fields=[MetadataField('k','Context','text'),MetadataField('n','Count','integer'),MetadataField('b','Flag','boolean')]
        ids=[r.record_id for r in c.records]
        m=associate_native_metadata(c,fields=fields,by_record=dict(zip(ids,[
                {'k':'','n':0,'b':False},{'k':' ','n':1,'b':True},{'k':None,'n':None},
                {},{'k':r'\N'},{'k':'x','b':False}])))
        g=group_by_native_source(c,metadata=m)
        p=profile_corpus(g)
        self.assertEqual(p['metadata_sha256'],m.metadata_sha256)
        counts=[field['counts'] for field in p['metadata']['fields']]
        self.assertEqual(counts[0]['missing_count'],2)
        self.assertEqual(counts[0]['blank_count'],2)
        self.assertEqual(counts[1]['observed_count'],2)
        self.assertEqual(counts[2]['observed_count'],3)
        self.assertEqual(counts[1]['blank_count'],0)
        self.assertNotIn('metadata',inspect_records(g)['records'][0])
        row=inspect_records(g,include_metadata=True)['records'][0]
        self.assertIs(row['metadata']['b']['value'],False)
        self.assertEqual(row['metadata']['n']['value'],0)
        self.assertNotIn('original_text',row)
        different=associate_native_metadata(c,fields=fields,by_record={rid:{} for rid in ids})
        for fn in (profile_corpus,inspect_records):
            with self.assertRaises(ContractError):
                fn(g,metadata=different)
            with self.assertRaises(ContractError):
                fn(TextCorpus('other',c.records),metadata=m)

    def test_pagination_and_invalid_filters(self):
        c=corpus_of(['x',ResultStatus.NULL,'',ResultStatus.ABSENT,' ','y'])
        page=inspect_records(c,statuses=[ResultStatus.NULL,ResultStatus.ABSENT],page_size=1)
        self.assertEqual(page['total_matched'],2)
        self.assertEqual(page['records'][0]['status'],'null')
        second=inspect_records(c,statuses=[ResultStatus.NULL,ResultStatus.ABSENT],offset=1,page_size=1)
        self.assertEqual(second['records'][0]['status'],'absent')
        self.assertIsNone(second['next_offset'])
        for opts in ({'offset':-1},{'offset':True},{'page_size':0},{'page_size':1.5},
                     {'statuses':[ResultStatus.FAILED]},{'statuses':['ok']},{'statuses':[]},
                     {'statuses':[ResultStatus.OK,ResultStatus.OK]},{'column_id':'x'},
                     {'document_id':'x'},{'include_metadata':True},{'include_text':1}):
            with self.subTest(opts=opts), self.assertRaises(ContractError):
                inspect_records(c,**opts)
        with self.assertRaises(ContractError):
            inspect_records(group_by_native_source(c),document_id='unknown')

    def test_no_count_or_text_length_ceiling(self):
        long='⚡ inspect, reset; retest\r\n'*10000
        c=corpus_of([long]+['x']*10001)
        p=profile_corpus(c)['overall']
        self.assertEqual(p['total_count'],10002)
        self.assertEqual(p['duplicate_observation_count'],10000)
        self.assertEqual(p['lengths']['codepoints']['max'],len(long))
        self.assertEqual(p['lengths']['cr_lf_breaks']['sum'],10000)
        self.assertEqual(len(inspect_records(c,page_size=10002)['records']),10002)
        self.assertEqual(inspect_records(c,include_text=True,page_size=1)['records'][0]['original_text'],long)


@unittest.skipUnless(fixtures.SHARED,'Actual compatible Shared source required')
class MatrixProfileTests(unittest.TestCase):
    def test_actual_shared_columns_rows_and_metadata(self):
        for fmt in ('csv','tsv'):
            with self.subTest(fmt=fmt):
                w=open_matrix_text_workspace(fixtures.SharedBindingTests().export(fmt))
                c=w.materialize({'source':w.profile()['source'],'column_ids':['procedure','notes']},
                                corpus_id='matrix',row_ids=['r3','r1','r2'])
                m=w.associate_metadata(c,column_ids=['n','notes'])
                g=group_by_matrix_row(c,metadata=m)
                p=profile_corpus(g)
                self.assertEqual(p['overall']['status_counts'],{'ok':2,'empty':1,'null':1,'absent':2})
                self.assertEqual([x['column_id'] for x in p['by_matrix_column']],['procedure','notes'])
                self.assertEqual([x['profile']['missing_count'] for x in p['by_matrix_column']],[2,1])
                self.assertEqual(p['matrix_row_coverage'],{'total_units':3,'no_missing':1,
                                 'partially_missing':1,'all_missing':1,'no_nonblank_text':1})
                self.assertEqual(p['document_coverage'],p['matrix_row_coverage'])
                self.assertEqual(p['metadata']['unit_count'],3)
                self.assertEqual(p['metadata']['fields'][0]['counts']['observed_count'],3)
                page=inspect_records(g,column_id='notes',include_text=True,include_metadata=True)
                self.assertEqual([x['reference']['row_id'] for x in page['records']],['r3','r1','r2'])
                self.assertEqual([x['original_text'] for x in page['records']],[r'\N','',None])
                self.assertEqual([x['metadata']['n']['value'] for x in page['records']],[1,2,0])
                self.assertEqual(profile_corpus(c)['selection_sha256'],c.selection.selection_sha256)
                empty=w.materialize({'source':w.profile()['source'],'column_ids':['notes']},
                                    corpus_id='empty',row_ids=[])
                ep=profile_corpus(empty)
                self.assertEqual(ep['by_matrix_column'][0]['profile']['total_count'],0)
                self.assertEqual(ep['matrix_row_coverage']['total_units'],0)

    def test_actual_ml_owner_native_file_transfer(self):
        try:
            from ml_lab import data
        except ImportError as exc:
            self.skipTest(f'Actual ML_Lab source/dependencies unavailable: {exc}')
        from nlp_lab.ml_transfer import preview_ml_lab_transfer,ml_lab_transfer_request,finalize_ml_lab_transfer
        with TemporaryDirectory() as temp:
            path=Path(temp)/'procedure.csv'
            with path.open('w',encoding='utf-8',newline='') as f:
                csv.writer(f).writerows([['Procedure','Batch'],['Check, reset ⚡','A'],
                                         ['Retest\r\nthen inspect','A'],['Check, reset ⚡','B']])
            original=path.read_bytes()
            p=preview_ml_lab_transfer(path,header_mode='present')
            ids={col['title']:col['id'] for col in p['columns']}
            req=ml_lab_transfer_request(p,column_ids=list(ids.values()))
            w=finalize_ml_lab_transfer(path,req,header_mode='present').workspace
            c=w.materialize({'source':w.profile()['source'],'column_ids':[ids['Procedure']]},corpus_id='ml')
            m=w.associate_metadata(c,column_ids=[ids['Batch']])
            p=profile_corpus(group_by_matrix_row(c,metadata=m))
            self.assertEqual(p['overall']['duplicate_observation_count'],1)
            self.assertEqual(p['overall']['lengths']['cr_lf_breaks']['sum'],1)
            self.assertEqual(p['metadata']['unit_count'],3)
            self.assertEqual(path.read_bytes(),original)
