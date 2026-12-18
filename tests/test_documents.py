"""Non-destructive grouping and bound observational metadata regressions."""
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.documents import (DocumentGroup, GroupedCorpus, group_by_record, group_by_matrix_row,
                               group_by_native_source, group_explicit, group_by_metadata)
from nlp_lab.metadata import (MetadataField, MetadataValue, MetadataUnit,
                              CorpusMetadata, associate_native_metadata)
from nlp_lab.matrix_selection import open_matrix_text_workspace
import test_contracts as fixtures


def native_corpus():
    text = 'Check pins 1, 2; reset ⚡\r\nretest'
    return TextCorpus('native', (
        TextRecord.from_text(NativeTextRef('report', 'v1', 'a'), text),
        TextRecord.from_text(NativeTextRef('report', 'v1', 'b'), text),
        TextRecord(NativeTextRef('report', 'v2', 'a'), ResultStatus.NULL),
        TextRecord.from_text(NativeTextRef('other', 'v1', 'a'), ''),
        TextRecord(NativeTextRef('other', 'v1', 'b'), ResultStatus.ABSENT),
    ))


class DocumentTests(unittest.TestCase):
    def test_native_revision_groups_and_original_records(self):
        corpus = native_corpus()
        original = corpus.corpus_sha256
        self.assertEqual(len(group_by_record(corpus).documents), 5)
        grouped = group_by_native_source(corpus)
        self.assertEqual([len(d.record_ids) for d in grouped.documents], [2,1,2])
        self.assertEqual([d.key() for d in grouped.documents],
                         [{'source_id':'report','revision':'v1'},
                          {'source_id':'report','revision':'v2'},
                          {'source_id':'other','revision':'v1'}])
        a,b = grouped.records_for(grouped.documents[0].document_id)
        self.assertNotEqual(a.record_id, b.record_id)
        self.assertEqual(a.original_text,b.original_text)
        self.assertEqual(a.extract(a.span(0,5)),'Check')
        self.assertIs(a, corpus.records[0])
        self.assertEqual(corpus.corpus_sha256, original)
        with self.assertRaises(ContractError):
            group_by_matrix_row(corpus)

    def test_explicit_partition_order_and_stable_membership_id(self):
        corpus = native_corpus()
        ids = [r.record_id for r in corpus.records]
        a = group_explicit(corpus, groups=[('x',[ids[2],ids[0]]),('y',[ids[1],ids[3],ids[4]])])
        b = group_explicit(corpus, groups=[('y',[ids[4],ids[3],ids[1]]),('x',[ids[0],ids[2]])])
        self.assertEqual(a.documents[0].document_id,b.documents[1].document_id)
        self.assertNotEqual(a.grouping_sha256,b.grouping_sha256)
        self.assertEqual(a.records_for(a.documents[0].document_id),
                         (corpus.records[2],corpus.records[0]))
        for groups in ([('x',ids[:-1])],[('x',ids),('y',[ids[0]])],
                       [('x',[*ids[:-1],'unknown'])],[('x',ids[:1]),('x',ids[1:])],
                       [('empty',[]),('y',ids)],'not a layout'):
            with self.subTest(groups=groups),self.assertRaises(ContractError):
                group_explicit(corpus,groups=groups)
        with self.assertRaises(FrozenInstanceError):
            a.documents = ()
        with self.assertRaises(ContractError):
            a.records_for('unknown')
        forged = DocumentGroup.create('record', {'record_id':'unrelated'}, ids)
        with self.assertRaises(ContractError):
            GroupedCorpus(corpus,'record',(forged,))

    def test_native_association_kind_and_original_missing_states(self):
        corpus = native_corpus()
        ids = [r.record_id for r in corpus.records]
        fields = [MetadataField('key','Group','text'),MetadataField('flag','Flag','boolean'),
                  MetadataField('count','Count','integer')]
        supplied = {ids[0]:{'key':'a','flag':False,'count':0},ids[1]:{'key':'a','flag':True},
                    ids[2]:{'key':None},ids[3]:{'key':''},ids[4]:{}}
        meta = associate_native_metadata(corpus,fields=fields,by_record=supplied)
        self.assertEqual([meta.value(r,'key').status for r in ids],
                         [ResultStatus.OK,ResultStatus.OK,ResultStatus.NULL,ResultStatus.EMPTY,ResultStatus.ABSENT])
        self.assertIs(meta.value(ids[0],'flag').value,False)
        self.assertEqual(meta.value(ids[0],'count').value,0)
        self.assertEqual(meta.value(ids[1],'count').status,ResultStatus.ABSENT)
        supplied[ids[0]]['count']=9
        fields.clear()
        self.assertEqual(meta.value(ids[0],'count').value,0)
        for changed in (TextCorpus('other',corpus.records),TextCorpus('native',tuple(reversed(corpus.records)))):
            with self.assertRaises(ContractError):
                meta.verify_corpus(changed)
        grouped = group_by_native_source(corpus,metadata=meta)
        self.assertEqual(grouped.metadata_for_record(ids[0])['count'].value,0)
        with self.assertRaises(ContractError):
            grouped.metadata_for_record('unknown')
        self.assertNotEqual(grouped.grouping_sha256,group_by_native_source(corpus).grouping_sha256)

    def test_metadata_validation_and_exact_key_policy(self):
        corpus = native_corpus()
        ids = [r.record_id for r in corpus.records]
        fields = [MetadataField('key','Key','number')]
        supplied = dict(zip(ids,[{'key':1},{'key':1.0},{'key':None},{}, {'key':1}]))
        meta = associate_native_metadata(corpus,fields=fields,by_record=supplied)
        with self.assertRaises(ContractError):
            group_by_metadata(corpus,meta,field_ids=['key'])
        grouped = group_by_metadata(corpus,meta,field_ids=['key'],missing='separate')
        self.assertEqual([len(d.record_ids) for d in grouped.documents],[2,1,1,1])
        self.assertEqual(grouped.documents[0].record_ids,(ids[0],ids[4]))
        self.assertEqual(grouped.documents[2].key()['separate_unit'],ids[2])
        self.assertEqual(grouped.documents[3].key()['separate_unit'],ids[3])
        with self.assertRaises(ContractError):
            group_by_metadata(corpus,meta,field_ids=['unknown'],missing='separate')
        changed = {k:dict(v) for k,v in supplied.items()}
        changed[ids[0]]={'key':False}
        with self.assertRaises(ContractError):
            associate_native_metadata(corpus,fields=fields,by_record=changed)
        for invalid in ({k:v for k,v in supplied.items() if k != ids[0]},
                        dict(supplied,unknown={}),dict(supplied,**{ids[0]:{'other':1}})):
            with self.assertRaises(ContractError):
                associate_native_metadata(corpus,fields=fields,by_record=invalid)
        for status,value in ((ResultStatus.OK,float('nan')),(ResultStatus.OK,float('inf')),
                             (ResultStatus.OK,[]),(ResultStatus.EMPTY,0),(ResultStatus.NULL,False),
                             (ResultStatus.FAILED,None),(ResultStatus.OK,'\ud800')):
            with self.assertRaises(ContractError):
                MetadataValue(status,value)
        with self.assertRaises(ContractError):
            CorpusMetadata(corpus.corpus_sha256,'native_record',fields,
                           (MetadataUnit(ids[0],(MetadataValue(ResultStatus.OK,True),)),))
        # Forged metadata grouping is not accepted even with an exact partition.
        forged=DocumentGroup.create('metadata',grouped.documents[0].key(),ids)
        with self.assertRaises(ContractError):
            GroupedCorpus(corpus,'metadata',(forged,),meta,grouped.settings_json)

    def test_empty_corpus_retains_policy_and_large_group(self):
        empty=TextCorpus('empty',())
        fields=[MetadataField('x','X','text'),MetadataField('y','Y','text')]
        meta=associate_native_metadata(empty,fields=fields,by_record={})
        a=group_by_metadata(empty,meta,field_ids=['x'])
        b=group_by_metadata(empty,meta,field_ids=['y'])
        self.assertEqual(a.documents,())
        self.assertNotEqual(a.grouping_sha256,b.grouping_sha256)
        self.assertNotEqual(a.grouping_sha256,group_by_metadata(empty,meta,field_ids=['x'],missing='separate').grouping_sha256)
        long='⚡ check pins 1, 2; reset\r\n'*10000
        corpus=TextCorpus.create('large',(TextRecord.from_text(NativeTextRef('s','r',str(i)),long if i==0 else 'x')
                                         for i in range(10002)))
        groups=group_by_native_source(corpus)
        self.assertEqual(len(groups.documents[0].record_ids),10002)
        self.assertEqual(groups.records_for(groups.documents[0].document_id)[0].original_text,long)


@unittest.skipUnless(fixtures.SHARED,'Actual compatible Shared source required')
class MatrixMetadataTests(unittest.TestCase):
    def workspace(self,fmt='csv'):
        return open_matrix_text_workspace(fixtures.SharedBindingTests().export(fmt))

    def corpus(self,workspace,rows=('r3','r1','r2'),cols=('procedure','notes')):
        return workspace.materialize({'source':workspace.profile()['source'],'column_ids':list(cols)},
                                     corpus_id='matrix',row_ids=rows)

    def test_actual_shared_row_grouping_associated_numeric_values(self):
        for fmt in ('csv','tsv'):
            with self.subTest(fmt=fmt):
                w=self.workspace(fmt)
                self.assertEqual([c['column_id'] for c in w.profile()['columns']],['notes','procedure'])
                self.assertEqual([c['id'] for c in w.metadata_columns()],['notes','procedure','n'])
                corpus=self.corpus(w)
                meta=w.associate_metadata(corpus,column_ids=['n','notes'])
                self.assertEqual(meta.unit_kind,'matrix_row')
                self.assertEqual([u.unit_id for u in meta.units],['r3','r1','r2'])
                self.assertEqual([f.kind for f in meta.fields],['integer','text'])
                self.assertEqual([meta.value(r,'n').value for r in ('r3','r1','r2')],[1,2,0])
                self.assertEqual(meta.value('r3','notes').value,r'\N')
                self.assertEqual(meta.value('r1','notes').status,ResultStatus.EMPTY)
                self.assertEqual(meta.value('r2','notes').status,ResultStatus.ABSENT)
                grouped=group_by_matrix_row(corpus,metadata=meta)
                self.assertEqual([d.key()['row_id'] for d in grouped.documents],['r3','r1','r2'])
                self.assertEqual([len(d.record_ids) for d in grouped.documents],[2,2,2])
                self.assertEqual(grouped.metadata_for_record(corpus.records[0].record_id),
                                 grouped.metadata_for_record(corpus.records[1].record_id))
                self.assertEqual(grouped.records_for(grouped.documents[0].document_id),corpus.records[:2])
                self.assertEqual(len(group_by_metadata(corpus,meta,field_ids=['n']).documents),3)
                with self.assertRaises(ContractError):
                    group_by_metadata(corpus,meta,field_ids=['notes'])
                self.assertEqual(len(group_by_metadata(corpus,meta,field_ids=['notes'],missing='separate').documents),3)
                # Exact pin and membership survive reorder; layout digest does not.
                reordered=self.corpus(w,rows=('r2','r1','r3'),cols=('notes','procedure'))
                other=group_by_matrix_row(reordered)
                self.assertEqual({d.document_id for d in grouped.documents},
                                 {d.document_id for d in other.documents})
                self.assertNotEqual(grouped.grouping_sha256,other.grouping_sha256)
                with self.assertRaises(ContractError):
                    meta.verify_corpus(reordered)

    def test_source_binding_and_forged_text_rejected(self):
        w=self.workspace()
        corpus=self.corpus(w)
        with self.assertRaises(ContractError):
            self.workspace('tsv').associate_metadata(corpus,column_ids=['n'])
        for ids in (['unknown'], ['n','n'], []):
            with self.assertRaises(ContractError):
                w.associate_metadata(corpus,column_ids=ids)
        altered=TextRecord.from_text(corpus.records[0].reference,'forged absent value')
        forged=TextCorpus(corpus.corpus_id,(altered,*corpus.records[1:]),corpus.selection)
        with self.assertRaises(ContractError):
            w.associate_metadata(forged,column_ids=['n'])
        with self.assertRaises(ContractError):
            associate_native_metadata(corpus,fields=[MetadataField('n','N','number')],by_record={})
        with self.assertRaises(ContractError):
            w.associate_metadata(native_corpus(),column_ids=['n'])
        empty=self.corpus(w,rows=())
        self.assertEqual(w.associate_metadata(empty,column_ids=['n']).units,())
        self.assertEqual(group_by_matrix_row(empty).documents,())

    def test_typed_shared_metadata_and_equal_key_grouping(self):
        import pah_shared as shared
        s={'schema_version':'1.0','source':{'owner':'ml_lab','artifact_id':'typed','revision':'r'},
           'columns':[{'id':'p','title':'Procedure','kind':'text'},
                      {'id':'batch','title':'Batch','kind':'text'},
                      {'id':'flag','title':'Flag','kind':'boolean'},
                      {'id':'num','title':'Number','kind':'number','statistical_type':'continuous','unit':'seconds'}],
           'rows':[{'id':'a','values':{'p':'check, reset','batch':'B','flag':False,'num':1.5}},
                   {'id':'b','values':{'p':'retest','batch':'B','flag':False,'num':None}},
                   {'id':'c','values':{'p':'inspect','batch':'C','flag':True}},
                   {'id':'d','values':{'p':None,'batch':'','flag':False,'num':0}}],
           'capabilities':{'select':True,'export':True,'transform':True}}
        p=shared.matrix_workbench_preview(s,{'source':s['source'],'operations':[], 'page':0,'page_size':1})
        req={'source':s['source'],'working_source':p['working_source'],'operations':[],
             'column_ids':['p','batch','flag','num'],'row_ids':None,'format':'tsv'}
        w=open_matrix_text_workspace(shared.matrix_workbench_export(s,req,value_encoding=shared.MATRIX_NULL_ENCODING_SCHEMA))
        c=w.materialize({'source':w.profile()['source'],'column_ids':['p']},corpus_id='typed')
        m=w.associate_metadata(c,column_ids=['batch','flag','num'])
        self.assertIs(m.value('a','flag').value,False)
        self.assertEqual(m.value('a','num').value,1.5)
        self.assertEqual(m.fields[2].source_descriptor()['unit'],'seconds')
        self.assertEqual(m.fields[2].source_descriptor()['statistical_type'],'continuous')
        detached=m.fields[2].source_descriptor()
        detached['unit']='changed'
        self.assertEqual(m.fields[2].source_descriptor()['unit'],'seconds')
        self.assertEqual(m.value('b','num').status,ResultStatus.NULL)
        self.assertEqual(m.value('c','num').status,ResultStatus.ABSENT)
        self.assertEqual(m.value('d','num').value,0)
        self.assertEqual([len(d.record_ids) for d in group_by_metadata(c,m,field_ids=['batch','flag']).documents],
                         [2,1,1])

    def test_actual_ml_owner_transfer_retains_associated_columns_for_grouping(self):
        try:
            from ml_lab import data
        except ImportError as exc:
            self.skipTest(f'Actual ML_Lab source/dependencies unavailable: {exc}')
        from nlp_lab.ml_transfer import preview_ml_lab_transfer,ml_lab_transfer_request,finalize_ml_lab_transfer
        with TemporaryDirectory() as temp:
            path=Path(temp)/'procedure.csv'
            with path.open('w',encoding='utf-8',newline='') as handle:
                csv.writer(handle).writerows([['Procedure','Batch','Notes'],['Check, reset ⚡','A','same'],
                                              ['Retest\r\nthen inspect','A',''],['Inspect','B','same']])
            original=path.read_bytes()
            p=preview_ml_lab_transfer(path,header_mode='present')
            ids={c['title']:c['id'] for c in p['columns']}
            req=ml_lab_transfer_request(p,column_ids=[ids['Procedure'],ids['Batch'],ids['Notes']])
            t=finalize_ml_lab_transfer(path,req,header_mode='present')
            w=t.workspace
            corpus=w.materialize({'source':w.profile()['source'],'column_ids':[ids['Procedure']]},corpus_id='ml')
            m=w.associate_metadata(corpus,column_ids=[ids['Batch'],ids['Notes']])
            g=group_by_metadata(corpus,m,field_ids=[ids['Batch']])
            self.assertEqual([len(d.record_ids) for d in g.documents],[2,1])
            self.assertEqual([r.original_text for r in g.records_for(g.documents[0].document_id)],
                             ['Check, reset ⚡','Retest\r\nthen inspect'])
            self.assertEqual(corpus.selection.row_ids,tuple(t.payload()['manifest']['row_ids']))
            self.assertEqual(path.read_bytes(),original)
