"""Non-destructive corpus selection, exact export, and source-relative replay."""
from dataclasses import FrozenInstanceError, replace
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.documents import group_explicit, group_by_matrix_row, group_by_metadata
from nlp_lab.metadata import MetadataField, associate_native_metadata
from nlp_lab.corpus_workspace import open_corpus_workspace
from nlp_lab.corpus_export import build_corpus_export, write_corpus_export, verify_written_corpus_export
from nlp_lab.matrix_selection import open_matrix_text_workspace
import test_contracts as fixtures


def native():
    texts = ['Inspect, reset ⚡\r\nthen check', '', ResultStatus.ABSENT,
             ResultStatus.NULL, r'\N', ' \t', 'Inspect, reset ⚡\r\nthen check']
    records = []
    for i, value in enumerate(texts):
        ref = NativeTextRef('report', 'rev', str(i))
        records.append(TextRecord(ref, value) if isinstance(value, ResultStatus)
                       else TextRecord.from_text(ref, value))
    return TextCorpus('native', tuple(records))


def native_context(c):
    ids = [r.record_id for r in c.records]
    m = associate_native_metadata(c, fields=[MetadataField('key','Key','number'),
                                              MetadataField('flag','Flag','boolean')],
        by_record=dict(zip(ids,[{'key':1,'flag':False},{'key':1.0,'flag':True},
                               {'key':None},{},{'key':0},{'flag':False},{'key':1}])))
    return group_explicit(c, groups=[('first',[ids[6],ids[0],ids[1]]),
                                     ('second',ids[2:6])], metadata=m)


class WorkspaceTests(unittest.TestCase):
    def test_native_selection_replay_restore_and_original_identity(self):
        c = native()
        ws = open_corpus_workspace(c)
        full = ws.full_view()
        ids = [r.record_id for r in c.records]
        edited = full.select_records([ids[4],ids[0],ids[2]])
        self.assertEqual(edited.corpus.records, (c.records[4],c.records[0],c.records[2]))
        self.assertIs(edited.corpus.records[1],c.records[0])
        self.assertEqual(edited.corpus.records[1].extract(c.records[0].span(0,7)), 'Inspect')
        self.assertNotEqual(edited.corpus.corpus_sha256,c.corpus_sha256)
        self.assertEqual(ws.replay(edited.recipe()),edited)
        self.assertEqual(edited.workspace.full_view().corpus,c)
        self.assertEqual(full.corpus,c)
        self.assertEqual(edited.profile()['overall']['missing_count'],1)
        self.assertEqual([r['record_id'] for r in edited.inspect()['records']],[ids[4],ids[0],ids[2]])
        self.assertEqual(edited.select_records([]).corpus.records,())
        with self.assertRaises(FrozenInstanceError):
            edited.recipe_json = '{}'
        changed = edited.recipe()
        changed['selection']['record_ids'].reverse()
        self.assertNotEqual(ws.replay(changed).recipe_sha256,edited.recipe_sha256)
        self.assertEqual(edited.recipe()['selection']['record_ids'],[ids[4],ids[0],ids[2]])

    def test_original_state_literal_and_blank_filters(self):
        v=open_corpus_workspace(native()).full_view()
        self.assertEqual([r.status for r in v.filter_records(statuses=[ResultStatus.ABSENT,ResultStatus.NULL]).corpus.records],
                         [ResultStatus.ABSENT,ResultStatus.NULL])
        self.assertEqual([r.original_text for r in v.filter_records(blank=True).corpus.records],['',' \t'])
        self.assertEqual([r.original_text for r in v.filter_records(contains=r'\N').corpus.records],[r'\N'])
        self.assertEqual(len(v.filter_records(contains='Inspect, reset',blank=False).corpus.records),2)
        self.assertEqual(len(v.filter_records(contains='inspect').corpus.records),0)
        for options in ({},{'statuses':['ok']},{'statuses':[ResultStatus.FAILED]},
                        {'statuses':[ResultStatus.OK,ResultStatus.OK]},{'contains':''},{'blank':0}):
            with self.subTest(options=options),self.assertRaises(ContractError):
                v.filter_records(**options)
        with self.assertRaises(ContractError):
            v.select_matrix(row_ids=[])

    def test_group_and_metadata_projection(self):
        c=native()
        grouped=native_context(c)
        ws=open_corpus_workspace(grouped)
        original=ws.full_view()
        ids=[r.record_id for r in c.records]
        self.assertEqual(original.grouping.grouping_sha256,grouped.grouping_sha256)
        a=original.select_records([ids[2],ids[0],ids[6]])
        self.assertEqual([u.unit_id for u in a.metadata.units],[ids[2],ids[0],ids[6]])
        self.assertEqual(a.grouping.documents[0].record_ids,(ids[6],ids[0]))
        self.assertEqual(a.grouping.documents[1].record_ids,(ids[2],))
        self.assertNotEqual(a.grouping.documents[0].document_id,grouped.documents[0].document_id)
        self.assertEqual(a.inspect(document_id=a.grouping.documents[0].document_id,include_metadata=True)['records'][1]['metadata']['flag']['value'],False)
        self.assertEqual(a.profile()['metadata']['unit_count'],3)
        self.assertEqual([r.record_id for r in original.filter_metadata('key',equals=1).corpus.records],[ids[0],ids[6]])
        self.assertEqual([r.record_id for r in original.filter_metadata('key',equals=1.0).corpus.records],[ids[1]])
        self.assertEqual([r.record_id for r in original.filter_metadata('key',statuses=[ResultStatus.NULL]).corpus.records],[ids[2]])
        self.assertEqual([r.record_id for r in original.filter_metadata('flag',equals=False).corpus.records],[ids[0],ids[5]])
        for opts in ({'equals':None},{'equals':True},{}, {'statuses':['ok']}):
            with self.subTest(opts=opts),self.assertRaises(ContractError):
                original.filter_metadata('key',**opts)
        meta_group=group_by_metadata(c,grouped.metadata,field_ids=['key'],missing='separate')
        reduced=open_corpus_workspace(meta_group).full_view().select_records([ids[3],ids[0]])
        self.assertEqual(len(reduced.grouping.documents),2)
        self.assertEqual(reduced.grouping.documents[1].key()['separate_unit'],ids[3])
        self.assertEqual(original.select_records([]).grouping.documents,())
        self.assertEqual(original.select_records([]).metadata.units,())

    def test_stale_and_invalid_recipes_and_no_resurrection(self):
        c=native()
        ws=open_corpus_workspace(c)
        original=ws.full_view()
        ids=[r.record_id for r in c.records]
        a=original.select_records([ids[0]])
        for selection in ([ids[0],ids[0]],['missing'],[ids[1]],'bad'):
            with self.subTest(selection=selection),self.assertRaises(ContractError):
                a.select_records(selection)
        self.assertEqual(ws.replay(original.recipe()).corpus,c)
        with self.assertRaises(ContractError):
            open_corpus_workspace(TextCorpus('another',c.records)).replay(a.recipe())
        with self.assertRaises(ContractError):
            open_corpus_workspace(native_context(c)).replay(a.recipe())
        for field,value in [('source',{}),('schema','bad'),('selection',{'kind':'native','record_ids':['bad']})]:
            recipe=a.recipe()
            recipe[field]=value
            with self.assertRaises(ContractError):
                ws.replay(recipe)

    def test_all_export_formats_preserve_order_exact_text_and_states(self):
        c=native()
        g=native_context(c)
        ids=[r.record_id for r in c.records]
        view=open_corpus_workspace(g).full_view().select_records([ids[4],ids[3],ids[2],ids[1],ids[0]])
        for fmt in ('json','csv','tsv'):
            with self.subTest(fmt=fmt):
                artifact=build_corpus_export(view,format=fmt)
                m=artifact.manifest()
                self.assertEqual(m['record_count'],5)
                self.assertEqual(m['data_sha256'],sha256(artifact.data).hexdigest())
                self.assertEqual(m['manifest_sha256'],_json_digest({k:v for k,v in m.items() if k!='manifest_sha256'}))
                self.assertEqual(m['recipe_sha256'],view.recipe_sha256)
                self.assertEqual(m['result']['corpus_sha256'],view.corpus.corpus_sha256)
                self.assertEqual(m['grouping']['documents'][0]['original_document_id'],g.documents[0].document_id)
                self.assertEqual(m['metadata']['units'][-1]['values'][1],{'status':'ok','value':False})
                if fmt=='json':
                    rows=json.loads(artifact.data)['records']
                    self.assertEqual([r['original_text'] for r in rows],[r'\N',None,None,'',c.records[0].original_text])
                else:
                    rows=list(csv.DictReader(StringIO(artifact.data.decode(),newline=''),delimiter=',' if fmt=='csv' else '\t'))
                    self.assertEqual([r['original_text'] for r in rows],[r'\N','','','',c.records[0].original_text])
                    self.assertEqual(json.loads(rows[-1]['reference_json'])['unit_id'],'0')
                self.assertEqual([r['record_id'] for r in rows],[ids[4],ids[3],ids[2],ids[1],ids[0]])
                self.assertEqual([r['status'] for r in rows],['ok','null','absent','empty','ok'])
                artifact.verify(view)
                with self.assertRaises(ContractError):
                    replace(artifact,data=artifact.data+b'x').verify(view)
                with self.assertRaises(ContractError):
                    artifact.verify(view.workspace.full_view())
                empty=build_corpus_export(view.select_records([]),format=fmt)
                self.assertEqual(empty.manifest()['record_count'],0)
                self.assertEqual(empty.manifest()['metadata']['units'],[])
        self.assertEqual(g.corpus,c)

    def test_write_explicit_bundle_no_overwrite_and_verify(self):
        view=open_corpus_workspace(native()).full_view()
        with TemporaryDirectory() as temp:
            root=Path(temp)
            for fmt in ('json','csv','tsv'):
                with self.subTest(fmt=fmt):
                    dest=root/fmt
                    artifact=write_corpus_export(view,dest,format=fmt)
                    self.assertEqual(verify_written_corpus_export(view,dest,format=fmt),artifact)
                    before=(dest/artifact.filename).read_bytes()
                    with self.assertRaises(ContractError):
                        write_corpus_export(view,dest,format=fmt)
                    self.assertEqual((dest/artifact.filename).read_bytes(),before)
                    (dest/artifact.filename).write_bytes(before+b'x')
                    with self.assertRaises(ContractError):
                        verify_written_corpus_export(view,dest,format=fmt)
            with self.assertRaises(ContractError):
                write_corpus_export(view,root/'missing'/'bundle')
            dest=root/'manifest-tamper'
            write_corpus_export(view,dest)
            (dest/'manifest.json').unlink()
            with self.assertRaises(ContractError):
                verify_written_corpus_export(view,dest)
            with self.assertRaises(ContractError):
                build_corpus_export(view,format='xlsx')

    def test_large_original_selection_not_truncated(self):
        long='Inspect, reset ⚡\r\n'*10000
        c=TextCorpus.create('large',(TextRecord.from_text(NativeTextRef('s','r',str(i)),long if i==0 else 'x')
                                     for i in range(10002)))
        view=open_corpus_workspace(c).full_view().select_records([r.record_id for r in reversed(c.records)])
        artifact=build_corpus_export(view,format='json')
        self.assertEqual(artifact.manifest()['record_count'],10002)
        self.assertEqual(json.loads(artifact.data)['records'][-1]['original_text'],long)
        self.assertIs(view.corpus.records[-1],c.records[0])


@unittest.skipUnless(fixtures.SHARED,'Actual compatible Shared source required')
class MatrixProjectionTests(unittest.TestCase):
    def test_actual_shared_rectangle_metadata_and_export_order(self):
        for fmt in ('csv','tsv'):
            with self.subTest(fmt=fmt):
                w=open_matrix_text_workspace(fixtures.SharedBindingTests().export(fmt))
                c=w.materialize({'source':w.profile()['source'],'column_ids':['procedure','notes']},corpus_id='matrix')
                meta=w.associate_metadata(c,column_ids=['n','notes'])
                grouped=group_by_matrix_row(c,metadata=meta)
                full=open_corpus_workspace(grouped).full_view()
                view=full.select_matrix(row_ids=['r3','r1'],column_ids=['notes','procedure'])
                self.assertEqual([(r.reference.row_id,r.reference.column_id) for r in view.corpus.records],
                    [('r3','notes'),('r3','procedure'),('r1','notes'),('r1','procedure')])
                self.assertEqual([r.original_text for r in view.corpus.records],[r'\N',None,'','Checked pins 1, 2\nreset ⚡'])
                self.assertEqual(view.corpus.selection.binding,c.selection.binding)
                self.assertEqual([u.unit_id for u in view.metadata.units],['r3','r1'])
                self.assertEqual([view.metadata.value(r,'n').value for r in ('r3','r1')],[1,2])
                self.assertEqual([d.key()['row_id'] for d in view.grouping.documents],['r1','r3'])
                self.assertEqual(view.profile()['matrix_row_coverage']['total_units'],2)
                self.assertEqual(full.filter_matrix_rows('procedure',statuses=[ResultStatus.NULL]).corpus.selection.row_ids,('r2',))
                self.assertEqual(full.filter_matrix_rows('notes',blank=True).corpus.selection.row_ids,('r1',))
                self.assertEqual(full.filter_metadata('n',equals=0).corpus.selection.row_ids,('r2',))
                self.assertEqual(full.filter_metadata('notes',statuses=[ResultStatus.ABSENT]).corpus.selection.row_ids,('r2',))
                manifest=build_corpus_export(view,format=fmt).manifest()
                self.assertEqual(manifest['recipe']['selection']['column_ids'],['notes','procedure'])
                self.assertEqual(manifest['result']['matrix_binding']['manifest_sha256'],c.selection.binding.manifest_sha256)
                with self.assertRaises(ContractError):
                    view.select_matrix(row_ids=['r2'])
                with self.assertRaises(ContractError):
                    view.select_matrix(column_ids=[])
                with self.assertRaises(ContractError):
                    view.select_records([])
                self.assertEqual(view.select_matrix(row_ids=[]).corpus.records,())
                self.assertEqual(full.corpus,c)
                self.assertEqual(full.workspace.replay(view.recipe()).corpus,view.corpus)

    def test_actual_ml_owner_file_transfer_remains_read_only(self):
        try:
            from ml_lab import data
        except ImportError as exc:
            self.skipTest(f'Actual ML_Lab source/dependencies unavailable: {exc}')
        from nlp_lab.ml_transfer import preview_ml_lab_transfer,ml_lab_transfer_request,finalize_ml_lab_transfer
        with TemporaryDirectory() as temp:
            path=Path(temp)/'procedure.csv'
            with path.open('w',encoding='utf-8',newline='') as f:
                csv.writer(f).writerows([['Procedure','Batch'],['Check, reset ⚡','A'],
                                         ['Retest\r\nthen inspect','B'],['Inspect','A']])
            before=path.read_bytes()
            p=preview_ml_lab_transfer(path,header_mode='present')
            ids={col['title']:col['id'] for col in p['columns']}
            req=ml_lab_transfer_request(p,column_ids=list(ids.values()))
            w=finalize_ml_lab_transfer(path,req,header_mode='present').workspace
            c=w.materialize({'source':w.profile()['source'],'column_ids':[ids['Procedure']]},corpus_id='ml')
            m=w.associate_metadata(c,column_ids=[ids['Batch']])
            view=open_corpus_workspace(c,metadata=m).full_view().filter_metadata(ids['Batch'],equals='A')
            view=view.select_matrix(row_ids=list(reversed(view.corpus.selection.row_ids)))
            artifact=write_corpus_export(view,Path(temp)/'bundle',format='json')
            self.assertEqual([row['original_text'] for row in json.loads(artifact.data)['records']],['Inspect','Check, reset ⚡'])
            self.assertEqual(artifact.manifest()['result']['matrix_binding']['owner'],c.selection.binding.owner)
            self.assertEqual(path.read_bytes(),before)
