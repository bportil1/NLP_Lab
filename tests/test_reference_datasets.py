import copy
import unittest

from nlp_lab.contracts import ContractError, NativeTextRef, _json_digest
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.reference_datasets import (ReferenceSpec, create_reference_dataset, append_reference_event,
    validate_reference_dataset, reference_projection, reference_record_details)
from nlp_lab.reference_routes import handle_reference
from nlp_lab.web import create_server


def fixture():
    return TextCorpus.create('reference-fixture', [
        TextRecord.from_text(NativeTextRef('notes', 'v1', 'a'), '⚡ inspect valve'),
        TextRecord.from_text(NativeTextRef('notes', 'v1', 'b'), 'close lid')])


class ReferenceTests(unittest.TestCase):
    def test_review_disagreement_adjudication_and_invalidation(self):
        corpus = fixture()
        rid = corpus.records[0].record_id
        spec = ReferenceSpec('labels', 'single_label', ('yes', 'no'))
        data = create_reference_dataset(corpus, spec, (rid,))
        def vote(dataset, reviewer, value, **kwargs):
            return append_reference_event(dataset, corpus, record_id=rid, reviewer=reviewer,
                role='annotator', state='annotated', value=value, **kwargs)
        first = vote(data, 'a', 'yes')
        self.assertEqual(data['rows'][0]['status'], 'unreviewed')
        self.assertEqual(first['rows'][0]['status'], 'pending')
        second = vote(first, 'b', 'no')
        self.assertEqual(second['rows'][0]['status'], 'disagreement')
        ids = tuple(second['rows'][0]['reviewer_event_ids'])
        resolved = append_reference_event(second, corpus, record_id=rid, reviewer='c',
            role='adjudicator', state='annotated', value='yes', evidence_event_ids=ids)
        self.assertEqual(reference_projection(resolved, corpus, require_complete=True)['rows'][0]['value'], 'yes')
        with self.assertRaises(ContractError):
            vote(resolved, 'a', 'no')
        prior = reference_record_details(resolved, corpus, rid)['current_annotator_events']['a']
        revised = vote(resolved, 'a', 'no', supersedes=prior)
        self.assertEqual(revised['rows'][0]['value'], 'no')
        self.assertEqual(revised['rows'][0]['resolution'], 'agreement')
        self.assertEqual(len(revised['events']), 4)
        validate_reference_dataset(revised, corpus)

    def test_span_empty_unresolved_and_tampering(self):
        corpus = fixture()
        a, b = [r.record_id for r in corpus.records]
        data = create_reference_dataset(corpus, ReferenceSpec('spans', 'spans', ('action',), 1), (a, b))
        data = append_reference_event(data, corpus, record_id=a, reviewer='r', role='annotator',
            state='annotated', value=[{'start': 2, 'end': 9, 'label': 'action'}])
        data = append_reference_event(data, corpus, record_id=b, reviewer='r', role='annotator',
            state='annotated', value=[])
        self.assertEqual(data['rows'][1]['value'], [])
        self.assertEqual(len(reference_projection(data, corpus, require_complete=True)['rows']), 2)
        with self.assertRaises(ContractError):
            append_reference_event(data, corpus, record_id=b, reviewer='s', role='annotator',
                state='annotated', value=[{'start': 0, 'end': 100, 'label': 'action'}])
        bad = copy.deepcopy(data)
        bad['rows'][0]['value'] = []
        bad['result_sha256'] = _json_digest({k:v for k,v in bad.items() if k != 'result_sha256'})
        with self.assertRaises(ContractError):
            validate_reference_dataset(bad, corpus)
        with self.assertRaises(ContractError):
            validate_reference_dataset(data, TextCorpus.create('other', corpus.records))
        unresolved = append_reference_event(data, corpus, record_id=b, reviewer='s',
            role='annotator', state='unresolved')
        self.assertEqual(unresolved['rows'][1]['status'], 'unresolved')
        with self.assertRaises(ContractError):
            reference_projection(unresolved, corpus, require_complete=True)

    def test_route_and_numeric_validation(self):
        corpus = fixture()
        spec = {'dataset_id':'duration','task':'numeric','labels':[],
                'minimum_reviewers':1,'allow_overlap':False}
        with create_server(corpus=corpus) as server:
            base = {'corpus_sha256':corpus.corpus_sha256}
            data = handle_reference(server, '/api/references/create', {**base, 'spec':spec, 'record_ids':'all'})
            event = {'record_id':corpus.records[0].record_id,'reviewer':'r','role':'annotator',
                     'state':'annotated','value':True,'note':'','supersedes':None,'evidence_event_ids':[]}
            with self.assertRaises(ContractError):
                handle_reference(server, '/api/references/append', {**base, 'dataset':data, 'event':event})
            with self.assertRaises(ContractError):
                handle_reference(server, '/api/references/validate', {'corpus_sha256':'stale','dataset':data})
