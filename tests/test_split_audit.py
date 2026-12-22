import copy
import importlib.util
import unittest
from unittest.mock import patch

from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.split_audit import (SplitPolicy, audit_splits, validate_split_audit,
    propose_grouped_splits, run_guarded_modeling, run_audited_folds)
from nlp_lab.experiment_routes import handle_experiment
from nlp_lab.web import create_server
from test_modeling_workbench import fixture, config


def sample(texts):
    return TextCorpus.create('split-test', [
        TextRecord.from_text(NativeTextRef('test', '1', str(i)), t) for i,t in enumerate(texts)])


def splits(ids):
    return {'train':ids[:2], 'validation':ids[2:3], 'test':ids[3:]}


class SplitAuditTests(unittest.TestCase):
    def test_duplicates_groups_and_timestamps(self):
        corpus = sample(['  Open A ', 'other', 'open a', 'last'])
        ids = [r.record_id for r in corpus.records]
        groups = {ids[1]:'same', ids[3]:'same'}
        times = dict(zip(ids, ['2026-01-01T00:00:00Z','2026-01-03T00:00:00Z',
                               '2026-01-02T00:00:00Z','2026-01-04T00:00:00Z']))
        report = audit_splits(corpus, splits(ids), SplitPolicy(require_groups=True, temporal=True),
                              groups=groups, timestamps=times)
        kinds = {v['kind'] for v in report['violations']}
        self.assertTrue({'duplicate_text','group','missing_group','temporal_overlap'} <= kinds)
        self.assertFalse(report['safe'])
        validate_split_audit(report, corpus)
        tampered = copy.deepcopy(report)
        tampered['safe'] = True
        with self.assertRaises(ContractError):
            validate_split_audit(tampered, corpus)

    def test_structural_and_temporal_errors(self):
        corpus = sample(['a','b','c','d'])
        ids = [r.record_id for r in corpus.records]
        with self.assertRaises(ContractError):
            audit_splits(corpus, {'train':[ids[0]],'validation':[],'test':[ids[0]]})
        with self.assertRaises(ContractError):
            audit_splits(corpus, splits(ids), SplitPolicy(temporal=True), timestamps={ids[0]:'2026-01-01'})
        report = audit_splits(corpus, splits(ids), SplitPolicy(temporal=True))
        self.assertIn('missing_timestamp', {v['kind'] for v in report['violations']})
        with self.assertRaises(ContractError):
            propose_grouped_splits(corpus, policy=SplitPolicy(temporal=True))

    def test_group_proposal_is_deterministic_and_transitive(self):
        corpus = sample(['same',' SAME ','different','four','five','six','seven'])
        ids = [r.record_id for r in corpus.records]
        groups = {ids[1]:'g', ids[2]:'g'}
        first = propose_grouped_splits(corpus, groups=groups, seed=7)
        self.assertEqual(first, propose_grouped_splits(corpus, groups=groups, seed=7))
        self.assertTrue(first['safe'])
        membership = {r:p for p,rs in first['splits'].items() for r in rs}
        self.assertEqual(len({membership[r] for r in ids[:3]}), 1)
        with self.assertRaises(ContractError):
            propose_grouped_splits(sample(['same','same']))

    def test_guard_blocks_unsafe_or_changed_split_before_training(self):
        corpus = fixture()
        cfg = config(corpus)
        audit = audit_splits(corpus, {'train':cfg['options']['train_ids'], 'validation':[],
                                      'test':cfg['options']['test_ids']})
        with patch('nlp_lab.split_audit.run_modeling_workbench', side_effect=AssertionError('trained')):
            with self.assertRaisesRegex(ContractError, 'violations'):
                run_guarded_modeling(corpus, None, cfg, audit)
            safe = audit_splits(corpus, audit['splits'], SplitPolicy(duplicates='none'))
            changed = copy.deepcopy(cfg)
            changed['options']['train_ids'].pop()
            with self.assertRaisesRegex(ContractError, 'differ'):
                run_guarded_modeling(corpus, None, changed, safe)
        with patch('nlp_lab.split_audit.run_modeling_workbench', return_value={'ok':True}):
            result = run_guarded_modeling(corpus, None, cfg, safe)
            self.assertEqual(result['result'], {'ok':True})

    def test_fold_guards_reject_holdout_and_multiple_parameters(self):
        corpus = fixture()
        cfg = config(corpus)
        audit = audit_splits(corpus, {'train':cfg['options']['train_ids'], 'validation':[],
                                      'test':cfg['options']['test_ids']}, SplitPolicy(duplicates='none'))
        folds = [{'train':cfg['options']['train_ids'][:2], 'validation':cfg['options']['test_ids']},
                 {'train':cfg['options']['train_ids'][2:], 'validation':cfg['options']['train_ids'][:2]}]
        with self.assertRaisesRegex(ContractError, 'within training'):
            run_audited_folds(corpus, cfg, audit, folds)
        cfg['parameter_grid'] = {'alpha':[1,2]}
        with self.assertRaisesRegex(ContractError, 'fixed parameter'):
            run_audited_folds(corpus, cfg, audit, folds)

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_real_fold_vectorizers_are_train_only(self):
        from threadpoolctl import threadpool_limits
        corpus = sample([('open valve' if i % 2 == 0 else 'close lid') + ' unique' + str(i)
                         for i in range(12)])
        ids = [r.record_id for r in corpus.records]
        cfg = config(corpus)
        cfg['options']['train_ids'] = ids[:8]
        cfg['options']['test_ids'] = ids[8:]
        cfg['target']['decisions'] = {rid:['a' if i % 2 == 0 else 'b'] for i,rid in enumerate(ids)}
        audit = audit_splits(corpus, {'train':ids[:8], 'validation':[], 'test':ids[8:]})
        folds = [{'train':ids[:4], 'validation':ids[4:8]}, {'train':ids[4:8], 'validation':ids[:4]}]
        with threadpool_limits(limits=1):
            report = run_audited_folds(corpus, cfg, audit, folds)
        self.assertEqual(len(report['folds']), 2)
        self.assertEqual(report['unvalidated_training_ids'], [])
        for fold, held in zip(report['folds'], [range(4,8), range(4)]):
            terms = {t['term'] for t in fold['result']['model']['terms']}
            self.assertTrue(all('unique' + str(i) not in terms for i in held))

    def test_missing_blank_and_route(self):
        corpus = sample(['a','', 'c','d'])
        records = list(corpus.records)
        records[2] = TextRecord(records[2].reference, ResultStatus.NULL, None)
        corpus = TextCorpus.create(corpus.corpus_id, records)
        ids = [r.record_id for r in corpus.records]
        with create_server(corpus=corpus) as server:
            report = handle_experiment(server, '/api/experiments/audit-split', {
                'corpus_sha256':corpus.corpus_sha256, 'splits':splits(ids), 'policy':{},
                'groups':{}, 'timestamps':{}})
            self.assertFalse(report['safe'])
            self.assertIn('missing_text', {v['kind'] for v in report['violations']})
            self.assertIn('blank_text', {v['kind'] for v in report['warnings']})


if __name__ == '__main__':
    unittest.main()
