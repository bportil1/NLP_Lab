"""NLP-07P source-bound action feature exchange."""
import copy
import unittest

from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.action_terminology import ActionTerm, TerminologyConfig, normalize_action_terms
from nlp_lab.action_matrix import ActionMatrixConfig, build_action_matrix
from nlp_lab.contracts import ContractError
from nlp_lab.feature_transfer import verify_ml_lab_feature_decode
from nlp_lab.ml_action_transfer import build_ml_action_feature_transfer
from test_feature_transfer import binding
import test_contracts as fixtures


def prepare(rows=('r3', 'r2', 'r1'), config=ActionMatrixConfig()):
    source, corpus = binding(rows=rows)
    candidates = extract_action_candidates(corpus, ActionExtractionConfig(('checked', 'reset')))
    normalized = normalize_action_terms(corpus, candidates, TerminologyConfig((
        ActionTerm('check', 'Check', ('checked',)), ActionTerm('reset', 'Reset', ('reset',)))))
    return source, corpus, normalized, build_action_matrix(corpus, normalized, config)


@unittest.skipUnless(fixtures.SHARED, 'Compatible real PAH_Shared source required')
class ActionTransferTests(unittest.TestCase):
    def test_join_preserves_source_and_provenance(self):
        source, corpus, procedural, matrix = prepare()
        before = source.payload()
        result = build_ml_action_feature_transfer(source, corpus, matrix, procedural, text_column_id='procedure')
        decoded, audit = result.verify(), result.manifest()
        self.assertEqual(source.payload(), before)
        self.assertEqual([r['id'] for r in decoded['rows']], before['manifest']['row_ids'])
        self.assertEqual(audit['action_provenance']['feature_ids'], [f['feature_id'] for f in matrix['features']])
        self.assertEqual(audit['action_provenance']['procedural_sha256'], procedural['result_sha256'])
        self.assertFalse(audit['registered_with_ml_lab'])
        self.assertEqual(len(audit['feature_columns']), len(matrix['features']))
        states = {r['row_id']: r['state'] for r in audit['feature_states']}
        self.assertEqual(states['r1'], 'observed')
        self.assertIn(states['r2'], ('null', 'absent'))
        for row in decoded['rows']:
            if states[row['id']] in ('null', 'absent', 'unmapped', 'ambiguous'):
                self.assertTrue(all(row['values'][c['id']] is None for c in audit['feature_columns']))

    def test_subset_and_budget(self):
        source, corpus, procedural, matrix = prepare(rows=('r1',))
        result = build_ml_action_feature_transfer(source, corpus, matrix, procedural,
                                                  text_column_id='procedure', format='csv')
        states = {r['row_id']: r['state'] for r in result.manifest()['feature_states']}
        self.assertEqual(states['r2'], 'not_selected')
        self.assertEqual(states['r3'], 'not_selected')
        self.assertEqual(result.payload()['manifest']['format'], 'csv')
        with self.assertRaisesRegex(ContractError, 'budget'):
            build_ml_action_feature_transfer(source, corpus, matrix, procedural,
                                             text_column_id='procedure', max_materialized_cells=0)

    def test_tampering_configuration_and_empty_vocabulary(self):
        source, corpus, procedural, matrix = prepare()
        bad = copy.deepcopy(matrix)
        bad['rows'][0]['status'] = 'observed' if bad['rows'][0]['status'] != 'observed' else 'null'
        for candidate, config in ((bad, ActionMatrixConfig()), (matrix, ActionMatrixConfig(('open',)))):
            with self.assertRaises(ContractError):
                build_ml_action_feature_transfer(source, corpus, candidate, procedural, config,
                                                text_column_id='procedure')
        config = ActionMatrixConfig(())
        empty = build_action_matrix(corpus, procedural, config)
        with self.assertRaisesRegex(ContractError, 'at least one'):
            build_ml_action_feature_transfer(source, corpus, empty, procedural, config, text_column_id='procedure')
        with self.assertRaisesRegex(ContractError, 'selected source text column'):
            build_ml_action_feature_transfer(source, corpus, matrix, procedural, text_column_id='notes')

    def test_owner_decoder_when_available(self):
        try:
            import ml_lab.data
        except ImportError:
            self.skipTest('Local ML_Lab source required')
        source, corpus, procedural, matrix = prepare()
        result = build_ml_action_feature_transfer(source, corpus, matrix, procedural, text_column_id='procedure')
        self.assertTrue(verify_ml_lab_feature_decode(result))
