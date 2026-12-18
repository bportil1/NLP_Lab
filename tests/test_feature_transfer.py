"""NLP-03J source-bound feature round trip and owner interoperability."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nlp_lab.contracts import ContractError, _json_digest
from nlp_lab.count_vectorization import fit_transform_count_corpus
from nlp_lab.tfidf import fit_tfidf, transform_tfidf
from nlp_lab.embeddings import LocalWordEmbeddingProvider, embed_corpus
from nlp_lab.feature_transfer import (build_ml_feature_transfer,
    open_ml_feature_transfer, verify_ml_lab_feature_decode, write_ml_feature_transfer,
    feature_labels_from_fitted_model)
from nlp_lab.ml_transfer import open_ml_lab_transfer
import test_contracts as fixtures


def binding(*, columns=('procedure',), rows=('r3','r2','r1')):
    transfer = open_ml_lab_transfer(fixtures.SharedBindingTests().export('tsv'))
    ids = list(columns)
    corpus = transfer.workspace.materialize(
        {'source': transfer.workspace.profile()['source'], 'column_ids': ids},
        corpus_id='feature-corpus', row_ids=list(rows))
    return transfer, corpus


@unittest.skipUnless(fixtures.SHARED, 'Compatible real PAH_Shared source required')
class FeatureTransferTests(unittest.TestCase):
    def test_count_join_is_by_source_row_not_representation_order(self):
        source, corpus = binding()
        model, matrix = fit_transform_count_corpus(corpus)
        matrix['rows'].reverse()
        matrix['result_sha256'] = _json_digest({k:v for k,v in matrix.items() if k != 'result_sha256'})
        result = build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure', feature_prefix='term')
        decoded = result.verify()
        self.assertEqual([r['id'] for r in decoded['rows']], list(source.workspace.available.row_ids))
        self.assertEqual([c['title'] for c in decoded['columns'][:3]],
                         [c['title'] for c in source.payload()['manifest']['columns']])
        self.assertEqual(len(decoded['columns']), len(source.payload()['manifest']['columns']) + len(model['terms']))
        states = {r['row_id']:r['state'] for r in result.manifest()['feature_states']}
        self.assertEqual(states['r1'], 'observed')
        self.assertEqual(states['r2'], 'missing')
        self.assertEqual(states['r3'], 'missing')
        self.assertTrue(all(decoded['rows'][1]['values'].get(c['id']) is None for c in result.manifest()['feature_columns']))
        self.assertTrue(all(decoded['rows'][2]['values'].get(c['id']) is None for c in result.manifest()['feature_columns']))
        self.assertEqual(source.payload()['manifest']['row_ids'], [r['id'] for r in decoded['rows']])
        self.assertNotEqual(source.payload()['manifest']['sha256'], result.payload()['manifest']['sha256'])

    def test_selected_row_subset_is_absent_not_null(self):
        source, corpus = binding(rows=('r1',))
        model, matrix = fit_transform_count_corpus(corpus)
        result = build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure')
        state = {s['row_id']:s['state'] for s in result.manifest()['feature_states']}
        self.assertEqual(state, {'r1':'observed','r2':'not_selected','r3':'not_selected'})
        decoded = result.verify()
        feature = result.manifest()['feature_columns'][0]['id']
        self.assertNotIn(feature, decoded['rows'][1]['values'])
        self.assertNotIn(feature, decoded['rows'][2]['values'])
        self.assertIn(feature, decoded['rows'][0]['values'])

    def test_multicolumn_corpus_explicit_single_column_join(self):
        source, corpus = binding(columns=('notes', 'procedure'))
        _, matrix = fit_transform_count_corpus(corpus)
        result = build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure')
        self.assertEqual(len(result.manifest()['feature_states']), len(source.workspace.available.row_ids))
        self.assertEqual(len(result.manifest()['feature_columns']), matrix['shape'][1])

    def test_tfidf_and_embedding_document_export(self):
        source, corpus = binding(rows=('r1',))
        tfidf = transform_tfidf(corpus, fit_tfidf(corpus))
        result = build_ml_feature_transfer(source, corpus, tfidf, text_column_id='procedure', format='csv')
        self.assertEqual(result.payload()['manifest']['format'], 'csv')
        provider = LocalWordEmbeddingProvider({'open':(1., 2.), 'close':(3., 4.), 'retest':(2., 1.)})
        embedded = embed_corpus(corpus, provider)
        emb = build_ml_feature_transfer(source, corpus, embedded, text_column_id='procedure')
        self.assertEqual(len(emb.manifest()['feature_columns']), 2)
        self.assertTrue(any(s['state'] in ('observed','unavailable') for s in emb.manifest()['feature_states']))
        bad = embed_corpus(corpus, provider, level='word')
        with self.assertRaisesRegex(ContractError, 'document embedding'):
            build_ml_feature_transfer(source, corpus, bad, text_column_id='procedure')

    def test_wrong_revision_or_tampered_text_rejected(self):
        source, corpus = binding(rows=('r1',))
        _, matrix = fit_transform_count_corpus(corpus)
        matrix['corpus_sha256'] = 'fake'
        matrix['result_sha256'] = _json_digest({k:v for k,v in matrix.items() if k != 'result_sha256'})
        with self.assertRaisesRegex(ContractError, 'pinned'):
            build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure')
        _, matrix = fit_transform_count_corpus(corpus)
        matrix['rows'][0]['text_sha256'] = 'wrong'
        matrix['result_sha256'] = _json_digest({k:v for k,v in matrix.items() if k != 'result_sha256'})
        with self.assertRaisesRegex(ContractError, 'text or missingness'):
            build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure')
        matrix = fit_transform_count_corpus(corpus)[1]
        with self.assertRaisesRegex(ContractError, 'selected source text column'):
            build_ml_feature_transfer(source, corpus, matrix, text_column_id='notes')

    def test_feature_names_budget_and_collision(self):
        source, corpus = binding(rows=('r1',))
        _, matrix = fit_transform_count_corpus(corpus)
        width = matrix['shape'][1]
        with self.assertRaisesRegex(ContractError, 'Feature label count'):
            build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure', feature_labels=['one'])
        with self.assertRaisesRegex(ContractError, 'budget'):
            build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure', max_materialized_cells=0)
        labels = [f'col{i}' for i in range(width)]
        result = build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure', feature_labels=labels)
        self.assertEqual([c['label'] for c in result.manifest()['feature_columns']], labels)
        with self.assertRaisesRegex(ContractError, 'nonempty'):
            build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure', feature_labels=labels,
                                      feature_prefix='')

    def test_fitted_model_feature_labels_reject_mismatched_revision(self):
        source, corpus = binding(rows=('r1',))
        model, matrix = fit_transform_count_corpus(corpus)
        labels = feature_labels_from_fitted_model(model, matrix)
        self.assertEqual(labels, [term['term'] for term in model['terms']])
        result = build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure',
                                           feature_labels=labels)
        self.assertEqual(result.manifest()['feature_columns'][0]['label'], labels[0])
        bad_model = copy.deepcopy(model)
        bad_model['model_sha256'] = '0' * 64
        with self.assertRaisesRegex(ContractError, 'does not match'):
            feature_labels_from_fitted_model(bad_model, matrix)

    def test_reject_forged_source_text_and_numeric_unsafe_values(self):
        source, corpus = binding(rows=('r1',))
        model, matrix = fit_transform_count_corpus(corpus)
        rows = matrix['rows']
        rows[0]['entries'][0][1] = 2**60
        matrix['result_sha256'] = _json_digest({k:v for k,v in matrix.items() if k != 'result_sha256'})
        with self.assertRaisesRegex(ContractError, 'cannot be represented'):
            build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure')
        _, matrix = fit_transform_count_corpus(corpus)
        from nlp_lab.corpus import TextRecord, TextCorpus
        from nlp_lab.contracts import ResultStatus
        ref = corpus.records[0].reference
        changed = TextCorpus(corpus.corpus_id, (TextRecord.from_text(ref, 'invented text'),), selection=corpus.selection)
        matrix['corpus_sha256'] = changed.corpus_sha256
        matrix['rows'][0]['text_sha256'] = changed.records[0].text_sha256
        matrix['result_sha256'] = _json_digest({k:v for k,v in matrix.items() if k != 'result_sha256'})
        with self.assertRaisesRegex(ContractError, 'differ from original ML_Lab'):
            build_ml_feature_transfer(source, changed, matrix, text_column_id='procedure')

    def test_explicit_export_roundtrip_and_tamper(self):
        source, corpus = binding(rows=('r1',))
        _, matrix = fit_transform_count_corpus(corpus)
        result = build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'derived'
            write_ml_feature_transfer(result, path)
            self.assertEqual(open_ml_feature_transfer(path).payload(), result.payload())
            with self.assertRaisesRegex(ContractError, 'new directory'):
                write_ml_feature_transfer(result, path)
            text = path / 'matrix.tsv'
            text.write_text(text.read_text(encoding='utf-8') + 'extra\n', encoding='utf-8')
            with self.assertRaises(ContractError):
                open_ml_feature_transfer(path)

    def test_optional_owner_decode_is_exact_and_no_publication(self):
        source, corpus = binding(rows=('r1',))
        _, matrix = fit_transform_count_corpus(corpus)
        result = build_ml_feature_transfer(source, corpus, matrix, text_column_id='procedure')
        try:
            from ml_lab.data import decode_working_matrix_export
        except ImportError:
            with self.assertRaises(ContractError):
                verify_ml_lab_feature_decode(result)
        else:
            decoded = verify_ml_lab_feature_decode(result)
            self.assertEqual(decoded['rows'], result.verify()['rows'])
            self.assertFalse(result.manifest()['registered_with_ml_lab'])


if __name__ == '__main__':
    unittest.main()
