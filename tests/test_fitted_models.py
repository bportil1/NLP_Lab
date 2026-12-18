import copy
import json
import tempfile
import unittest
from pathlib import Path

from nlp_lab.contracts import ContractError
from nlp_lab.count_vectorization import fit_count_vectorizer, transform_count_corpus
from nlp_lab.fitted_models import (bundle_fitted_model, load_fitted_model, save_fitted_model,
                                   transform_with_fitted_model, unbundle_fitted_model)
from nlp_lab.tfidf import fit_tfidf, transform_tfidf
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.contracts import NativeTextRef


class FittedModelsTests(unittest.TestCase):
    def corpus(self):
        return TextCorpus.create('training', [TextRecord.from_text(NativeTextRef('local', '1', 'r1'), 'alpha beta'), TextRecord.from_text(NativeTextRef('local', '1', 'r2'), 'beta beta')])

    def test_count_roundtrip(self):
        corpus = self.corpus()
        model = fit_count_vectorizer(corpus)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model.json'
            save_fitted_model(path, model)
            loaded = load_fitted_model(path)
            self.assertEqual(model, loaded)
            self.assertEqual(transform_count_corpus(corpus, model), transform_with_fitted_model(corpus, loaded))

    def test_tfidf_roundtrip(self):
        corpus = self.corpus()
        model = fit_tfidf(corpus)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model.json'
            save_fitted_model(path, model)
            self.assertEqual(transform_tfidf(corpus, model), transform_with_fitted_model(corpus, load_fitted_model(path)))

    def test_no_overwrite_without_explicit_permission(self):
        model = fit_count_vectorizer(self.corpus())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model.json'
            save_fitted_model(path, model)
            with self.assertRaises(FileExistsError):
                save_fitted_model(path, model)
            save_fitted_model(path, model, overwrite=True)

    def test_tampered_bundle(self):
        bundle = bundle_fitted_model(fit_count_vectorizer(self.corpus()))
        bundle['model_kind'] = 'tfidf'
        with self.assertRaises(ContractError):
            unbundle_fitted_model(bundle)

    def test_tampered_model(self):
        model = fit_count_vectorizer(self.corpus())
        model['terms'][0]['term'] = 'tampered'
        with self.assertRaises(ContractError):
            bundle_fitted_model(model)

    def test_reject_unsupported_model(self):
        with self.assertRaises(ContractError):
            bundle_fitted_model({'schema': 'unknown'})

    def test_reject_invalid_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bad.json'
            path.write_text('{not json}')
            with self.assertRaises(ContractError):
                load_fitted_model(path)

    def test_no_refitting(self):
        corpus = self.corpus()
        model = fit_count_vectorizer(corpus)
        original = copy.deepcopy(model)
        result = transform_with_fitted_model(corpus, model)
        self.assertEqual(model, original)
        self.assertEqual(result['shape'][1], len(model['terms']))

if __name__ == '__main__':
    unittest.main()
