import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from nlp_lab.contracts import ContractError, _json_digest
from nlp_lab.experiment_archive import (build_bundle, validate_bundle, compare_bundle,
    bundle_zip_bytes, read_bundle_bytes, save_bundle, load_bundle)


def sealed(body):
    return {**body, 'result_sha256':_json_digest(body)}


def model(accuracy, test=('c',), corpus='a'*64):
    return sealed({'schema':'nlp-lab.modeling-workbench@1', 'corpus_sha256':corpus,
        'task':'classification', 'config':{'task':'classification',
        'options':{'train_ids':['a','b'], 'test_ids':list(test)}, 'target':{'id':'label'}},
        'report':{'classification':{'metrics':{'accuracy':accuracy}}}})


class ArchiveTests(unittest.TestCase):
    def test_comparison_and_context(self):
        bundle = build_bundle({'a':model(.5), 'b':model(.75), 'c':model(1, ('d',))})
        report = compare_bundle(bundle, baseline=['a',''])
        self.assertEqual(report['rows'][1]['deltas'], {'accuracy':.25})
        self.assertEqual(report['rows'][1]['directional_change'], {'accuracy':'improved'})
        self.assertFalse(report['rows'][2]['comparable_to_baseline'])
        self.assertEqual(report['rows'][2]['deltas'], {})
        with self.assertRaises(ContractError):
            compare_bundle(bundle, baseline=['missing',''])
        with self.assertRaises(ContractError):
            compare_bundle(bundle, directions={'accuracy':'sideways'})

    def test_integrity_and_detachment(self):
        artifact = model(.5)
        bundle = build_bundle({'a':artifact})
        artifact['report']['classification']['metrics']['accuracy'] = 1
        validate_bundle(bundle)
        bundle['manifest'][0]['sha256'] = '0'*64
        with self.assertRaises(ContractError):
            validate_bundle(bundle)
        with self.assertRaises(ContractError):
            build_bundle({'a':artifact})

    def test_zip_and_atomic_files(self):
        bundle = build_bundle({'a':model(.5)})
        raw = bundle_zip_bytes(bundle)
        self.assertEqual(raw, bundle_zip_bytes(bundle))
        self.assertEqual(read_bundle_bytes(raw), bundle)
        with self.assertRaises(ContractError):
            read_bundle_bytes(raw, max_bytes=10)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bundle'
            save_bundle(path, bundle, format='zip')
            self.assertEqual(load_bundle(path), bundle)
            with self.assertRaises(FileExistsError):
                save_bundle(path, bundle)
            save_bundle(path, bundle, overwrite=True)
            self.assertEqual(load_bundle(path), bundle)

    def test_reject_unexpected_zip_and_duplicate_json(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            archive.writestr('manifest.json', '{}')
            archive.writestr('../escape', 'x')
        with self.assertRaises(ContractError):
            read_bundle_bytes(stream.getvalue())
        with self.assertRaises(ContractError):
            read_bundle_bytes(b'{"schema":1,"schema":2}')

    def test_benchmark_scope(self):
        def bench(seconds, options):
            return sealed({'schema':'nlp-lab.resource-benchmark@1', 'corpus_sha256':'a'*64,
                'cases':[{'name':'case','task':'tokenize'}], 'options':options,
                'results':[{'name':'case','status':'ok','summary':{'wall_median_seconds':seconds}}]})
        report = compare_bundle(build_bundle({'a':bench(2, {}), 'b':bench(1, {}), 'c':bench(1, {'threads':2})}))
        self.assertEqual(report['rows'][1]['directional_change']['wall_median_seconds'], 'improved')
        self.assertFalse(report['rows'][2]['comparable_to_baseline'])

    def test_plan_only_has_no_comparison(self):
        body = {'schema':'nlp-lab.experiment-plan@1'}
        bundle = build_bundle({'plan':{**body, 'plan_sha256':_json_digest(body)}})
        with self.assertRaises(ContractError):
            compare_bundle(bundle)
