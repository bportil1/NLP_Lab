import importlib.util
import unittest

from nlp_lab.action_extraction import ActionExtractionConfig, extract_action_candidates
from nlp_lab.classification_targets import TargetDecision, TargetLabel, TargetSpec
from nlp_lab.contracts import ContractError, NativeTextRef
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.ml_supervised import SupervisedOptions
from nlp_lab.procedural_classification import project_classification_units, classify_procedural


def fixture():
    texts = ['inspect valve', 'inspect seal', 'inspect rareword',
             'close valve', 'close lid', 'close rareother']
    corpus = TextCorpus.create('test', [TextRecord.from_text(NativeTextRef('test', 'v1', str(i)), t)
                                       for i, t in enumerate(texts)])
    artifact = extract_action_candidates(corpus, ActionExtractionConfig(('inspect', 'close')))
    return corpus, artifact


class ProceduralClassificationTests(unittest.TestCase):
    def test_projection_and_policy(self):
        corpus, artifact = fixture()
        empty, links, excluded = project_classification_units(corpus, artifact, unit='action')
        self.assertEqual(len(empty.records), 0)
        self.assertEqual(len(excluded), 6)
        projected, links, excluded = project_classification_units(
            corpus, artifact, unit='action', review_statuses=('candidate',))
        self.assertEqual(len(projected.records), 6)
        for r, link in zip(projected.records, links):
            original = next(x for x in corpus.records if x.record_id == link['source_record_id'])
            self.assertEqual(r.original_text, original.original_text[link['start']:link['end']])
        with self.assertRaises(ContractError):
            project_classification_units(corpus, artifact, unit='action', review_statuses=('rejected',))

    def test_source_group_split(self):
        corpus = TextCorpus.create('test', [TextRecord.from_text(
            NativeTextRef('test', 'v1', '1'), 'inspect valve; close lid')])
        artifact = extract_action_candidates(corpus, ActionExtractionConfig(('inspect', 'close')))
        ids = tuple(a['id'] for a in artifact['records'][0]['actions'])
        options = SupervisedOptions('ridge', ids[:1], ids[1:], 100)
        with self.assertRaisesRegex(ContractError, 'share a source'):
            classify_procedural(corpus, artifact, TargetSpec('x', (TargetLabel('a', 'A'),)),
                                (), options, unit='action', review_statuses=('candidate',),
                                parameter_grid={'alpha':[1.0]})

    @unittest.skipUnless(importlib.util.find_spec('ml_lab'), 'Local ML_Lab required')
    def test_action_and_procedure_training(self):
        from threadpoolctl import threadpool_limits
        corpus, artifact = fixture()
        spec = TargetSpec('type', (TargetLabel('inspect', 'Inspect'), TargetLabel('close', 'Close')))
        for unit in ('action', 'procedure'):
            _, links, _ = project_classification_units(corpus, artifact, unit=unit,
                                                       review_statuses=('candidate',))
            ids = tuple(l['unit_id'] for l in links)
            decisions = tuple(TargetDecision(rid, ('inspect' if i < 3 else 'close',), 'reviewer')
                              for i, rid in enumerate(ids))
            options = SupervisedOptions('ridge', (ids[0], ids[1], ids[3], ids[4]),
                                        (ids[2], ids[5]), 1000)
            with threadpool_limits(limits=1):
                result = classify_procedural(corpus, artifact, spec, decisions, options, unit=unit,
                    review_statuses=('candidate',), parameter_grid={'alpha':[1.0]})
            self.assertEqual([p['unit_id'] for p in result['predictions']], [ids[2], ids[5]])
            self.assertNotIn('rareword', {t['term'] for t in result['text_model']['terms']})
