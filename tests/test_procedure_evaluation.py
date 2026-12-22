import copy
import json
import unittest

from nlp_lab.contracts import ContractError, EvidenceKind, NativeTextRef
from nlp_lab.corpus import TextCorpus, TextRecord
from nlp_lab.procedures import action_for_span, relation_between, empty_procedure_row, build_procedural_artifact
from nlp_lab.procedure_evaluation import (ProcedureEvaluationConfig, evaluate_procedure,
    validate_procedure_evaluation, parse_procedure_evaluation_config)
from nlp_lab.reference_routes import handle_reference
from nlp_lab.web import create_server


def fixture():
    record = TextRecord.from_text(NativeTextRef('test', '1', 'r'), 'Open close stop')
    return TextCorpus.create('test', [record])


def artifact(corpus, spans=(0,1,2), edges=(), review='accepted', key='gold', status='ok'):
    record = corpus.records[0]
    row = empty_procedure_row(record, analysis_status=status)
    offsets = [(0,4), (5,10), (11,15)]
    actions = {}
    for i in spans:
        a, b = offsets[i]
        action = action_for_span(record, a, b, occurrence_key=key+str(i),
                                 evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        action['review_status'] = review
        row['actions'].append(action)
        actions[i] = action['id']
    for n, (a,b,kind) in enumerate(edges):
        relation = relation_between(record, actions[a], actions[b], relation_kind=kind,
            occurrence_key=key+str(n), evidence_kind=EvidenceKind.HUMAN_ANNOTATION)
        relation['review_status'] = review
        row['relations'].append(relation)
    return build_procedural_artifact(corpus, [row], producer_id=key, producer_revision='1',
                                     evidence_kind=EvidenceKind.HUMAN_ANNOTATION)


class ProcedureEvaluationTests(unittest.TestCase):
    def test_partial_order_and_transitive_equivalence(self):
        corpus = fixture()
        gold = artifact(corpus, edges=[(0,1,'precedes'),(1,2,'precedes')])
        pred = artifact(corpus, edges=[(1,0,'follows'),(2,1,'follows'),(0,2,'precedes')],
                        review='candidate', key='pred')
        report = evaluate_procedure(corpus, gold, pred)
        self.assertEqual(report['micro']['actions']['f1'], 1)
        self.assertAlmostEqual(report['micro']['direct_precedence']['f1'], 0.8)
        self.assertEqual(report['micro']['implied_precedence']['f1'], 1)
        self.assertEqual(report['graph_metrics']['exact_graph_accuracy'], 1)
        validate_procedure_evaluation(json.loads(json.dumps(report)), corpus, gold, pred)
        bad = copy.deepcopy(report)
        bad['records'][0]['exact_graph'] = False
        with self.assertRaises(ContractError):
            validate_procedure_evaluation(bad, corpus, gold, pred)

    def test_reversal_missing_actions_and_structures(self):
        corpus = fixture()
        gold = artifact(corpus, edges=[(0,1,'precedes'),(1,2,'unordered'),(0,2,'conditional_on')])
        pred = artifact(corpus, spans=(0,1), edges=[(1,0,'precedes')], key='pred', review='candidate')
        report = evaluate_procedure(corpus, gold, pred)
        self.assertEqual(report['graph_metrics']['reversed_order_pairs'], 1)
        self.assertEqual(report['micro']['structures']['false_negative'], 2)
        self.assertEqual(report['micro']['actions']['false_negative'], 1)
        self.assertEqual(report['micro']['implied_precedence']['true_positive'], 0)

    def test_symmetric_structure_and_no_mention_order(self):
        corpus = fixture()
        gold = artifact(corpus, edges=[(0,1,'concurrent')])
        pred = artifact(corpus, edges=[(1,0,'concurrent')], key='pred')
        report = evaluate_procedure(corpus, gold, pred)
        self.assertEqual(report['micro']['structures']['f1'], 1)
        self.assertIsNone(report['micro']['implied_precedence']['f1'])

    def test_cycles_unreviewed_and_unavailable(self):
        corpus = fixture()
        gold = artifact(corpus)
        cycle = artifact(corpus, edges=[(0,1,'precedes'),(1,0,'precedes')], key='pred')
        with self.assertRaises(ContractError):
            evaluate_procedure(corpus, gold, cycle)
        report = evaluate_procedure(corpus, gold, cycle, ProcedureEvaluationConfig(cycles='exclude'))
        self.assertEqual(report['excluded'][0]['reason'], 'candidate:cycle')
        self.assertIsNone(report['graph_metrics']['exact_graph_accuracy'])
        with self.assertRaises(ContractError):
            evaluate_procedure(corpus, artifact(corpus, review='candidate'), gold)
        failed = artifact(corpus, spans=(), status='failed', key='failed')
        with self.assertRaises(ContractError):
            evaluate_procedure(corpus, gold, failed)
        self.assertEqual(len(evaluate_procedure(corpus, gold, failed,
            ProcedureEvaluationConfig(unavailable='exclude'))['excluded']), 1)

    def test_ambiguous_and_tampering(self):
        corpus = fixture()
        gold = artifact(corpus)
        pred = artifact(corpus, status='ambiguous', key='pred')
        with self.assertRaises(ContractError):
            evaluate_procedure(corpus, gold, pred)
        self.assertEqual(evaluate_procedure(corpus, gold, pred,
            ProcedureEvaluationConfig(ambiguous='include'))['micro']['actions']['f1'], 1)
        broken = copy.deepcopy(pred)
        broken['records'][0]['actions'][0]['start'] = 1
        with self.assertRaises(ContractError):
            evaluate_procedure(corpus, gold, broken)

    def test_route_and_options(self):
        corpus = fixture()
        gold = artifact(corpus)
        with create_server(corpus=corpus) as server:
            request = {'corpus_sha256':corpus.corpus_sha256,'reference':gold,'candidate':gold,'config':{}}
            result = handle_reference(server, '/api/references/evaluate-procedure', request)
            self.assertEqual(result['graph_metrics']['exact_graph_accuracy'], 1)
            with self.assertRaises(ContractError):
                handle_reference(server, '/api/references/evaluate-procedure',
                                 {**request, 'corpus_sha256':'stale'})
        with self.assertRaises(ContractError):
            parse_procedure_evaluation_config({'cycles':'include'})


if __name__ == '__main__':
    unittest.main()
