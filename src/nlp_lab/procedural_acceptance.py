"""Reproducible native end-to-end procedural acceptance on synthetic input.

The reference spans below are independently declared fixture annotations.
This smoke acceptance does not measure accuracy on real research data.
"""
from __future__ import annotations

import json

from .action_matrix import dense_action_rows, validate_action_matrix
from .contracts import EvidenceKind, _json_digest
from .corpus_workspace import open_corpus_workspace
from .corpus_export import build_corpus_export
from .ingestion import ingest_native_bytes
from .procedures import action_for_span, build_procedural_artifact, empty_procedure_row
from .procedural_workbench import (run_procedural_workbench, review_procedural_workbench,
                                   validate_workbench)
from .procedure_evaluation import ProcedureEvaluationConfig, evaluate_procedure

_SOURCE = [
    {'procedure': 'inspect label "A, B"; reset switch\ninspect lid, reset dial'},
    {'procedure': 'inspect panel; awaiting approval'},
    {'procedure': 'await approval'},
    {'procedure': ''},
    {'procedure': None},
    {},
]
# Exact original-source clauses, explicitly reviewed for this synthetic fixture.
_GOLD = [
    ('inspect label "A, B"', 'reset switch', 'inspect lid', 'reset dial'),
    ('inspect panel',), (), (), (), (),
]


def _rules():
    return {'verbs': ['inspect', 'reset'], 'terms': [
        {'canonical_id': 'inspect', 'label': 'Inspect', 'aliases': ['inspect']},
        {'canonical_id': 'reset', 'label': 'Reset', 'aliases': ['reset']}],
        'target_markers': {}, 'detail_cues': [], 'units': [],
        'english_execution': False}


def _reference(corpus):
    rows = []
    for record, clauses in zip(corpus.records, _GOLD):
        row = empty_procedure_row(record)
        if record.status.value == 'ok':
            row['analysis_status'] = 'ok' if clauses else 'no_match'
        cursor = 0
        for clause in clauses:
            start = record.original_text.index(clause, cursor)
            end = start + len(clause)
            action = action_for_span(record, start, end, occurrence_key='fixture-gold@1',
                                     evidence_kind=EvidenceKind.HUMAN_ANNOTATION,
                                     canonical_id=clause.split()[0])
            action['review_status'] = 'accepted'
            row['actions'].append(action)
            cursor = end
        rows.append(row)
    return build_procedural_artifact(corpus, rows, producer_id='synthetic-reference',
        producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION)


def run_procedural_acceptance():
    """Exercise ingestion through review, projections, evaluation and export."""
    checks = []

    def check(name, condition):
        checks.append({'name': name, 'passed': bool(condition)})

    try:
        ingestion = ingest_native_bytes(json.dumps(_SOURCE, ensure_ascii=False).encode('utf-8'),
            corpus_id='procedural-acceptance', source_id='synthetic-fixture@1',
            format='json', columns=['procedure'])
        corpus = ingestion.corpus
        check('original_states', [r.status.value for r in corpus.records] ==
              ['ok', 'ok', 'ok', 'empty', 'null', 'absent'])
        view = open_corpus_workspace(corpus).full_view()
        export = build_corpus_export(view, format='json')
        export.verify(view)
        check('corpus_export', len(json.loads(export.data)['records']) == len(corpus.records))
        draft = run_procedural_workbench(corpus, _rules())
        initial = validate_workbench(draft.bundle(), corpus)
        actions = [a for row in initial['procedural']['records'] for a in row['actions']]
        check('source_spans', all(
            record.original_text[a['start']:a['end']] == a['text']
            for record, row in zip(corpus.records, initial['procedural']['records'])
            for a in row['actions']))
        check('irregular_clauses', [a['text'] for a in actions] ==
              [clause for clauses in _GOLD for clause in clauses])
        reviewed = review_procedural_workbench(draft, corpus,
            expected_sha256=initial['result_sha256'], reviewer='synthetic-fixture-review',
            decisions=[{'action_id': a['id'], 'status': 'accepted',
                        'note': 'Matches the declared synthetic reference'} for a in actions])
        bundle = validate_workbench(reviewed.bundle(), corpus)
        check('review_replay', len(bundle['reviews']) == 1 and
              all(a['review_status'] == 'accepted' for row in bundle['procedural']['records']
                  for a in row['actions']))
        check('original_draft_unchanged', draft.bundle() == initial)
        matrix = validate_action_matrix(bundle['action_matrix'], corpus, bundle['procedural'])
        dense = dense_action_rows(matrix, corpus, bundle['procedural'])
        check('matrix_missingness', dense[-2:] == [None, None] and
              dense[3] == [0] * len(matrix['features']))
        check('linked_actions', len(bundle['linked_tables']['tables']['actions']) == len(actions))
        # The fixture supplies no execution-order relations. Mention order alone
        # must not become a claim of precedence.
        check('no_inferred_precedence', all(not r['ordering_edges']
              for r in bundle['sequences']['records']))
        evaluation = evaluate_procedure(corpus, _reference(corpus), bundle['procedural'],
            ProcedureEvaluationConfig(unavailable='exclude', ambiguous='include'))
        check('reference_action_alignment', evaluation['micro']['actions']['f1'] == 1.0)
        check('missing_records_excluded', len(evaluation['excluded']) == 2)
        check('graph_agreement', evaluation['graph_metrics']['exact_graph_accuracy'] == 1.0)
        pins = {'corpus_sha256': corpus.corpus_sha256,
                'workbench_sha256': bundle['result_sha256'],
                'evaluation_sha256': evaluation['result_sha256']}
    except Exception as exc:
        checks.append({'name': 'pipeline_exception', 'passed': False,
                       'error_type': type(exc).__name__, 'message': str(exc)})
        pins = {}
    report = {'schema': 'nlp-lab.procedural-acceptance@1',
              'passed': bool(checks) and all(c['passed'] for c in checks),
              'checks': checks, 'pins': pins,
              'scope': 'Synthetic native fixture; no hosted UI or real-data accuracy certification.'}
    return {**report, 'report_sha256': _json_digest(report)}


if __name__ == '__main__':
    report = run_procedural_acceptance()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)
