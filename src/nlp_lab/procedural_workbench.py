"""NLP-07Q: local procedural workbench composition and review.

Runs are detached, source-pinned drafts. All analysis is explicit. The
workbench never writes source data or registers a foreign dataset.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json

from .action_arguments import ArgumentExtractionConfig, ArgumentRule, extract_action_arguments
from .action_extraction import ActionExtractionConfig, extract_action_candidates, inspect_action_candidates
from .action_matrix import ActionMatrixConfig, build_action_matrix
from .action_relations import build_linked_action_tables
from .action_sequences import reconstruct_action_sequences
from .action_terminology import ActionTerm, TerminologyConfig, normalize_action_terms
from .contracts import ContractError, EvidenceKind, _id, _json, _json_digest
from .corpus import TextCorpus
from .execution_states import classify_execution_candidates, english_execution_config
from .ml_action_transfer import build_ml_action_feature_transfer
from .procedural_structures import project_procedural_structures
from .procedure_details import DetailConfig, DetailCue, extract_procedure_details
from .procedures import build_procedural_artifact

SCHEMA = 'nlp-lab.procedural-workbench@1'


def _strings(value, name):
    if not isinstance(value, list) or any(type(v) is not str for v in value):
        raise ContractError(f'{name} must be an array of strings')
    return tuple(value)


def parse_workbench_config(value):
    """Parse explicit local rules. No vocabulary is inferred from the corpus."""
    fields = {'verbs', 'terms', 'target_markers', 'detail_cues', 'units', 'english_execution'}
    if not isinstance(value, dict) or set(value) != fields:
        raise ContractError('Provide verbs, terms, target_markers, detail_cues, units and english_execution')
    verbs = _strings(value['verbs'], 'verbs')
    extraction = ActionExtractionConfig(verbs)
    if not isinstance(value['terms'], list) or not isinstance(value['target_markers'], dict):
        raise ContractError('terms must be an array and target_markers an object')
    terms = []
    for term in value['terms']:
        if not isinstance(term, dict) or set(term) != {'canonical_id', 'label', 'aliases'}:
            raise ContractError('Each term needs canonical_id, label and aliases')
        terms.append(ActionTerm(term['canonical_id'], term['label'], _strings(term['aliases'], 'aliases')))
    terminology = TerminologyConfig(tuple(terms))
    rules = tuple(ArgumentRule(verb, _strings(markers, 'target markers'))
                  for verb, markers in value['target_markers'].items())
    arguments = ArgumentExtractionConfig(rules) if rules else None
    if not isinstance(value['detail_cues'], list):
        raise ContractError('detail_cues must be an array')
    cues = []
    for cue in value['detail_cues']:
        if not isinstance(cue, dict) or set(cue) != {'role', 'text'}:
            raise ContractError('Each detail cue needs role and text')
        cues.append(DetailCue(cue['role'], cue['text']))
    units = _strings(value['units'], 'units')
    if units and not cues:
        raise ContractError('Units require detail cues')
    details = DetailConfig(tuple(cues), units) if cues else None
    if type(value['english_execution']) is not bool:
        raise ContractError('english_execution must be boolean')
    execution = english_execution_config(verbs) if value['english_execution'] else None
    return extraction, terminology, arguments, details, execution


@dataclass(frozen=True)
class ProceduralWorkbench:
    """Immutable serialized result; accessors return independent copies."""
    _json: str = field(repr=False)

    def bundle(self):
        return json.loads(self._json)

    def inspect(self, corpus: TextCorpus, record_id: str):
        bundle = self.bundle()
        # Inspection only checks the source pin and envelope. Full deterministic
        # replay is available through validate_workbench at export/review boundaries.
        if (bundle.get('corpus_id') != corpus.corpus_id
                or bundle.get('corpus_sha256') != corpus.corpus_sha256
                or bundle.get('result_sha256') != _json_digest(
                    {k:v for k,v in bundle.items() if k != 'result_sha256'})):
            raise ContractError('Workbench source or checksum changed')
        for record, row in zip(corpus.records, bundle['procedural']['records']):
            if record.record_id == record_id:
                return {'record_id': record_id, 'original_text': record.original_text,
                        'source_status': record.status.value, 'procedure': row,
                        'sequence': next(r for r in bundle['sequences']['records'] if r['record_id'] == record_id)}
        raise ContractError('Unknown source record')


def _seal(body):
    return {**body, 'result_sha256': _json_digest(body)}


def _assemble(corpus, config, procedural, inspection, reviews):
    matrix_config = ActionMatrixConfig()
    return _seal({'schema': SCHEMA, 'corpus_id': corpus.corpus_id,
        'corpus_sha256': corpus.corpus_sha256,
        'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
        'config': json.loads(_json(config)), 'reviews': reviews,
        'procedural': procedural, 'extraction_inspection': inspection,
        'sequences': reconstruct_action_sequences(corpus, procedural),
        'structures': project_procedural_structures(corpus, procedural),
        'action_matrix': build_action_matrix(corpus, procedural, matrix_config),
        'linked_tables': build_linked_action_tables(corpus, procedural)})


def _initial_bundle(corpus, config):
    if not isinstance(corpus, TextCorpus):
        raise ContractError('Expected canonical text corpus')
    extraction, terminology, arguments, details, execution = parse_workbench_config(config)
    procedural = extract_action_candidates(corpus, extraction)
    inspection = inspect_action_candidates(corpus, extraction)
    if arguments:
        procedural = extract_action_arguments(corpus, procedural, arguments)
    if details:
        procedural = extract_procedure_details(corpus, procedural, details)
    if execution:
        procedural = classify_execution_candidates(corpus, procedural, execution)
    procedural = normalize_action_terms(corpus, procedural, terminology)
    return _assemble(corpus, config, procedural, inspection, [])


def run_procedural_workbench(corpus: TextCorpus, config: dict) -> ProceduralWorkbench:
    return ProceduralWorkbench(_json(_initial_bundle(corpus, config)))


def validate_workbench(bundle, corpus):
    if (not isinstance(bundle, dict) or set(bundle) != {'schema', 'corpus_id', 'corpus_sha256',
            'selection_sha256', 'config', 'reviews', 'procedural', 'extraction_inspection',
            'sequences', 'structures', 'action_matrix', 'linked_tables', 'result_sha256'}
            or bundle['schema'] != SCHEMA
            or bundle['result_sha256'] != _json_digest({k:v for k,v in bundle.items() if k != 'result_sha256'})):
        raise ContractError('Invalid workbench checksum or schema')
    if not isinstance(bundle['reviews'], list):
        raise ContractError('Invalid review history')
    expected = _initial_bundle(corpus, bundle['config'])
    for review in bundle['reviews']:
        if (not isinstance(review, dict) or set(review) !=
                {'parent_workbench_sha256', 'reviewer', 'decisions'}):
            raise ContractError('Invalid review history entry')
        if review['parent_workbench_sha256'] != expected['result_sha256']:
            raise ContractError('Review parent revision changed')
        expected = _review_bundle(expected, corpus, review['decisions'], review['reviewer'])
    if expected != bundle:
        raise ContractError('Workbench source or projections changed')
    return bundle


def review_procedural_workbench(workbench: ProceduralWorkbench, corpus: TextCorpus, *,
                                expected_sha256: str, decisions: list, reviewer: str) -> ProceduralWorkbench:
    """Apply explicit review statuses to a new draft, preserving source spans."""
    bundle = validate_workbench(workbench.bundle(), corpus)
    if expected_sha256 != bundle['result_sha256']:
        raise ContractError('Workbench revision changed')
    return ProceduralWorkbench(_json(_review_bundle(bundle, corpus, decisions, reviewer)))


def _review_bundle(bundle, corpus, decisions, reviewer):
    expected_sha256 = bundle['result_sha256']
    _id(reviewer, 'reviewer')
    if not isinstance(decisions, list) or not decisions:
        raise ContractError('Provide review decisions')
    rows = copy.deepcopy(bundle['procedural']['records'])
    actions = {a['id']: a for row in rows for a in row['actions']}
    seen = set()
    for decision in decisions:
        if (not isinstance(decision, dict) or set(decision) != {'action_id', 'status', 'note'}
                or type(decision['action_id']) is not str or decision['action_id'] not in actions
                or decision['action_id'] in seen or decision['status'] not in ('accepted', 'rejected', 'needs_review')
                or type(decision['note']) is not str):
            raise ContractError('Invalid or duplicate action review decision')
        seen.add(decision['action_id'])
        actions[decision['action_id']]['review_status'] = decision['status']
    review = {'parent_workbench_sha256': expected_sha256, 'reviewer': reviewer,
              'decisions': json.loads(_json(decisions))}
    procedural = build_procedural_artifact(corpus, rows, producer_id='nlp-lab.workbench-review',
        producer_revision='1', evidence_kind=EvidenceKind.HUMAN_ANNOTATION,
        settings={'parent_procedural_sha256': bundle['procedural']['result_sha256'], 'review': review})
    return _assemble(corpus, bundle['config'], procedural,
                     bundle['extraction_inspection'], bundle['reviews'] + [review])


def export_workbench_ml(workbench, corpus, source, *, text_column_id, format='tsv'):
    bundle = validate_workbench(workbench.bundle(), corpus)
    return build_ml_action_feature_transfer(source, corpus, bundle['action_matrix'], bundle['procedural'],
                                           text_column_id=text_column_id, format=format)
