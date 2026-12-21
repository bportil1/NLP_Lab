"""NLP-07M: inspect recorded conditional, repeated and unordered structures.

Relations remain annotations. No conditions are evaluated and no repetition
counts or execution order are inferred from text or graph connectivity.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .action_sequences import SequenceConfig, _cycles, reconstruct_action_sequences
from .contracts import ContractError, _json_digest
from .corpus import TextCorpus

SCHEMA = 'nlp-lab.procedural-structures@1'
_KINDS = ('conditional_on', 'repeats', 'unordered', 'concurrent', 'alternative')


@dataclass(frozen=True)
class StructureConfig:
    """Use the same review gates for structures and recorded precedence."""
    sequence: SequenceConfig = SequenceConfig()

    def __post_init__(self):
        if not isinstance(self.sequence, SequenceConfig):
            raise ContractError('Expected SequenceConfig')


def _path(start, end, forward, rank):
    """Return a deterministic shortest precedence witness, if recorded."""
    previous = {start: None}
    pending = deque([start])
    while pending:
        node = pending.popleft()
        if node == end:
            path = []
            while node is not None:
                path.append(node)
                node = previous[node]
            return list(reversed(path))
        for child in sorted(forward[node], key=rank.get):
            if child not in previous:
                previous[child] = node
                pending.append(child)
    return None


def _relation_cycles(kind, relations, rank):
    forward = {node: set() for node in rank}
    reverse = {node: set() for node in rank}
    for relation in relations:
        source, target = relation['source_id'], relation['target_id']
        forward[source].add(target)
        reverse[target].add(source)
    return [{'kind': kind, 'action_ids': component}
            for component in _cycles(set(rank), forward, reverse, rank)]


def _project(row, sequence, config):
    rank = {a['id']: i for i, a in enumerate(sequence['actions'])}
    structures = {kind: [] for kind in _KINDS}
    ignored, ambiguities = [], []
    forward = {node: set() for node in rank}
    for edge in sequence['ordering_edges']:
        forward[edge['before_id']].add(edge['after_id'])
    for relation in row['relations']:
        source, target, kind = relation['source_id'], relation['target_id'], relation['kind']
        if relation['review_status'] not in config.sequence.relation_statuses:
            reason = 'relation_status'
        elif source not in rank or target not in rank:
            reason = 'excluded_endpoint'
        elif kind not in _KINDS:
            reason = 'ordering' if kind in ('precedes', 'follows') else 'unsupported_kind'
        else:
            structures[kind].append(dict(relation))
            continue
        ignored.append({'relation_id': relation['id'], 'kind': kind, 'reason': reason})
        if relation['review_status'] == 'needs_review':
            ambiguities.append({'kind': 'relation_needs_review', 'relation_ids': [relation['id']]})
    for kind in ('unordered', 'concurrent'):
        for relation in structures[kind]:
            a, b = relation['source_id'], relation['target_id']
            witness = _path(a, b, forward, rank) or _path(b, a, forward, rank)
            if witness:
                ambiguities.append({'kind': 'ordering_tension', 'structure_kind': kind,
                                    'relation_ids': [relation['id']], 'precedence_path': witness})
    for kind in ('conditional_on', 'repeats'):
        for cycle in _relation_cycles(kind, structures[kind], rank):
            ambiguities.append({'kind': 'relation_cycle', 'structure_kind': kind,
                                'action_ids': cycle['action_ids']})
    for component in sequence['cyclic_components']:
        ambiguities.append({'kind': 'precedence_cycle', 'action_ids': component})
    for action in sequence['excluded_actions']:
        if action['review_status'] == 'needs_review':
            ambiguities.append({'kind': 'action_needs_review', 'action_ids': [action['id']]})
    if row['analysis_status'] == 'ambiguous':
        ambiguities.append({'kind': 'source_analysis_ambiguous'})
    return {'record_id': row['record_id'], 'source_status': row['source_status'],
            'analysis_status': row['analysis_status'], 'structures': structures,
            'ignored_relations': ignored, 'excluded_actions': sequence['excluded_actions'],
            'ambiguities': ambiguities}


def project_procedural_structures(corpus: TextCorpus, procedural: dict,
                                  config: StructureConfig = StructureConfig()) -> dict:
    """Return source-bound structure annotations and potential tensions."""
    if not isinstance(config, StructureConfig):
        raise ContractError('Expected StructureConfig')
    sequence = reconstruct_action_sequences(corpus, procedural, config.sequence)
    body = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
            'upstream_sha256': procedural['result_sha256'],
            'sequence_sha256': sequence['result_sha256'],
            'settings': sequence['settings'],
            'records': [_project(row, seq, config)
                        for row, seq in zip(procedural['records'], sequence['records'])]}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_procedural_structures(result: dict, corpus: TextCorpus, procedural: dict,
                                   config: StructureConfig = StructureConfig()) -> dict:
    """Recompute the projection against the pinned artifact and settings."""
    if not isinstance(result, dict) or result != project_procedural_structures(corpus, procedural, config):
        raise ContractError('Procedural structures do not match source and settings')
    return result
