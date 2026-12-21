"""NLP-07L: reconstruct partial action order from recorded relations.

Mention order is used only to display ties deterministically. It never creates
an ordering edge. Cycles and their blocked successors are reported separately.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .procedures import validate_procedural_artifact

SCHEMA = 'nlp-lab.action-sequence@1'


@dataclass(frozen=True)
class SequenceConfig:
    relation_statuses: tuple[str, ...] = ('accepted',)
    action_statuses: tuple[str, ...] = ('candidate', 'accepted')

    def __post_init__(self):
        for values, allowed in (
            (self.relation_statuses, {'candidate', 'accepted', 'rejected', 'needs_review'}),
            (self.action_statuses, {'candidate', 'accepted', 'rejected', 'needs_review'}),
        ):
            if (not isinstance(values, tuple) or any(type(v) is not str or v not in allowed for v in values)
                    or len(set(values)) != len(values)):
                raise ContractError('Sequence statuses must be distinct valid review statuses')
        if set(self.relation_statuses) & {'rejected', 'needs_review'} or set(self.action_statuses) & {
                'rejected', 'needs_review'}:
            raise ContractError('Rejected or needs-review annotations cannot establish sequence order')


def _cycles(nodes, forward, reverse, rank):
    """Iterative Kosaraju on the residual graph."""
    seen, finished = set(), []
    for start in sorted(nodes, key=rank.get):
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(sorted(forward[start] & nodes, key=rank.get)))]
        while stack:
            node, neighbors = stack[-1]
            child = next(neighbors, None)
            if child is None:
                finished.append(node)
                stack.pop()
            elif child not in seen:
                seen.add(child)
                stack.append((child, iter(sorted(forward[child] & nodes, key=rank.get))))
    seen.clear()
    cycles = []
    for start in reversed(finished):
        if start in seen:
            continue
        component, pending = [], [start]
        seen.add(start)
        while pending:
            node = pending.pop()
            component.append(node)
            for parent in reverse[node] & nodes:
                if parent not in seen:
                    seen.add(parent)
                    pending.append(parent)
        if len(component) > 1:
            cycles.append(sorted(component, key=rank.get))
    return sorted(cycles, key=lambda c: rank[c[0]])


def _sequence_row(row, config):
    included, excluded = [], []
    for action in row['actions']:
        ref = {k: action[k] for k in ('id', 'start', 'end', 'text', 'review_status')}
        (included if action['review_status'] in config.action_statuses else excluded).append(ref)
    # Source positions determine display order within a layer only.
    included.sort(key=lambda a: (a['start'], a['end'], a['id']))
    rank = {a['id']: i for i, a in enumerate(included)}
    forward = {a: set() for a in rank}
    reverse = {a: set() for a in rank}
    edges, ignored = {}, []
    for relation in row['relations']:
        source, target = relation['source_id'], relation['target_id']
        if relation['review_status'] not in config.relation_statuses:
            reason = 'relation_status'
        elif source not in rank or target not in rank:
            reason = 'excluded_endpoint'
        elif relation['kind'] not in ('precedes', 'follows'):
            reason = 'non_ordering_kind'
        else:
            if relation['kind'] == 'follows':
                source, target = target, source
            edges.setdefault((source, target), []).append({
                'relation_id': relation['id'], 'review_status': relation['review_status'],
                'evidence_kind': relation['evidence_kind'], 'evidence': relation['evidence']})
            forward[source].add(target)
            reverse[target].add(source)
            continue
        ignored.append({'relation_id': relation['id'], 'kind': relation['kind'], 'reason': reason})
    degrees = {node: len(reverse[node]) for node in rank}
    ready = sorted((node for node, degree in degrees.items() if not degree), key=rank.get)
    layers, processed = [], set()
    while ready:
        layers.append(ready)
        following = []
        for node in ready:
            processed.add(node)
            for child in forward[node]:
                degrees[child] -= 1
                if degrees[child] == 0:
                    following.append(child)
        ready = sorted(following, key=rank.get)
    residual = set(rank) - processed
    cycles = _cycles(residual, forward, reverse, rank)
    cyclic = {node for component in cycles for node in component}
    ordered_edges = [{'before_id': a, 'after_id': b, 'relations': edges[(a, b)]}
                     for a, b in sorted(edges, key=lambda e: (rank[e[0]], rank[e[1]]))]
    return {'record_id': row['record_id'], 'source_status': row['source_status'],
            'analysis_status': row['analysis_status'], 'actions': included, 'excluded_actions': excluded,
            'ordering_edges': ordered_edges, 'ignored_relations': ignored,
            'layers': layers, 'cyclic_components': cycles,
            'blocked_action_ids': sorted(residual - cyclic, key=rank.get),
            'acyclic': not residual, 'has_ordering_evidence': bool(edges)}


def reconstruct_action_sequences(corpus: TextCorpus, procedural: dict,
                                 config: SequenceConfig = SequenceConfig()) -> dict:
    """Project recorded precedence into per-record topological layers."""
    if not isinstance(config, SequenceConfig):
        raise ContractError('Expected SequenceConfig')
    validate_procedural_artifact(procedural, corpus)
    body = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
            'upstream_sha256': procedural['result_sha256'],
            'settings': {'relation_statuses': list(config.relation_statuses),
                         'action_statuses': list(config.action_statuses)},
            'records': [_sequence_row(row, config) for row in procedural['records']]}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_action_sequences(result: dict, corpus: TextCorpus, procedural: dict,
                              config: SequenceConfig = SequenceConfig()) -> dict:
    """Verify the projection against the original procedural artifact."""
    if not isinstance(result, dict) or result != reconstruct_action_sequences(corpus, procedural, config):
        raise ContractError('Action sequence does not match its source and configuration')
    return result
