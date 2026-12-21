"""NLP-07I: versioned hierarchical action vocabularies.

Nodes form a directed acyclic graph with optional multiple parents. Canonical
action IDs are explicit memberships. Rollups do not change source actions.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq

from .action_taxonomy import TaxonomyCategory, validate_action_taxonomy
from .contracts import ContractError, _digest, _id, _json_digest
from .corpus import TextCorpus
from .procedures import validate_procedural_artifact

SCHEMA = 'nlp-lab.action-vocabulary@1'
PROJECTION_SCHEMA = 'nlp-lab.action-vocabulary-projection@1'
DIFF_SCHEMA = 'nlp-lab.action-vocabulary-diff@1'


@dataclass(frozen=True)
class VocabularyNode:
    node_id: str
    label: str
    parent_ids: tuple[str, ...] = ()
    canonical_ids: tuple[str, ...] = ()

    def __post_init__(self):
        _id(self.node_id, 'node_id')
        _id(self.label, 'label')
        for name in ('parent_ids', 'canonical_ids'):
            values = getattr(self, name)
            if not isinstance(values, tuple):
                raise ContractError(f'{name} must be a tuple')
            for value in values:
                _id(value, name)
            if len(set(values)) != len(values):
                raise ContractError(f'Duplicate {name}')
        if self.node_id in self.parent_ids:
            raise ContractError('A node cannot be its own parent')


def _seal(body):
    return {**body, 'result_sha256': _json_digest(body)}


def _build(nodes, taxonomy_sha256=None, parent_sha256=None):
    if (not isinstance(nodes, tuple) or any(not isinstance(n, VocabularyNode) for n in nodes)
            or len({n.node_id for n in nodes}) != len(nodes)):
        raise ContractError('Provide distinct vocabulary nodes')
    for digest in (taxonomy_sha256, parent_sha256):
        if digest is not None:
            _digest(digest, 'vocabulary source digest')
    by_id = {n.node_id: n for n in nodes}
    children = {n.node_id: [] for n in nodes}
    degrees = {}
    for node in nodes:
        degrees[node.node_id] = len(node.parent_ids)
        for parent in node.parent_ids:
            if parent not in by_id:
                raise ContractError(f'Unknown parent node: {parent}')
            children[parent].append(node.node_id)
    roots = sorted(k for k, degree in degrees.items() if degree == 0)
    ready = list(roots)
    heapq.heapify(ready)
    order = []
    while ready:
        current = heapq.heappop(ready)
        order.append(current)
        for child in children[current]:
            degrees[child] -= 1
            if degrees[child] == 0:
                heapq.heappush(ready, child)
    if len(order) != len(nodes):
        raise ContractError('Vocabulary hierarchy contains a cycle')
    definitions = [{'node_id': n.node_id, 'label': n.label,
                    'parent_ids': sorted(n.parent_ids), 'canonical_ids': sorted(n.canonical_ids)}
                   for n in sorted(nodes, key=lambda n: n.node_id)]
    return _seal({'schema': SCHEMA, 'nodes': definitions, 'roots': roots,
                  'topological_order': order,
                  'source': {'taxonomy_sha256': taxonomy_sha256,
                             'parent_vocabulary_sha256': parent_sha256}})


def build_action_vocabulary(nodes: tuple[VocabularyNode, ...]) -> dict:
    """Build a reusable flat-serialized hierarchy with explicit memberships."""
    return _build(nodes)


def _nodes(vocabulary):
    try:
        definitions = vocabulary['nodes']
        if not isinstance(definitions, list):
            raise ContractError('Vocabulary nodes must be a list')
        return tuple(VocabularyNode(n['node_id'], n['label'], tuple(n['parent_ids']),
                                    tuple(n['canonical_ids'])) for n in definitions)
    except (KeyError, TypeError) as exc:
        raise ContractError('Malformed vocabulary nodes') from exc


def validate_action_vocabulary(vocabulary: dict) -> dict:
    """Validate topology, canonical serialization and checksum."""
    if not isinstance(vocabulary, dict):
        raise ContractError('Expected vocabulary object')
    try:
        source = vocabulary['source']
        expected = _build(_nodes(vocabulary), source['taxonomy_sha256'],
                          source['parent_vocabulary_sha256'])
    except (KeyError, TypeError) as exc:
        raise ContractError('Malformed vocabulary source') from exc
    if vocabulary != expected:
        raise ContractError('Vocabulary content or checksum mismatch')
    return vocabulary


def vocabulary_from_taxonomy(corpus: TextCorpus, procedural: dict, taxonomy: dict,
                             parent_links: tuple[tuple[str, str], ...] = ()) -> dict:
    """Convert a validated NLP-07H taxonomy. Links are (child, parent) IDs."""
    try:
        categories = tuple(TaxonomyCategory(c['category_id'], c['label'], tuple(c['canonical_ids']))
                           for c in taxonomy['categories'])
    except (KeyError, TypeError) as exc:
        raise ContractError('Malformed action taxonomy') from exc
    validate_action_taxonomy(taxonomy, corpus, procedural, categories)
    if not isinstance(parent_links, tuple):
        raise ContractError('Parent links must be a tuple')
    parents = {c.category_id: [] for c in categories}
    for link in parent_links:
        if not isinstance(link, tuple) or len(link) != 2:
            raise ContractError('Parent links must be child/parent pairs')
        child, parent = link
        _id(child, 'child')
        _id(parent, 'parent')
        if child not in parents or parent not in parents:
            raise ContractError('Parent link refers to an unknown category')
        parents[child].append(parent)
    nodes = tuple(VocabularyNode(c.category_id, c.label, tuple(parents[c.category_id]), c.canonical_ids)
                  for c in categories)
    return _build(nodes, taxonomy_sha256=taxonomy['result_sha256'])


def revise_action_vocabulary(vocabulary: dict, *, upsert: tuple[VocabularyNode, ...] = (),
                             remove: tuple[str, ...] = ()) -> dict:
    """Create a new revision. Referencing children must be explicitly updated."""
    validate_action_vocabulary(vocabulary)
    if (not isinstance(upsert, tuple) or any(not isinstance(n, VocabularyNode) for n in upsert)
            or len({n.node_id for n in upsert}) != len(upsert)
            or not isinstance(remove, tuple)):
        raise ContractError('Invalid vocabulary revision operations')
    for node_id in remove:
        _id(node_id, 'removed node_id')
    if len(set(remove)) != len(remove) or set(remove) & {n.node_id for n in upsert}:
        raise ContractError('Duplicate or conflicting revision operations')
    nodes = {n.node_id: n for n in _nodes(vocabulary)}
    if set(remove) - set(nodes):
        raise ContractError('Cannot remove an unknown node')
    for node_id in remove:
        del nodes[node_id]
    nodes.update({n.node_id: n for n in upsert})
    return _build(tuple(nodes.values()), vocabulary['source']['taxonomy_sha256'],
                  vocabulary['result_sha256'])


def compare_action_vocabularies(before: dict, after: dict) -> dict:
    """Report node-level changes between validated vocabulary revisions."""
    validate_action_vocabulary(before)
    validate_action_vocabulary(after)
    a = {n['node_id']: n for n in before['nodes']}
    b = {n['node_id']: n for n in after['nodes']}
    return _seal({'schema': DIFF_SCHEMA, 'before_sha256': before['result_sha256'],
                  'after_sha256': after['result_sha256'], 'added': sorted(set(b) - set(a)),
                  'removed': sorted(set(a) - set(b)),
                  'changed': [{'node_id': k, 'before': a[k], 'after': b[k]}
                              for k in sorted(set(a) & set(b)) if a[k] != b[k]]})


def project_action_vocabulary(corpus: TextCorpus, procedural: dict, vocabulary: dict) -> dict:
    """Project direct and inherited memberships, counting each action once per node."""
    validate_procedural_artifact(procedural, corpus)
    validate_action_vocabulary(vocabulary)
    parents = {n['node_id']: n['parent_ids'] for n in vocabulary['nodes']}
    membership = {}
    for node in vocabulary['nodes']:
        for canonical in node['canonical_ids']:
            membership.setdefault(canonical, set()).add(node['node_id'])
    cache = {}

    def ancestors(node):
        if node not in cache:
            found, pending = set(), list(parents[node])
            while pending:
                parent = pending.pop()
                if parent not in found:
                    found.add(parent)
                    pending.extend(parents[parent])
            cache[node] = found
        return cache[node]

    assignments, unassigned = [], []
    counts = {node: {'node_id': node, 'direct': 0, 'total': 0} for node in parents}
    for row in procedural['records']:
        for action in row['actions']:
            ref = {'record_id': row['record_id'], 'action_id': action['id'],
                   'canonical_id': action['canonical_id']}
            if action['review_status'] in ('rejected', 'needs_review'):
                unassigned.append({'action': ref, 'reason': 'action_requires_review'})
                continue
            direct = membership.get(action['canonical_id'], set())
            if not direct:
                unassigned.append({'action': ref, 'reason': 'missing_canonical_id'
                                   if action['canonical_id'] is None else 'no_membership'})
                continue
            inherited = set()
            for node in direct:
                inherited.update(ancestors(node))
            inherited.difference_update(direct)
            assignments.append({'action': ref, 'direct_node_ids': sorted(direct),
                                'inherited_node_ids': sorted(inherited)})
            for node in direct:
                counts[node]['direct'] += 1
            for node in direct | inherited:
                counts[node]['total'] += 1
    return _seal({'schema': PROJECTION_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'upstream_sha256': procedural['result_sha256'],
                  'vocabulary_sha256': vocabulary['result_sha256'],
                  'assignments': assignments, 'unassigned': unassigned,
                  'node_counts': [counts[k] for k in sorted(counts)]})


def validate_vocabulary_projection(projection: dict, corpus: TextCorpus, procedural: dict,
                                   vocabulary: dict) -> dict:
    if not isinstance(projection, dict) or projection != project_action_vocabulary(corpus, procedural, vocabulary):
        raise ContractError('Vocabulary projection does not match its sources')
    return projection


def select_vocabulary_actions(corpus: TextCorpus, procedural: dict, vocabulary: dict,
                              node_id: str, *, include_descendants: bool = True) -> list[dict]:
    """Return action references under a node, optionally direct memberships only."""
    _id(node_id, 'node_id')
    if type(include_descendants) is not bool:
        raise ContractError('include_descendants must be boolean')
    projection = project_action_vocabulary(corpus, procedural, vocabulary)
    if node_id not in {n['node_id'] for n in vocabulary['nodes']}:
        raise ContractError('Unknown vocabulary node')
    return [a['action'] for a in projection['assignments']
            if node_id in a['direct_node_ids']
            or (include_descendants and node_id in a['inherited_node_ids'])]
