"""NLP-04H: validated linguistic candidates -> PAH_Shared graph-view@1.

This is NLP-owned scientific projection, not a duplicate renderer. The actual
viewport, progressive pagination, graph export, and selection belong to
PAH_Shared's interactive_graph_view.mjs. No inference or network I/O occurs here.
"""
from __future__ import annotations

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .linguistic_providers import validate_linguistic_result

GRAPH_VIEW_SCHEMA = 'pah-shared.graph-view@1'
PROJECTION_SCHEMA = 'nlp-lab.linguistic-graph-projection@1'
_GROUPS = ('tokens', 'phrases', 'entities', 'context', 'annotations')


def _group(annotation: dict) -> str:
    attrs = annotation.get('attributes', {})
    kind = attrs.get('kind') if isinstance(attrs, dict) else None
    label = annotation['label']
    if kind == 'phrase' or label in {'S', 'NP', 'VP', 'PP'}:
        return 'phrases'
    if kind == 'token' or label in {'ADJ','ADP','ADV','AUX','CCONJ','DET','INTJ','NOUN','NUM','PART','PRON','PROPN','PUNCT','SCONJ','SYM','VERB','X'}:
        return 'tokens'
    if label.endswith('_CUE'):
        return 'context'
    if label.startswith('DOMAIN_') or label in {'PERSON','ORG','GPE','LOC','FAC','PRODUCT','EVENT','NORP','DATE','TIME','MONEY','PERCENT'}:
        return 'entities'
    return 'annotations'


def project_linguistic_graph(corpus: TextCorpus, result: dict, record_id: str) -> dict:
    """Build a complete read-only graph for one source record.

    Input is fully validated against the exact immutable corpus and pinned
    provider provenance. Small browser-safe node/edge IDs map back to complete
    annotation IDs, source offsets, labels and text; no arbitrary record caps.
    """
    validate_linguistic_result(result, corpus)
    if not isinstance(record_id, str):
        raise ContractError('Record identity must be a string')
    found = [(record, row) for record, row in zip(corpus.records, result['rows'])
             if record.record_id == record_id]
    if len(found) != 1:
        raise ContractError('Record identity is not part of this source corpus')
    record, row = found[0]
    nodes, edges, source_nodes, source_edges = [], [], {}, {}
    annotation_ids = {}
    for index, ann in enumerate(row['annotations'] or []):
        node_id = f'n{index}'
        annotation_ids[ann['id']] = node_id
        group = _group(ann)
        # Long source text must be retained in source_nodes; Shared labels are
        # short presentation labels, not canonical source identities.
        excerpt = record.original_text[ann['start']:ann['end']]
        short = excerpt[:64] + ('…' if len(excerpt) > 64 else '')
        nodes.append({'id': node_id, 'kind': group, 'group': group,
                      'label': f"{ann['label']}: {short}"[:240]})
        source_nodes[node_id] = {
            'annotation_id': ann['id'], 'record_id': record_id,
            'source_revision': corpus.corpus_sha256,
            'text_sha256': record.text_sha256, 'start': ann['start'],
            'end': ann['end'], 'text': excerpt, 'label': ann['label'],
            'attributes': ann.get('attributes', {}),
            'evidence': 'candidate_not_verified',
        }
    for index, rel in enumerate(row['relations'] or []):
        edge_id = f'e{index}'
        # Direction is provider-authored (dependency: dependent -> head;
        # phrase containment: child -> parent), not inferred by this viewer.
        if rel['target_id'] is None:
            # A dependency root has no head and therefore is not a graph edge.
            # Retain it on the root node rather than inventing a parent node.
            source_nodes[annotation_ids[rel['source_id']]].setdefault('root_relations', []).append(rel['label'])
            continue
        edges.append({'id': edge_id, 'source': annotation_ids[rel['source_id']],
                      'target': annotation_ids[rel['target_id']], 'directed': True,
                      'traceable': True, 'label': rel['label'][:240],
                      'kind': 'linguistic-relationship'})
        source_edges[edge_id] = {'source_annotation_id': rel['source_id'],
                                 'target_annotation_id': rel['target_id'],
                                 'label': rel['label'],
                                 'attributes': rel.get('attributes', {})}
    groups = [group for group in _GROUPS if any(n['group'] == group for n in nodes)]
    graph = {'schema': GRAPH_VIEW_SCHEMA,
             'view_id': _json_digest({'schema': PROJECTION_SCHEMA, 'result_sha256': result['result_sha256'], 'record_id': record_id}),
             'source_revision': corpus.corpus_sha256,
             'graph_role': 'linguistic-candidate-structure',
             'title': f"{result['method']['capability']} — source-bound candidates",
             'nodes': nodes, 'edges': edges,
             'display': {'layout': 'layers', 'group_order': groups,
                         'coverage': {'scope': 'exhaustive', 'total_nodes': len(nodes),
                                      'total_edges': len(edges)}},
             'overlays': {'nodes': {}, 'edges': {}}}
    output = {'schema': PROJECTION_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
              'source_record_id': record_id,
              'source_status': row['source_status'],
              'analysis_status': row['analysis_status'],
              'method': result['method'], 'result_sha256': result['result_sha256'],
              'graph': graph, 'source_nodes': source_nodes,
              'source_edges': source_edges}
    output['projection_sha256'] = _json_digest(output)
    return output
