"""NLP-04I: source-pinned human review of linguistic *candidate* annotations.

Reviews are independent, immutable return values. This module neither changes
provider results nor persists artifacts; the caller explicitly exports them.
A correction is a proposed human override, never a re-trained prediction.
"""
from __future__ import annotations

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus

REVIEW_SCHEMA = 'nlp-lab.linguistic-annotation-review@1'
_DECISIONS = frozenset({'accept', 'reject', 'needs_review', 'correct'})


def build_linguistic_review(corpus: TextCorpus, projection: dict, decisions: list[dict]) -> dict:
    """Validate explicit review proposals against an unchanged source projection.

    Projection integrity is checked as well as its source/text revision. The
    HTTP caller additionally regenerates the projection instead of accepting
    arbitrary client-authored annotations or provider results.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(projection, dict):
        raise ContractError('A validated corpus and linguistic projection are required')
    if not isinstance(decisions, list):
        raise ContractError('Review decisions must be a list')
    if projection.get('projection_sha256') != _json_digest({k: v for k, v in projection.items() if k != 'projection_sha256'}):
        raise ContractError('Linguistic projection integrity check failed')
    if (projection.get('view_corpus_sha256') != corpus.corpus_sha256
            or projection.get('source_record_id') not in {r.record_id for r in corpus.records}):
        raise ContractError('Linguistic review source corpus or record revision changed')
    record = next(r for r in corpus.records if r.record_id == projection['source_record_id'])
    if (not isinstance(projection.get('source_nodes'), dict)
            or not isinstance(projection.get('source_edges'), dict)
            or not isinstance(projection.get('graph'), dict)):
        raise ContractError('Linguistic review requires source-linked graph annotations')
    graph = projection['graph']
    if graph.get('source_revision') != projection.get('corpus_sha256'):
        raise ContractError('Graph source revision is inconsistent')
    # A projection is source-bound even when reviewing a missing/empty record.
    for item in projection['source_nodes'].values():
        if (type(item.get('start')) is not int or type(item.get('end')) is not int
                or not 0 <= item['start'] < item['end'] <= len(record.original_text or '')
                or item.get('record_id') != record.record_id
                or item.get('text_sha256') != record.text_sha256
                or record.original_text is None
                or record.original_text[item.get('start', -1):item.get('end', -1)] != item.get('text')):
            raise ContractError('Annotation does not match the original source text')
    node_order = [n['id'] for n in graph['nodes']]
    edge_order = [e['id'] for e in graph['edges']]
    if set(node_order) != set(projection['source_nodes']) or set(edge_order) != set(projection['source_edges']):
        raise ContractError('Graph IDs and source annotations do not match')
    seen: set[tuple[str, str]] = set()
    reviewed = []
    for value in decisions:
        if not isinstance(value, dict) or set(value) - {'kind', 'id', 'decision', 'note', 'start', 'end', 'label'}:
            raise ContractError('Unexpected linguistic review decision fields')
        kind, object_id, decision = value.get('kind'), value.get('id'), value.get('decision')
        if (kind not in ('node', 'edge') or not isinstance(object_id, str)
                or not isinstance(decision, str) or decision not in _DECISIONS):
            raise ContractError('Unknown linguistic review target or decision')
        source = projection['source_nodes'] if kind == 'node' else projection['source_edges']
        if object_id not in source:
            raise ContractError('Review refers to an unknown graph annotation or relation')
        key = (kind, object_id)
        if key in seen:
            raise ContractError('Duplicate review of the same annotation or relation')
        seen.add(key)
        note = value.get('note', '')
        if not isinstance(note, str):
            raise ContractError('Review note must be text')
        has_correction = any(field in value for field in ('start', 'end', 'label'))
        if kind == 'edge' and has_correction:
            raise ContractError('Relation corrections require a later relation-editing workflow')
        if decision != 'correct' and has_correction:
            raise ContractError('Only a correction decision can revise source spans or labels')
        original = source[object_id]
        entry = {'kind': kind, 'id': object_id,
                 'source_identity': original['annotation_id'] if kind == 'node'
                 else {'source_annotation_id': original['source_annotation_id'],
                       'target_annotation_id': original['target_annotation_id']},
                 'decision': decision, 'note': note}
        if decision == 'correct':
            if kind != 'node':
                raise ContractError('Relation corrections require a later relation-editing workflow')
            start, end, label = (value.get('start'), value.get('end'), value.get('label'))
            if (type(start) is not int or type(end) is not int or not isinstance(label, str)
                    or not label.strip() or label != label.strip() or record.original_text is None
                    or not 0 <= start < end <= len(record.original_text)):
                raise ContractError('Corrected annotation span or label is invalid')
            if (start, end, label) == (original['start'], original['end'], original['label']):
                raise ContractError('Correction must differ from the original candidate')
            entry['original'] = {'start': original['start'], 'end': original['end'],
                                 'label': original['label'], 'text': original['text']}
            entry['corrected'] = {'start': start, 'end': end, 'label': label,
                                  'text': record.original_text[start:end]}
        reviewed.append(entry)
    ranks = {('node', key): i for i, key in enumerate(node_order)}
    ranks.update({('edge', key): len(node_order) + i for i, key in enumerate(edge_order)})
    reviewed.sort(key=lambda x: ranks[(x['kind'], x['id'])])
    artifact = {
        'schema': REVIEW_SCHEMA,
        'source_record_id': record.record_id,
        'view_corpus_sha256': corpus.corpus_sha256,
        'source_text_sha256': record.text_sha256,
        'projection_sha256': projection['projection_sha256'],
        'result_sha256': projection['result_sha256'],
        'provider': projection['method'],
        'reviewed': reviewed,
        'candidate_nodes': len(node_order), 'candidate_relations': len(edge_order),
        'unreviewed_candidates': len(node_order) + len(edge_order) - len(reviewed),
        'source_unchanged': True,
        'persisted': False,
    }
    artifact['review_sha256'] = _json_digest(artifact)
    return artifact
