"""NLP-06C: cluster action occurrences or procedure feature vectors."""
from .action_matrix import ActionMatrixConfig, build_action_matrix
from .contracts import ContractError, NativeTextRef, _json_digest
from .corpus import TextCorpus, TextRecord
from .count_vectorization import fit_transform_count_corpus
from .ml_clustering import run_ml_clustering


def prepare_action_clustering(corpus, procedural, *, unit):
    """Return a source-linked corpus, vectors and occurrence mapping."""
    from .procedures import validate_procedural_artifact
    validate_procedural_artifact(procedural, corpus)
    links, records = [], []
    if unit == 'action':
        for row in procedural['records']:
            for action in row['actions']:
                if action['review_status'] not in ('candidate', 'accepted'):
                    continue
                ref = NativeTextRef('nlp-action', procedural['result_sha256'], action['id'])
                records.append(TextRecord.from_text(ref, action['text']))
                links.append({'record_id': records[-1].record_id, 'source_record_id': row['record_id'],
                              'action_id': action['id'], 'start': action['start'], 'end': action['end']})
        if not records:
            raise ContractError('No eligible action occurrences')
        projected = TextCorpus.create('action-clusters', records)
        _, vectors = fit_transform_count_corpus(projected)
    elif unit == 'procedure':
        matrix = build_action_matrix(corpus, procedural, ActionMatrixConfig(measures=('frequency',)))
        if not matrix['features']:
            raise ContractError('No canonical action features')
        for record, row in zip(corpus.records, matrix['rows']):
            if row['status'] != 'observed' or record.original_text is None:
                continue
            records.append(record)
            links.append({'record_id': record.record_id, 'source_record_id': record.record_id,
                          'action_id': None, 'start': None, 'end': None})
        projected = TextCorpus.create('procedure-clusters', records)
        by_id = {r['record_id']: r for r in matrix['rows']}
        vectors = {'schema': 'nlp-lab.numeric-sparse@1', 'corpus_id': projected.corpus_id,
                   'corpus_sha256': projected.corpus_sha256, 'selection_sha256': None,
                   'shape': [len(records), len(matrix['features'])],
                   'rows': [{'record_id': r.record_id, 'status': r.status.value,
                             'text_sha256': r.text_sha256, 'entries': by_id[r.record_id]['entries']}
                            for r in records]}
        vectors['result_sha256'] = _json_digest(vectors)
    else:
        raise ContractError('unit must be action or procedure')
    return projected, vectors, links


def cluster_procedures(corpus, procedural, options, *, unit, parameter_grid):
    projected, vectors, links = prepare_action_clustering(corpus, procedural, unit=unit)
    result = run_ml_clustering(projected, vectors, options, parameter_grid=parameter_grid)
    index = {link['record_id']: link for link in links}
    body = {'schema': 'nlp-lab.procedure-clusters@1', 'unit': unit,
            'corpus_sha256': corpus.corpus_sha256, 'procedural_sha256': procedural['result_sha256'],
            'clustering': result,
            'assignments': [{**index[a['record_id']], 'cluster': a['cluster'], 'noise': a['noise']}
                            for a in result['assignments']],
            'eligible_links': links}
    return {**body, 'result_sha256': _json_digest(body)}
