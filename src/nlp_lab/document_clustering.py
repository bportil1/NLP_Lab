"""NLP-06B: source-linked document clustering and inspection."""

from .contracts import ContractError, _json_digest
from .ml_clustering import run_ml_clustering, validate_ml_clustering

SCHEMA = 'nlp-lab.document-clusters@1'


def document_cluster_report(result, corpus, vectors, options):
    """Group retained source descriptions by run-local cluster ID."""
    validate_ml_clustering(result, corpus, vectors, options)
    source = {r.record_id: r for r in corpus.records}
    groups = {}
    for assignment in result['assignments']:
        cid = assignment['cluster']
        record = source[assignment['record_id']]
        groups.setdefault(cid, []).append({
            'record_id': record.record_id, 'source_status': record.status.value,
            'text_sha256': record.text_sha256, 'original_text': record.original_text})
    body = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
            'clustering_sha256': result['result_sha256'],
            'groups': [{'cluster': cid, 'noise': cid == -1, 'count': len(records),
                        'records': records} for cid, records in sorted(groups.items())],
            'excluded': result['excluded']}
    return {**body, 'result_sha256': _json_digest(body)}


def cluster_documents(corpus, vectors, options, *, parameter_grid):
    """Run local ML_Lab clustering and return its result and source report."""
    result = run_ml_clustering(corpus, vectors, options, parameter_grid=parameter_grid)
    return {'clustering': result, 'documents': document_cluster_report(result, corpus, vectors, options)}


def inspect_document_clusters(report, *, cluster, offset=0, limit=25):
    """Page a cluster without truncating the underlying report."""
    if (not isinstance(report, dict) or report.get('schema') != SCHEMA
            or report.get('result_sha256') != _json_digest(
                {k:v for k,v in report.items() if k != 'result_sha256'})):
        raise ContractError('Invalid document cluster report')
    if type(cluster) is not int or type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
        raise ContractError('Invalid cluster or pagination')
    group = next((g for g in report['groups'] if g['cluster'] == cluster), None)
    if group is None:
        raise ContractError('Unknown cluster')
    records = group['records']
    page = records[offset:offset + limit]
    return {'cluster': cluster, 'noise': group['noise'], 'total': len(records), 'records': page,
            'next_offset': offset + len(page) if offset + len(page) < len(records) else None}
