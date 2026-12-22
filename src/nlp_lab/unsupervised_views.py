"""NLP-06N: visualization projections and portable unsupervised exports."""
import csv
from io import StringIO
import json

from .contracts import ContractError, _json_digest
from .action_transitions import TransitionOptions, validate_action_transitions
from .action_sequences import SequenceConfig


def transition_view(corpus, procedural, transitions, *, options=TransitionOptions(),
                    sequence_config=SequenceConfig()):
    validate_action_transitions(transitions, corpus, procedural, options=options,
                                sequence_config=sequence_config)
    labels = transitions['labels']
    ids = {label: f'n{i}' for i, label in enumerate(labels)}
    nodes = [{'id': ids[label], 'label': label[:240], 'kind': 'action', 'group': 'actions'}
             for label in labels]
    edges = [{'id': f'e{i}', 'source': ids[e['source']], 'target': ids[e['target']],
              'label': str(e['count']), 'directed': True, 'traceable': True,
              'kind': 'recorded-transition'} for i,e in enumerate(transitions['network']['edges'])]
    graph = {'schema': 'pah-shared.graph-view@1', 'view_id': transitions['result_sha256'],
             'source_revision': corpus.corpus_sha256, 'graph_role': 'action-transitions',
             'title': 'Recorded action transitions', 'nodes': nodes, 'edges': edges,
             'display': {'layout': 'layers', 'group_order': ['actions'] if nodes else [],
                         'coverage': {'scope': 'exhaustive', 'total_nodes': len(nodes), 'total_edges': len(edges)}},
             'overlays': {'nodes': {}, 'edges': {}}}
    body = {'schema': 'nlp-lab.transition-view@1', 'graph': graph,
            'source_sha256': transitions['result_sha256'],
            'node_sources': {ids[label]: label for label in labels},
            'edge_sources': {f'e{i}': edge for i,edge in enumerate(transitions['network']['edges'])},
            'matrix': {'labels': labels, 'entries': transitions['entries']}}
    return {**body, 'result_sha256': _json_digest(body)}


def export_transition_view(view, *, format='json'):
    """Return UTF-8 text for a local download. CSV contains sparse matrix entries."""
    if (not isinstance(view, dict) or view.get('schema') != 'nlp-lab.transition-view@1'
            or view.get('result_sha256') != _json_digest({k:v for k,v in view.items() if k != 'result_sha256'})):
        raise ContractError('Invalid transition view')
    if format == 'json':
        return json.dumps(view, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if format != 'csv':
        raise ContractError('Choose json or csv')
    output = StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(['source_action', 'target_action', 'count'])
    labels = view['matrix']['labels']
    for a,b,count in view['matrix']['entries']:
        writer.writerow([labels[a], labels[b], count])
    return output.getvalue()


def unsupervised_table(report):
    """Project supported checksummed reports into chart-ready table rows."""
    if not isinstance(report, dict) or report.get('result_sha256') != _json_digest(
            {k:v for k,v in report.items() if k != 'result_sha256'}):
        raise ContractError('Report checksum mismatch')
    schema = report.get('schema')
    if schema == 'nlp-lab.action-cooccurrence@1':
        columns = ['actions', 'count', 'support']
        rows = report['itemsets']
    elif schema == 'nlp-lab.sequential-patterns@1':
        columns = ['actions', 'count', 'support']
        rows = [{k:r[k] for k in columns} for r in report['patterns']]
    elif schema == 'nlp-lab.process-variants@1':
        columns = ['variant_id', 'count', 'support', 'record_ids']
        rows = [{k:r[k] for k in columns} for r in report['variants']]
    elif schema == 'nlp-lab.unusual-text@1':
        columns = ['record_id', 'distance', 'flagged']
        rows = report['scores']
    elif schema == 'nlp-lab.unusual-procedures@1':
        columns = ['variant_id', 'count', 'support', 'record_ids', 'flagged']
        rows = report['variants']
    elif schema == 'nlp-lab.statistical-topics@1':
        columns = ['record_id', 'weights']
        rows = report['documents']
    else:
        raise ContractError('Unsupported unsupervised report schema')
    return {'schema': 'nlp-lab.unsupervised-table@1', 'source_schema': schema,
            'source_sha256': report['result_sha256'], 'columns': columns, 'rows': rows}


def export_unsupervised_table(report, *, format='csv'):
    table = unsupervised_table(report)
    if format == 'json':
        return json.dumps(table, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if format != 'csv':
        raise ContractError('Choose json or csv')
    output = StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(table['columns'])
    for row in table['rows']:
        writer.writerow([json.dumps(row.get(k), ensure_ascii=False, separators=(',', ':'))
                         if isinstance(row.get(k), (list, dict, bool)) else row.get(k)
                         for k in table['columns']])
    return output.getvalue()
