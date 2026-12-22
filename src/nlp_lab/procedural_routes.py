"""Local shell adapter for explicit procedural workbench operations."""
from .contracts import ContractError
from .procedural_workbench import (run_procedural_workbench, review_procedural_workbench,
                                   export_workbench_ml)

ROUTES = frozenset(('/api/procedural/run', '/api/procedural/inspect',
                    '/api/procedural/review', '/api/procedural/export'))


def _fields(data, fields):
    if not isinstance(data, dict) or set(data) != set(fields):
        raise ContractError('Unexpected procedural request fields')


def _page(bundle, offset=0):
    if type(offset) is not int or not 0 <= offset <= len(bundle['procedural']['records']):
        raise ContractError('Invalid record offset')
    rows = bundle['procedural']['records']
    page = rows[offset:offset + 25]
    return {'workbench_sha256': bundle['result_sha256'], 'total': len(rows), 'offset': offset,
            'next_offset': offset + len(page) if offset + len(page) < len(rows) else None,
            'records': [{'record_id': r['record_id'], 'source_status': r['source_status'],
                         'analysis_status': r['analysis_status'], 'actions': len(r['actions'])} for r in page],
            'feature_count': len(bundle['action_matrix']['features']),
            'review_count': len(bundle['reviews'])}


def handle_procedural(server, path, data):
    """Capture source and draft under lock; compute outside it; reject stale results."""
    with server.corpus_lock:
        view = server.corpus_view
        previous = server.procedural_session
    if view is None:
        raise ContractError('Open or select a corpus first')
    corpus = view.corpus
    if path == '/api/procedural/run':
        _fields(data, ('corpus_sha256', 'config'))
        if data['corpus_sha256'] != corpus.corpus_sha256:
            raise ContractError('Corpus revision changed')
        draft = run_procedural_workbench(corpus, data['config'])
        response = _page(draft.bundle())
        with server.corpus_lock:
            if server.corpus_view is not view or server.procedural_session is not previous:
                raise ContractError('Corpus or workbench changed during analysis')
            server.procedural_session = (view, draft)
        return response
    if previous is None or previous[0] is not view:
        raise ContractError('Run the workbench for the current corpus first')
    draft = previous[1]
    bundle = draft.bundle()
    if not isinstance(data, dict) or data.get('workbench_sha256') != bundle['result_sha256']:
        raise ContractError('Workbench revision changed')
    if path == '/api/procedural/inspect':
        _fields(data, ('workbench_sha256', 'offset', 'record_id'))
        response = _page(bundle, data['offset'])
        response['inspection'] = (draft.inspect(corpus, data['record_id'])
                                  if data['record_id'] is not None else None)
    elif path == '/api/procedural/review':
        _fields(data, ('workbench_sha256', 'decisions', 'reviewer'))
        updated = review_procedural_workbench(draft, corpus, expected_sha256=data['workbench_sha256'],
                                             decisions=data['decisions'], reviewer=data['reviewer'])
        response = _page(updated.bundle())
        with server.corpus_lock:
            if server.corpus_view is not view or server.procedural_session is not previous:
                raise ContractError('Corpus or workbench changed during review')
            server.procedural_session = (view, updated)
        return response
    elif path == '/api/procedural/export':
        _fields(data, ('workbench_sha256', 'format', 'text_column_id'))
        if data['format'] == 'bundle':
            response = bundle
        elif data['format'] == 'procedural':
            response = bundle['procedural']
        elif data['format'] == 'tables':
            response = bundle['linked_tables']
        elif data['format'] == 'ml':
            source = server.ml_transfer
            if source is None:
                raise ContractError('An explicit ML_Lab export is required for feature transfer')
            transfer = export_workbench_ml(draft, corpus, source, text_column_id=data['text_column_id'])
            response = {'exchange': transfer.payload(), 'audit': transfer.manifest()}
        else:
            raise ContractError('Unknown procedural export format')
    else:
        raise ContractError('Unknown procedural operation')
    with server.corpus_lock:
        if server.corpus_view is not view or server.procedural_session is not previous:
            raise ContractError('Corpus or workbench changed during request')
    return response
