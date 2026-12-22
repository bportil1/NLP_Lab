"""Common explicit source and server launch contract for standalone and PAH.

Parsing is side-effect free. Only launch opens the selected local inputs.
Host launches never publish datasets.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

from .contracts import ContractError, _id, _ids, _json, _json_digest

SCHEMA = 'nlp-lab.launch-sources@1'


def _path(value):
    _id(value, 'local source path')
    return str(Path(value).expanduser().absolute())


def parse_launch_sources(value=None):
    if value is None:
        return None
    if not isinstance(value, dict) or value.get('schema') != SCHEMA:
        raise ContractError('Unsupported NLP launch source schema')
    kind = value.get('kind')
    fields = {
        'native':('schema','kind','path','format','columns','corpus_id','source_id'),
        'matrix':('schema','kind','path','manifest'),
        'ml_lab':('schema','kind','path','header_mode','collection_manifest','columns','all_columns','format'),
    }.get(kind)
    if fields is None or set(value) != set(fields):
        raise ContractError('Invalid launch source fields')
    result = dict(value)
    result['path'] = _path(value['path'])
    if kind == 'native':
        if value['format'] not in ('text','csv','tsv','json'):
            raise ContractError('Invalid native format')
        _id(value['corpus_id'], 'corpus ID')
        _id(value['source_id'], 'source ID')
        if value['columns'] is not None:
            result['columns'] = list(_ids(value['columns'], 'native columns'))
        if value['format'] in ('csv','tsv') and not result['columns']:
            raise ContractError('Delimited native input requires explicit columns')
    elif kind == 'matrix':
        result['manifest'] = _path(value['manifest'])
    else:
        if value['header_mode'] not in ('present','absent','auto') or value['format'] not in ('csv','tsv'):
            raise ContractError('Invalid ML_Lab header mode or format')
        if type(value['all_columns']) is not bool:
            raise ContractError('all_columns must be boolean')
        if value['all_columns']:
            if value['columns'] is not None:
                raise ContractError('Select explicit ML columns or all columns')
        else:
            result['columns'] = list(_ids(value['columns'], 'ML columns'))
        if value['collection_manifest'] is not None:
            result['collection_manifest'] = _path(value['collection_manifest'])
    # Validate all values as portable JSON and detach caller-owned lists.
    return json.loads(_json(result))


def parse_sources_json(text):
    from .experiment_archive import _parse
    value = _parse(text)
    if value is None:
        raise ContractError('Launch source JSON must be an object')
    return parse_launch_sources(value)


def sources_from_args(args):
    if args.native_file:
        return parse_launch_sources({'schema':SCHEMA, 'kind':'native', 'path':args.native_file,
            'format':args.native_format, 'columns':args.native_column,
            'corpus_id':'native-workbench', 'source_id':'explicit-native'})
    if args.matrix:
        return parse_launch_sources({'schema':SCHEMA, 'kind':'matrix', 'path':args.matrix,
                                     'manifest':args.manifest})
    if args.ml_source:
        return parse_launch_sources({'schema':SCHEMA, 'kind':'ml_lab', 'path':args.ml_source,
            'header_mode':args.ml_header_mode, 'collection_manifest':args.ml_collection_manifest,
            'columns':args.ml_column, 'all_columns':args.ml_all_columns, 'format':args.ml_format or 'tsv'})
    return None


def sources_sha256(sources):
    return _json_digest(parse_launch_sources(sources))


@dataclass
class OpenedSources:
    corpus: object = None
    workspace: object = None
    transfer: object = None
    publication_receipt: dict | None = field(default=None, repr=False)


def open_launch_sources(sources, *, publish_project=None):
    """Open only the declared source. Publication requires a separate CLI request."""
    sources = parse_launch_sources(sources)
    if sources is None:
        if publish_project:
            raise ContractError('Publication requires an ML_Lab source')
        return OpenedSources()
    kind = sources['kind']
    if publish_project and kind != 'ml_lab':
        raise ContractError('Publication requires an ML_Lab source')
    if kind == 'native':
        from .ingestion import ingest_native_file
        native = ingest_native_file(sources['path'], corpus_id=sources['corpus_id'],
            source_id=sources['source_id'], format=sources['format'], columns=sources['columns'])
        return OpenedSources(corpus=native.corpus)
    if kind == 'matrix':
        from .matrix_selection import open_matrix_text_files
        from .ml_transfer import open_ml_lab_transfer_files
        workspace = open_matrix_text_files(sources['path'], sources['manifest'])
        transfer = (open_ml_lab_transfer_files(sources['path'], sources['manifest'])
                    if workspace.available.binding.owner == 'ml_lab' else None)
        return OpenedSources(workspace=transfer.workspace if transfer else workspace, transfer=transfer)
    from .ml_transfer import (preview_ml_lab_transfer, ml_lab_transfer_request,
                               finalize_ml_lab_transfer, publish_ml_lab_transfer)
    options = {'header_mode':sources['header_mode'], 'collection_manifest':sources['collection_manifest']}
    preview = preview_ml_lab_transfer(sources['path'], **options)
    columns = preview['columns']
    if sources['all_columns']:
        ids = [c['id'] for c in columns]
    else:
        by_title = {c['title']:c['id'] for c in columns}
        if len(by_title) != len(columns) or any(name not in by_title for name in sources['columns']):
            raise ContractError('Choose exact, unique ML_Lab column titles')
        ids = [by_title[name] for name in sources['columns']]
    request = ml_lab_transfer_request(preview, column_ids=ids, format=sources['format'])
    if publish_project:
        published = publish_ml_lab_transfer(sources['path'], request, project_root=publish_project, **options)
        return OpenedSources(workspace=published.transfer.workspace, transfer=published.transfer,
                             publication_receipt=published.receipt())
    transfer = finalize_ml_lab_transfer(sources['path'], request, **options)
    return OpenedSources(workspace=transfer.workspace, transfer=transfer)


def launch_native_server(port=0, *, sources=None, computation_config=None, scientific_context=None,
                         publish_project=None, instance_id=None, workspace_id=None, project_root=None):
    """Identical native server construction for each entry point."""
    from .web import create_server, shared_readiness
    from .computation_config import parse_computation_config
    from .scientific_context import parse_scientific_context
    from .instance_scope import InstanceScope
    scope = InstanceScope.create(instance_id=instance_id, workspace_id=workspace_id, project_root=project_root)
    config = parse_computation_config(computation_config)
    science = parse_scientific_context(scientific_context)
    if type(port) is not int or not 0 <= port <= 65535:
        raise ContractError('Port must be between 0 and 65535')
    ready = shared_readiness()
    if not ready['ready']:
        raise RuntimeError(ready['message'])
    opened = open_launch_sources(sources, publish_project=publish_project)
    server = create_server(port, matrix_workspace=opened.workspace, corpus=opened.corpus,
        ml_transfer=opened.transfer, computation_config=config, scientific_context=science,
        instance_scope=scope)
    server.nlp_publication_receipt = opened.publication_receipt
    return server
