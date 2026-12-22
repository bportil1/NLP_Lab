"""Explicit standalone application entry point."""
import argparse
import json
from pathlib import Path
import sys
from .runtime import dependency_report
from .web import create_server
from .ingestion import ingest_native_file
from .contracts import ContractError
from .matrix_selection import open_matrix_text_files
from .ml_transfer import open_ml_lab_transfer_files
from .ml_transfer import (preview_ml_lab_transfer, ml_lab_transfer_request,
                          finalize_ml_lab_transfer, publish_ml_lab_transfer,
                          MLTransferPublicationError)


def _open_cli_ml(args):
    options = {'header_mode': args.ml_header_mode,
               'collection_manifest': args.ml_collection_manifest}
    preview = preview_ml_lab_transfer(args.ml_source, **options)
    columns = preview['columns']
    if args.ml_all_columns:
        ids = [c['id'] for c in columns]
    else:
        by_title = {c['title']: c['id'] for c in columns}
        if len(by_title) != len(columns) or any(title not in by_title for title in args.ml_column):
            raise ContractError('Choose exact, unique ML_Lab column titles from the owner source')
        ids = [by_title[title] for title in args.ml_column]
    request = ml_lab_transfer_request(preview, column_ids=ids, format=args.ml_format or 'tsv')
    if args.ml_publish_project:
        published = publish_ml_lab_transfer(args.ml_source, request,
                                            project_root=args.ml_publish_project, **options)
        print(json.dumps(published.receipt(), indent=2), flush=True)
        return published.transfer
    return finalize_ml_lab_transfer(args.ml_source, request, **options)


def main():
    parser = argparse.ArgumentParser(description='Start the local NLP_Lab native shell')
    parser.add_argument('--scientific-context', help='Explicit local scientific context JSON')
    parser.add_argument('--computation-config', help='Explicit local NLP Computation Lab JSON configuration')
    parser.add_argument('--port', type=int, default=0, help='Loopback port (0 chooses an available port)')
    parser.add_argument('--module-manifest', action='store_true', help='Print native PAH capability manifest and exit')
    parser.add_argument('--check', action='store_true', help='Report local dependencies and policy; do not start a server')
    parser.add_argument('--native-file', help='Explicit local native text/CSV/TSV/JSON file')
    parser.add_argument('--native-format', choices=('text', 'csv', 'tsv', 'json'))
    parser.add_argument('--native-column', action='append', help='Exact native text column; repeat to select multiple')
    parser.add_argument('--matrix', help='Explicit local Shared matrix export (CSV/TSV)')
    parser.add_argument('--manifest', help='Explicit matching Shared JSON manifest')
    parser.add_argument('--ml-source', help='Explicit local ML_Lab source or registered matrix file')
    parser.add_argument('--ml-header-mode', choices=('present', 'absent', 'auto'),
                        help='Explicit owner header interpretation')
    parser.add_argument('--ml-collection-manifest', help='Optional explicit ML_Lab collection manifest')
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument('--ml-column', action='append', help='Exact source column title; repeat for ordered transfer')
    choices.add_argument('--ml-all-columns', action='store_true', help='Explicitly transfer all visible columns')
    parser.add_argument('--ml-format', choices=('csv', 'tsv'), help='Shared transfer format (default tsv)')
    parser.add_argument('--ml-publish-project', help='Explicitly publish through the ML_Lab owner in this project')
    args = parser.parse_args()
    from .computation_config import parse_config_json, ComputationConfig
    try:
        if args.computation_config:
            config = parse_config_json(Path(args.computation_config).read_text(encoding='utf-8'))
        else:
            config = ComputationConfig()
        from .scientific_context import parse_context_json
        science = (parse_context_json(Path(args.scientific_context).read_text(encoding='utf-8'))
                   if args.scientific_context else None)
    except (OSError, ValueError, UnicodeError) as exc:
        parser.error(str(exc))
    if args.module_manifest:
        from .pah_integration import module_manifest
        print(json.dumps(module_manifest(), indent=2))
        return 0
    if args.native_file is not None:
        if not args.native_format or args.matrix or args.ml_source:
            parser.error('--native-file requires --native-format and cannot combine with matrix/ML source')
        if args.native_format in ('csv','tsv') and not args.native_column:
            parser.error('CSV/TSV requires explicit --native-column')
    elif args.native_format or args.native_column:
        parser.error('--native-format/--native-column requires --native-file')
    ml_options = (args.ml_header_mode, args.ml_collection_manifest, args.ml_column,
                  args.ml_all_columns, args.ml_format, args.ml_publish_project)
    if args.ml_source is not None:
        if args.matrix is not None or args.manifest is not None:
            parser.error('Choose one explicit import source: --ml-source or --matrix/--manifest')
        if args.ml_header_mode is None or not (args.ml_column or args.ml_all_columns):
            parser.error('--ml-source requires --ml-header-mode and --ml-column or --ml-all-columns')
    elif any(ml_options):
        parser.error('ML_Lab options require --ml-source')
    if (args.matrix is None) != (args.manifest is None):
        parser.error('--matrix and --manifest must be supplied together')
    if args.check and (args.matrix is not None or args.ml_source is not None):
        parser.error('--check does not open matrix data')
    if args.check:
        report = dependency_report()
        print(json.dumps(report, indent=2))
        ready = (report['pah_shared']['ui']['ready'] and report['policy']['available']
                 and not report['pah_shared']['version_mismatch']
                 and not report['nlp_lab']['version_mismatch'])
        return 0 if ready else 1
    if not 0 <= args.port <= 65535:
        parser.error('port must be between 0 and 65535')
    try:
        # Keep the complete final export and its manifest alive for the duration
        # of an explicitly opened ML_Lab session, not only the text projection.
        native = ingest_native_file(args.native_file, corpus_id='native-workbench', source_id='explicit-native',
                                    format=args.native_format, columns=args.native_column) if args.native_file else None
        transfer = _open_cli_ml(args) if args.ml_source is not None else None
        workspace = (transfer.workspace if transfer is not None else
                     open_matrix_text_files(args.matrix, args.manifest) if args.matrix is not None else None)
        if transfer is None and workspace is not None and workspace.available.binding.owner == 'ml_lab':
            transfer = open_ml_lab_transfer_files(args.matrix, args.manifest)
    except MLTransferPublicationError as exc:
        print(json.dumps(exc.receipt, default=str), file=sys.stderr)
        parser.error(str(exc))
    except ContractError as exc:
        parser.error(str(exc))
    with create_server(args.port, matrix_workspace=workspace, corpus=native.corpus if native else None, ml_transfer=transfer, computation_config=config, scientific_context=science) as server:
        print(f'NLP_Lab: http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    raise SystemExit(main())
