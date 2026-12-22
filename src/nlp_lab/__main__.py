"""Explicit standalone application entry point."""
import argparse
import json
from pathlib import Path
import sys
from .runtime import dependency_report
from .contracts import ContractError
from .ml_transfer import MLTransferPublicationError


def main():
    parser = argparse.ArgumentParser(description='Start the local NLP_Lab native shell')
    parser.add_argument('--scientific-context', help='Explicit local scientific context JSON')
    parser.add_argument('--computation-config', help='Explicit local NLP Computation Lab JSON configuration')
    parser.add_argument('--instance-id', help='Explicit identity for this local instance')
    parser.add_argument('--workspace-id', help='Explicit workspace identity for this instance')
    parser.add_argument('--port', type=int, default=0, help='Loopback port (0 chooses an available port)')
    parser.add_argument('--module-manifest', action='store_true', help='Print native PAH capability manifest and exit')
    parser.add_argument('--check-offline', action='store_true', help='Run isolated native offline smoke checks and exit')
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
    if args.check_offline:
        if any(value for key, value in vars(args).items() if key != 'check_offline'):
            parser.error('--check-offline cannot be combined with other options')
        from .offline_check import run_offline_check
        report = run_offline_check()
        print(json.dumps(report, indent=2))
        return 0 if report['passed'] else 1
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
    from .launch_sources import sources_from_args, launch_native_server
    try:
        sources = sources_from_args(args)
        server = launch_native_server(args.port, sources=sources, computation_config=config,
                                      scientific_context=science, publish_project=args.ml_publish_project,
                                      instance_id=args.instance_id, workspace_id=args.workspace_id)
    except MLTransferPublicationError as exc:
        print(json.dumps(exc.receipt, default=str), file=sys.stderr)
        parser.error(str(exc))
    except (ContractError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    with server:
        if server.nlp_publication_receipt is not None:
            print(json.dumps(server.nlp_publication_receipt, indent=2), flush=True)
        print(f'NLP_Lab: http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    raise SystemExit(main())
