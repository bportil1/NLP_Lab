"""Explicit standalone application entry point."""
import argparse
import json
from .runtime import dependency_report
from .web import create_server
from .contracts import ContractError
from .matrix_selection import open_matrix_text_files


def main():
    parser = argparse.ArgumentParser(description='Start the local NLP_Lab native shell')
    parser.add_argument('--port', type=int, default=0, help='Loopback port (0 chooses an available port)')
    parser.add_argument('--check', action='store_true', help='Report local dependencies and policy; do not start a server')
    parser.add_argument('--matrix', help='Explicit local Shared matrix export (CSV/TSV)')
    parser.add_argument('--manifest', help='Explicit matching Shared JSON manifest')
    args = parser.parse_args()
    if (args.matrix is None) != (args.manifest is None):
        parser.error('--matrix and --manifest must be supplied together')
    if args.check and args.matrix is not None:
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
        workspace = (open_matrix_text_files(args.matrix, args.manifest)
                     if args.matrix is not None else None)
    except ContractError as exc:
        parser.error(str(exc))
    with create_server(args.port, matrix_workspace=workspace) as server:
        print(f'NLP_Lab: http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    raise SystemExit(main())
