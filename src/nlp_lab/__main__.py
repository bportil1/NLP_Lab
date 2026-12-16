"""Explicit standalone application entry point."""
import argparse
import json
from .runtime import dependency_report
from .web import create_server


def main():
    parser = argparse.ArgumentParser(description='Start the local NLP_Lab native shell')
    parser.add_argument('--port', type=int, default=0, help='Loopback port (0 chooses an available port)')
    parser.add_argument('--check', action='store_true', help='Report local dependencies and policy; do not start a server')
    args = parser.parse_args()
    if args.check:
        report = dependency_report()
        print(json.dumps(report, indent=2))
        ready = (report['pah_shared']['ui']['ready'] and report['policy']['available']
                 and not report['pah_shared']['version_mismatch']
                 and not report['nlp_lab']['version_mismatch'])
        return 0 if ready else 1
    if not 0 <= args.port <= 65535:
        parser.error('port must be between 0 and 65535')
    with create_server(args.port) as server:
        print(f'NLP_Lab: http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    raise SystemExit(main())
