"""Explicit standalone application entry point."""
import argparse
from .web import create_server


def main():
    parser = argparse.ArgumentParser(description='Start the local NLP_Lab native shell')
    parser.add_argument('--port', type=int, default=0, help='Loopback port (0 chooses an available port)')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('port must be between 0 and 65535')
    with create_server(args.port) as server:
        print(f'NLP_Lab: http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
