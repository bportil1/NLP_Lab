"""Isolated smoke test for native offline execution.

The Python audit hook and import finder are diagnostic safeguards for cooperative
Python code. They are not an OS sandbox. The parent runs the probe in a fresh
interpreter so its permanent audit hook cannot affect the host application.
"""
from __future__ import annotations

import json
import subprocess
import sys

OPTIONAL_ROOTS = frozenset({
    'pah_shared', 'ml_lab', 'numpy', 'scipy', 'sklearn', 'pandas',
    'torch', 'tensorflow', 'transformers', 'sentence_transformers',
    'spacy', 'nltk', 'requests', 'httpx',
})
_BLOCKED_EVENTS = frozenset({
    'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname',
    'socket.gethostbyaddr', 'subprocess.Popen', 'os.system', 'os.posix_spawn',
    'os.exec', 'os.spawn',
})


class OfflineViolation(PermissionError):
    pass


def install_probe_guards(violations):
    """Install permanent process-local diagnostic guards. Use in a probe only."""
    class OptionalImportGuard:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition('.')[0] in OPTIONAL_ROOTS:
                violations.append({'kind': 'optional_import', 'name': fullname})
                raise ModuleNotFoundError(f'Offline probe blocked optional import {fullname}')
            return None

    def audit(event, args):
        if event in _BLOCKED_EVENTS or event.startswith('urllib.'):
            violations.append({'kind': 'audit_event', 'name': event})
            raise OfflineViolation(f'Offline probe blocked {event}')

    sys.meta_path.insert(0, OptionalImportGuard())
    sys.addaudithook(audit)


def probe():
    """Exercise representative standard-library-only operations in this process."""
    violations, checks = [], []
    preloaded = sorted({name.partition('.')[0] for name in sys.modules} & OPTIONAL_ROOTS)
    install_probe_guards(violations)
    try:
        from .contracts import NativeTextRef
        from .corpus import TextCorpus, TextRecord
        from .tokenization import TokenizationConfig, tokenize_text
        from .embeddings import LocalWordEmbeddingProvider, embed_text
        from .chunk_processing import ChunkPlan, process_chunks
        from .pah_integration import module_manifest
        record = TextRecord.from_text(NativeTextRef('offline-probe', '1', '1'), 'Check; reset.')
        corpus = TextCorpus('offline-probe', (record,))
        checks.append({'name': 'corpus', 'passed': len(corpus.records) == 1})
        checks.append({'name': 'tokenization', 'passed': bool(tokenize_text(
            record.original_text, TokenizationConfig(level='word')))})
        vectors = LocalWordEmbeddingProvider({'check': [1.0, 0.0]})
        checks.append({'name': 'local_embedding', 'passed': embed_text(
            record.original_text, vectors)[0]['matched_tokens'] == 1})
        chunks = list(process_chunks(ChunkPlan.create(corpus, 1, 'identity@1'),
                                    lambda r: r.record_id))
        checks.append({'name': 'chunk_processing', 'passed': chunks[0].values == (record.record_id,)})
        checks.append({'name': 'manifest', 'passed': module_manifest()['module_id'] == 'nlp_lab'})
    except Exception as exc:
        checks.append({'name': 'probe_exception', 'passed': False,
                       'error_type': type(exc).__name__, 'message': str(exc)})
    return {'schema': 'nlp-lab.offline-probe@1',
            'passed': not preloaded and not violations and all(c['passed'] for c in checks),
            'checks': checks, 'violations': violations, 'preloaded_optional_modules': preloaded,
            'scope': 'Representative native Python paths; no OS-level sandbox or full workflow certification.'}


def run_offline_check(*, timeout=30):
    """Run the diagnostic in a fresh interpreter; never install dependencies."""
    try:
        result = subprocess.run([sys.executable, '-m', 'nlp_lab.offline_check'],
                                capture_output=True, text=True, timeout=timeout, check=False)
        report = json.loads(result.stdout)
        if not isinstance(report, dict) or report.get('schema') != 'nlp-lab.offline-probe@1':
            raise ValueError('Unexpected probe response')
        if result.returncode != 0:
            report['passed'] = False
        return report
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return {'schema': 'nlp-lab.offline-probe@1', 'passed': False,
                'error_type': type(exc).__name__, 'message': str(exc)}


if __name__ == '__main__':
    report = probe()
    print(json.dumps(report))
    raise SystemExit(0 if report['passed'] else 1)
