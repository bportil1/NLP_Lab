"""NLP-06I: frequent paths of explicitly recorded action precedence."""
from collections import Counter
from dataclasses import asdict, dataclass

from .action_sequences import SequenceConfig, reconstruct_action_sequences
from .contracts import ContractError, _json_digest


@dataclass(frozen=True)
class PatternOptions:
    max_length: int = 2
    min_records: int = 2

    def __post_init__(self):
        if (type(self.max_length) is not int or self.max_length < 2
                or type(self.min_records) is not int or self.min_records < 1):
            raise ContractError('Invalid sequential pattern settings')


def discover_sequential_patterns(corpus, procedural, *, sequence_config=SequenceConfig(),
                                 options=PatternOptions()):
    """Count direct precedence paths once per record. No order is inferred from text."""
    if not isinstance(options, PatternOptions):
        raise ContractError('Expected PatternOptions')
    seq = reconstruct_action_sequences(corpus, procedural, sequence_config)
    source = {r['record_id']: r for r in procedural['records']}
    support, witnesses, eligible, excluded = Counter(), {}, [], []
    for row in seq['records']:
        rid = row['record_id']
        if row['analysis_status'] != 'ok' or not row['acyclic'] or not row['has_ordering_evidence']:
            excluded.append({'record_id': rid, 'reason': 'analysis_or_order_unavailable'})
            continue
        canonical = {a['id']: a['canonical_id'] for a in source[rid]['actions']}
        edges = {}
        for edge in row['ordering_edges']:
            a, b = edge['before_id'], edge['after_id']
            if canonical.get(a) is not None and canonical.get(b) is not None:
                edges.setdefault(a, []).append(b)
        if not edges:
            excluded.append({'record_id': rid, 'reason': 'canonical_order_unavailable'})
            continue
        eligible.append(rid)
        found = {}
        stack = [(a, b) for a in sorted(edges) for b in sorted(edges[a])]
        while stack:
            path = stack.pop()
            pattern = tuple(canonical[a] for a in path)
            found.setdefault(pattern, path)
            if len(path) < options.max_length:
                stack.extend(path + (b,) for b in sorted(edges.get(path[-1], ())))
        support.update(found.keys())
        for pattern, path in found.items():
            witnesses.setdefault(pattern, []).append({'record_id': rid, 'action_ids': list(path)})
    patterns = [{'actions': list(p), 'count': n, 'support': n / len(eligible),
                 'witnesses': witnesses[p]} for p, n in sorted(support.items(), key=lambda x: (len(x[0]), x[0]))
                if n >= options.min_records]
    body = {'schema': 'nlp-lab.sequential-patterns@1', 'corpus_sha256': corpus.corpus_sha256,
            'sequence_sha256': seq['result_sha256'], 'options': asdict(options),
            'eligible': eligible, 'excluded': excluded, 'patterns': patterns}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_sequential_patterns(result, corpus, procedural, **options):
    if result != discover_sequential_patterns(corpus, procedural, **options):
        raise ContractError('Sequential patterns differ from recorded source relations')
    return result
