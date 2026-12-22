"""NLP-06J: sparse transition matrices and networks from recorded precedence."""
from collections import Counter
from dataclasses import asdict, dataclass

from .action_sequences import SequenceConfig, reconstruct_action_sequences
from .contracts import ContractError, _json_digest


@dataclass(frozen=True)
class TransitionOptions:
    measure: str = 'records'
    include_ambiguous: bool = False

    def __post_init__(self):
        if self.measure not in ('records', 'occurrences') or type(self.include_ambiguous) is not bool:
            raise ContractError('Invalid transition settings')


def build_action_transitions(corpus, procedural, *, sequence_config=SequenceConfig(),
                             options=TransitionOptions()):
    """Count direct canonical precedence edges, retaining source witnesses."""
    if not isinstance(options, TransitionOptions):
        raise ContractError('Expected TransitionOptions')
    sequences = reconstruct_action_sequences(corpus, procedural, sequence_config)
    source = {r['record_id']: r for r in procedural['records']}
    counts, witnesses = Counter(), {}
    eligible, excluded = [], []
    for row in sequences['records']:
        rid = row['record_id']
        allowed = ('ok', 'ambiguous') if options.include_ambiguous else ('ok',)
        if row['analysis_status'] not in allowed or not row['acyclic']:
            excluded.append({'record_id': rid, 'reason': 'analysis_or_cycle'})
            continue
        canonical = {a['id']: a['canonical_id'] for a in source[rid]['actions']}
        local = Counter()
        for edge in row['ordering_edges']:
            a, b = edge['before_id'], edge['after_id']
            pair = canonical.get(a), canonical.get(b)
            if None in pair:
                continue
            local[pair] += 1
            witnesses.setdefault(pair, []).append({'record_id': rid, 'before_id': a, 'after_id': b,
                'relation_ids': [r['relation_id'] for r in edge['relations']]})
        if not local:
            excluded.append({'record_id': rid, 'reason': 'no_canonical_order'})
            continue
        eligible.append(rid)
        counts.update(local if options.measure == 'occurrences' else local.keys())
    labels = sorted({a for pair in counts for a in pair})
    index = {a:i for i,a in enumerate(labels)}
    edges = [{'source': a, 'target': b, 'count': n, 'witnesses': witnesses[(a,b)]}
             for (a,b), n in sorted(counts.items())]
    body = {'schema': 'nlp-lab.action-transitions@1', 'corpus_sha256': corpus.corpus_sha256,
            'sequence_sha256': sequences['result_sha256'], 'options': asdict(options),
            'eligible': eligible, 'excluded': excluded, 'labels': labels,
            'entries': [[index[a], index[b], n] for (a,b),n in sorted(counts.items())],
            'network': {'nodes': [{'id': a} for a in labels], 'edges': edges}}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_action_transitions(result, corpus, procedural, **settings):
    if result != build_action_transitions(corpus, procedural, **settings):
        raise ContractError('Transition matrix differs from source or settings')
    return result
