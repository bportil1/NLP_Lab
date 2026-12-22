"""NLP-06L: recorded procedural variants and process edge discovery."""
from collections import Counter, defaultdict
from itertools import permutations, product
from math import factorial, prod

from .action_sequences import SequenceConfig, reconstruct_action_sequences
from .contracts import ContractError, _json_digest


def _signature(labels, edges, budget):
    """Canonical labeled directed graph, including repeated action occurrences."""
    groups = defaultdict(list)
    for node, label in labels.items():
        groups[label].append(node)
    ordered = sorted(groups)
    size = prod(factorial(len(groups[label])) for label in ordered)
    if size > budget:
        return None
    best = None
    for arrangement in product(*(permutations(sorted(groups[label])) for label in ordered)):
        nodes = [node for group in arrangement for node in group]
        index = {node:i for i,node in enumerate(nodes)}
        encoded = tuple(sorted((index[a], index[b]) for a,b in edges))
        if best is None or encoded < best:
            best = encoded
    return [label for label in ordered for _ in groups[label]], list(best or ())


def discover_process_variants(corpus, procedural, *, max_permutations,
                              sequence_config=SequenceConfig()):
    """Group exact labeled precedence graphs up to occurrence renaming.

    The caller supplies a canonicalization budget per record. Records over
    budget are reported as excluded. Direct recorded edges are retained.
    """
    if type(max_permutations) is not int or max_permutations < 1:
        raise ContractError('max_permutations must be a positive integer')
    sequences = reconstruct_action_sequences(corpus, procedural, sequence_config)
    source = {r['record_id']: r for r in procedural['records']}
    variants, edge_counts, excluded = {}, Counter(), []
    for row in sequences['records']:
        rid = row['record_id']
        if row['analysis_status'] != 'ok' or not row['acyclic'] or not row['has_ordering_evidence']:
            excluded.append({'record_id': rid, 'reason': 'unavailable_or_cyclic_order'})
            continue
        ids = {a['id'] for a in row['actions']}
        labels = {a['id']: a['canonical_id'] for a in source[rid]['actions'] if a['id'] in ids}
        if any(label is None for label in labels.values()):
            excluded.append({'record_id': rid, 'reason': 'unmapped_action'})
            continue
        edges = [(e['before_id'], e['after_id']) for e in row['ordering_edges']]
        signature = _signature(labels, edges, max_permutations)
        if signature is None:
            excluded.append({'record_id': rid, 'reason': 'canonicalization_budget'})
            continue
        names, links = signature
        graph = {'labels': names, 'edges': [list(e) for e in links]}
        key = _json_digest(graph)
        if key not in variants:
            variants[key] = {'variant_id': key, 'graph': graph, 'record_ids': []}
        variants[key]['record_ids'].append(rid)
        edge_counts.update({(labels[a], labels[b]) for a,b in edges})
    total = sum(len(v['record_ids']) for v in variants.values())
    result_variants = [{**v, 'count': len(v['record_ids']), 'support': len(v['record_ids']) / total}
                       for _,v in sorted(variants.items())]
    body = {'schema': 'nlp-lab.process-variants@1', 'corpus_sha256': corpus.corpus_sha256,
            'sequence_sha256': sequences['result_sha256'], 'max_permutations': max_permutations,
            'eligible_count': total, 'variants': result_variants, 'excluded': excluded,
            'process_edges': [{'source': a, 'target': b, 'record_count': n, 'support': n / total}
                              for (a,b),n in sorted(edge_counts.items())]}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_process_variants(result, corpus, procedural, **settings):
    if result != discover_process_variants(corpus, procedural, **settings):
        raise ContractError('Process variants differ from recorded source or settings')
    return result
