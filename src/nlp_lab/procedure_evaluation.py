"""NLP-09F: evaluate source-bound procedural graphs without inventing total order."""
from dataclasses import asdict, dataclass, fields

from .action_sequences import SequenceConfig, reconstruct_action_sequences
from .contracts import ContractError, _json_digest
from .procedures import validate_procedural_artifact
from .segmentation_evaluation import _metrics

_SYMMETRIC = frozenset({'unordered', 'concurrent', 'alternative'})
_STRUCTURES = _SYMMETRIC | {'conditional_on', 'repeats'}


@dataclass(frozen=True)
class ProcedureEvaluationConfig:
    unavailable: str = 'error'
    ambiguous: str = 'error'
    cycles: str = 'error'

    def __post_init__(self):
        if (self.unavailable not in ('error', 'exclude') or self.ambiguous not in ('error', 'exclude', 'include')
                or self.cycles not in ('error', 'exclude')):
            raise ContractError('Invalid procedure evaluation policy')


def parse_procedure_evaluation_config(value):
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(ProcedureEvaluationConfig)}:
        raise ContractError('Invalid procedure evaluation options')
    return ProcedureEvaluationConfig(**value)


def _closure(edges):
    """Reachability for a DAG, using iterative traversal."""
    forward = {}
    for a, b in edges:
        forward.setdefault(a, set()).add(b)
    result = set()
    for start in forward:
        seen, pending = set(), list(forward[start])
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(forward.get(node, ()))
        result.update((start, node) for node in seen)
    return result


def _project(row, sequence, names, statuses):
    ids = {a['id'] for a in sequence['actions']}
    direct = {(names[e['before_id']], names[e['after_id']]) for e in sequence['ordering_edges']}
    structures = set()
    for relation in row['relations']:
        a, b, kind = relation['source_id'], relation['target_id'], relation['kind']
        if (relation['review_status'] not in statuses or a not in ids or b not in ids
                or kind not in _STRUCTURES):
            continue
        a, b = names[a], names[b]
        if kind in _SYMMETRIC:
            a, b = sorted((a, b))
        structures.add((kind, a, b))
    return direct, structures


def _span_index(sequence):
    result = {}
    for action in sequence['actions']:
        span = (action['start'], action['end'])
        if span in result:
            raise ContractError('Duplicate action spans prevent unambiguous alignment')
        result[span] = action['id']
    return result


def _counts(pred, gold):
    return len(pred & gold), len(pred), len(gold)


def evaluate_procedure(corpus, reference, candidate, config=ProcedureEvaluationConfig()):
    """Align actions by exact original spans, then compare directed and structural edges.

    Reference annotations must be accepted. Candidate and accepted predictions
    are eligible. Mention order never supplies missing precedence evidence.
    """
    if not isinstance(config, ProcedureEvaluationConfig):
        raise ContractError('Expected procedure evaluation configuration')
    validate_procedural_artifact(reference, corpus)
    validate_procedural_artifact(candidate, corpus)
    gold_config = SequenceConfig(relation_statuses=('accepted',), action_statuses=('accepted',))
    pred_config = SequenceConfig(relation_statuses=('candidate', 'accepted'),
                                 action_statuses=('candidate', 'accepted'))
    gold_seq = reconstruct_action_sequences(corpus, reference, gold_config)
    pred_seq = reconstruct_action_sequences(corpus, candidate, pred_config)
    rows, excluded = [], []
    totals = {k: [0, 0, 0] for k in ('actions', 'direct_precedence', 'implied_precedence', 'structures')}
    reversed_total = exact_total = 0
    for gold, pred, gs, ps in zip(reference['records'], candidate['records'],
                                  gold_seq['records'], pred_seq['records']):
        rid = gold['record_id']
        if any(a['review_status'] in ('candidate', 'needs_review') for a in gold['actions']) or any(
                r['review_status'] in ('candidate', 'needs_review') for r in gold['relations']):
            raise ContractError(f'{rid}: reference contains unreviewed annotations')
        reason = None
        for side, seq in (('reference', gs), ('candidate', ps)):
            status = seq['analysis_status']
            if status == 'ambiguous':
                if config.ambiguous != 'include':
                    reason, policy = side + ':ambiguous', config.ambiguous
                    break
            elif status not in ('ok', 'no_match', 'empty'):
                reason, policy = side + ':' + status, config.unavailable
                break
            if not seq['acyclic']:
                reason, policy = side + ':cycle', config.cycles
                break
        if reason:
            if policy == 'error':
                raise ContractError(f'{rid}: {reason}')
            excluded.append({'record_id': rid, 'reason': reason})
            continue
        gi, pi = _span_index(gs), _span_index(ps)
        gold_names = {aid: ('reference', aid) for aid in gi.values()}
        pred_names = {aid: ('reference', gi[span]) if span in gi else ('candidate', aid)
                      for span, aid in pi.items()}
        ga, pa = set(gold_names.values()), set(pred_names.values())
        gd, gt = _project(gold, gs, gold_names, gold_config.relation_statuses)
        pd, pt = _project(pred, ps, pred_names, pred_config.relation_statuses)
        gc, pc = _closure(gd), _closure(pd)
        comparisons = {'actions': (pa, ga), 'direct_precedence': (pd, gd),
                       'implied_precedence': (pc, gc), 'structures': (pt, gt)}
        metrics = {}
        for name, (p, g) in comparisons.items():
            counts = _counts(p, g)
            totals[name] = [a+b for a,b in zip(totals[name], counts)]
            metrics[name] = _metrics(*counts)
        reversed_count = sum((b, a) in gc for a, b in pc)
        exact = pa == ga and pc == gc and pt == gt
        reversed_total += reversed_count
        exact_total += exact
        rows.append({'record_id': rid, 'action_alignment': [
            {'start': s, 'end': e, 'candidate_id': pi[(s,e)], 'reference_id': gi[(s,e)]}
            for s,e in sorted(pi.keys() & gi.keys())],
            'metrics': metrics, 'reversed_order_pairs': reversed_count, 'exact_graph': exact,
            'candidate_excluded_actions': ps['excluded_actions'],
            'candidate_ignored_relations': ps['ignored_relations'],
            'missing_implied_pairs': sorted(gc-pc), 'extra_implied_pairs': sorted(pc-gc),
            'missing_structures': sorted(gt-pt), 'extra_structures': sorted(pt-gt)})
    body = {'schema': 'nlp-lab.procedure-evaluation@1', 'corpus_sha256': corpus.corpus_sha256,
            'reference_sha256': reference['result_sha256'], 'candidate_sha256': candidate['result_sha256'],
            'reference_sequence_sha256': gold_seq['result_sha256'],
            'candidate_sequence_sha256': pred_seq['result_sha256'], 'config': asdict(config),
            'records': rows, 'excluded': excluded,
            'micro': {name: _metrics(*counts) for name, counts in totals.items()},
            'graph_metrics': {'evaluated': len(rows), 'exact_graphs': exact_total,
                              'exact_graph_accuracy': exact_total/len(rows) if rows else None,
                              'reversed_order_pairs': reversed_total}}
    # JSON round-trip makes witness tuples portable.
    import json
    body = json.loads(json.dumps(body, allow_nan=False))
    return {**body, 'result_sha256': _json_digest(body)}


def validate_procedure_evaluation(report, corpus, reference, candidate, config=ProcedureEvaluationConfig()):
    if report != evaluate_procedure(corpus, reference, candidate, config):
        raise ContractError('Procedure evaluation differs from source or configuration')
    return report
