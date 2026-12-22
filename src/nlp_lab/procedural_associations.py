"""NLP-05H: descriptive associations with source-bound matrix variables.

Each observation is an original text record. Procedure membership is supplied
explicitly; action counts refer to recorded annotations, not verified execution.
"""
from collections import Counter
from dataclasses import dataclass
from math import fsum, isfinite, sqrt

from .action_matrix import ActionMatrixConfig, build_action_matrix
from .contracts import ContractError, TextCellRef, _id, _json_digest
from .corpus import TextCorpus
from .ingestion import _decode_matrix_payload
from .ml_transfer import MLMatrixTransfer


@dataclass(frozen=True)
class AssociationConfig:
    numeric: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    action_statuses: tuple[str, ...] = ('accepted',)

    def __post_init__(self):
        if any(not isinstance(v, tuple) for v in (self.numeric, self.categorical, self.action_statuses)):
            raise ContractError('Selections must be tuples')
        cols = self.numeric + self.categorical
        for col in cols:
            _id(col, 'variable column ID')
        if not cols or len(set(cols)) != len(cols):
            raise ContractError('Select distinct dataset variables')
        ActionMatrixConfig(review_statuses=self.action_statuses)


def _pearson(pairs):
    if len(pairs) < 2:
        return None
    x, y = zip(*pairs)
    sx, sy = max(map(abs, x)), max(map(abs, y))
    if not sx or not sy:
        return None
    x, y = [v / sx for v in x], [v / sy for v in y]
    mx, my = fsum(x) / len(x), fsum(y) / len(y)
    dx, dy = [v - mx for v in x], [v - my for v in y]
    xx, yy = fsum(v*v for v in dx), fsum(v*v for v in dy)
    if not xx or not yy:
        return None
    return max(-1.0, min(1.0, fsum(a*b for a, b in zip(dx, dy)) / sqrt(xx) / sqrt(yy)))


def _cramers_v(pairs):
    counts = Counter(pairs)
    xs, ys = Counter(), Counter()
    for (x, y), count in counts.items():
        xs[x] += count
        ys[y] += count
    if len(xs) < 2 or len(ys) < 2:
        return None, counts
    n = len(pairs)
    # Sum over observed cells; equivalent to Pearson chi-square / n.
    phi2 = max(0.0, fsum(count * count / (xs[x] * ys[y]) for (x, y), count in counts.items()) - 1)
    return min(1.0, sqrt(phi2 / min(len(xs)-1, len(ys)-1))), counts


def analyze_procedural_associations(source, corpus, procedural, *, text_column_id,
                                    config, procedure_membership=()):
    """Compute pairwise-complete descriptive statistics without causal claims.

    Membership is a tuple of (corpus record ID, procedure ID) pairs. Unmapped
    records are excluded from procedure comparisons and retained for actions.
    """
    if (not isinstance(source, MLMatrixTransfer) or not isinstance(corpus, TextCorpus)
            or corpus.selection is None or source.binding != corpus.selection.binding
            or not isinstance(config, AssociationConfig)):
        raise ContractError('Expected matching matrix source, corpus and association configuration')
    if corpus.selection.column_ids != (text_column_id,):
        raise ContractError('Select exactly one source text column')
    variables = config.numeric + config.categorical
    if text_column_id in variables:
        raise ContractError('Text source cannot also be a dataset variable')
    expected = source.workspace.materialize(
        {'source': source.workspace.profile()['source'], 'column_ids': [text_column_id]},
        corpus_id=corpus.corpus_id, row_ids=list(corpus.selection.row_ids))
    if expected.records != corpus.records:
        raise ContractError('Corpus differs from original matrix values')
    decoded = _decode_matrix_payload(source.payload())
    column_ids = {c['id'] for c in decoded['columns']}
    if set(variables) - column_ids:
        raise ContractError('Unknown dataset variable')
    rows = {r['id']: r['values'] for r in decoded['rows']}
    records = {r.record_id: r for r in corpus.records}
    if (not isinstance(procedure_membership, tuple)
            or any(not isinstance(p, tuple) or len(p) != 2 for p in procedure_membership)):
        raise ContractError('Expected explicit procedure membership pairs')
    membership = {}
    for rid, group in procedure_membership:
        _id(rid, 'record ID')
        _id(group, 'procedure ID')
        if rid not in records or rid in membership:
            raise ContractError('Unknown or duplicate procedure membership')
        membership[rid] = group
    matrix_config = ActionMatrixConfig(measures=('presence', 'frequency'),
                                       review_statuses=config.action_statuses)
    matrix = build_action_matrix(corpus, procedural, matrix_config)
    eligible = [r for r in matrix['rows'] if r['status'] == 'observed']
    excluded = [{'record_id': r['record_id'], 'status': r['status']}
                for r in matrix['rows'] if r['status'] != 'observed']
    actions = matrix['canonical_ids']
    features = [('action', a, measure) for a in actions for measure in ('presence', 'frequency')]
    features += [('procedure', p, 'membership') for p in sorted(set(membership.values()))]
    observations = []
    for row in eligible:
        rid = row['record_id']
        ref = records[rid].reference
        if not isinstance(ref, TextCellRef) or ref.row_id not in rows:
            raise ContractError('Record lacks original matrix row')
        counts = Counter()
        for index, value in row['entries']:
            feature = matrix['features'][index]
            if feature['measure'] == 'frequency':
                counts[feature['canonical_id']] = value
        observations.append((rid, rows[ref.row_id], counts, membership.get(rid)))
    results = []
    for kind, key, measure in features:
        for col in variables:
            numeric = col in config.numeric
            if not numeric and measure == 'frequency':
                continue
            pairs, ids, missing = [], [], 0
            for rid, values, counts, group in observations:
                if kind == 'procedure' and group is None:
                    missing += 1
                    continue
                x = (int(group == key) if kind == 'procedure' else
                     counts[key] if measure == 'frequency' else int(counts[key] > 0))
                y = values.get(col)
                if y is None:
                    missing += 1
                    continue
                if numeric:
                    if (type(y) not in (int, float) or
                            (type(y) is int and abs(y) > 2**53 - 1) or not isfinite(y)):
                        raise ContractError('Numeric variable requires finite representable numbers')
                elif type(y) is not str:
                    raise ContractError('Categorical variable requires text values')
                pairs.append((x, y))
                ids.append(rid)
            if numeric:
                score = _pearson(pairs)
                method = 'pearson_r'
                detail = None
            else:
                score, counts = _cramers_v(pairs)
                method = 'cramers_v'
                detail = [{'present': x, 'category': y, 'count': n}
                          for (x, y), n in sorted(counts.items())]
            results.append({'feature_kind': kind, 'feature_id': key, 'measure': measure,
                'variable_id': col, 'method': method, 'score': score,
                'state': 'undefined' if score is None else 'computed', 'n': len(pairs),
                'missing_pairs': missing, 'record_ids': ids, 'contingency': detail})
    body = {'schema': 'nlp-lab.procedural-associations@1',
            'source_manifest_sha256': source.binding.manifest_sha256,
            'corpus_sha256': corpus.corpus_sha256, 'procedural_sha256': procedural['result_sha256'],
            'action_matrix_sha256': matrix['result_sha256'], 'text_column_id': text_column_id,
            'settings': {'numeric': list(config.numeric), 'categorical': list(config.categorical),
                         'action_statuses': list(config.action_statuses)},
            'procedure_membership': [list(p) for p in procedure_membership],
            'excluded': excluded, 'associations': results}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_procedural_associations(result, source, corpus, procedural, **settings):
    if result != analyze_procedural_associations(source, corpus, procedural, **settings):
        raise ContractError('Associations differ from source or settings')
    return result
