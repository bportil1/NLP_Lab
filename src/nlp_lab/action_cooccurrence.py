"""NLP-06H: unordered action combinations across source procedures."""
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations

from .action_matrix import ActionMatrixConfig, validate_action_matrix
from .contracts import ContractError, _json_digest

SCHEMA = 'nlp-lab.action-cooccurrence@1'


@dataclass(frozen=True)
class CooccurrenceOptions:
    max_size: int = 2
    min_count: int = 2
    include_partial: bool = False

    def __post_init__(self):
        if (type(self.max_size) is not int or self.max_size < 1
                or type(self.min_count) is not int or self.min_count < 1
                or type(self.include_partial) is not bool):
            raise ContractError('Invalid co-occurrence settings')


def analyze_action_combinations(corpus, procedural, matrix, *,
                                matrix_config=ActionMatrixConfig(), options=CooccurrenceOptions()):
    """Count each canonical action once per eligible procedure, regardless of repeats."""
    if not isinstance(options, CooccurrenceOptions):
        raise ContractError('Expected CooccurrenceOptions')
    validate_action_matrix(matrix, corpus, procedural, matrix_config)
    counts, eligible, excluded = Counter(), [], []
    for row in matrix['rows']:
        if row['status'] != 'observed' and not (options.include_partial and row['status'] == 'partial'):
            excluded.append({'record_id': row['record_id'], 'status': row['status']})
            continue
        ids = sorted({matrix['features'][i]['canonical_id'] for i, value in row['entries'] if value > 0})
        eligible.append({'record_id': row['record_id'], 'actions': ids})
        for size in range(1, min(len(ids), options.max_size) + 1):
            counts.update(combinations(ids, size))
    total = len(eligible)
    itemsets = [{'actions': list(ids), 'count': count, 'support': count / total}
                for ids, count in sorted(counts.items(), key=lambda p: (len(p[0]), p[0]))
                if count >= options.min_count]
    pairs = []
    for ids, count in sorted(counts.items()):
        if len(ids) == 2 and count >= options.min_count:
            a, b = ids
            ca, cb = counts[(a,)], counts[(b,)]
            pairs.append({'actions': [a, b], 'count': count, 'support': count / total,
                          'confidence_a_to_b': count / ca, 'confidence_b_to_a': count / cb,
                          'lift': count * total / (ca * cb)})
    body = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
            'matrix_sha256': matrix['result_sha256'], 'procedural_sha256': procedural['result_sha256'],
            'options': asdict(options), 'eligible_count': total, 'eligible': eligible,
            'excluded': excluded, 'itemsets': itemsets, 'pairs': pairs}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_action_combinations(result, corpus, procedural, matrix, **settings):
    if result != analyze_action_combinations(corpus, procedural, matrix, **settings):
        raise ContractError('Action co-occurrence result differs from source or settings')
    return result
