"""NLP-09E: canonical text and explicitly reviewed pair equivalence evaluation."""
from dataclasses import asdict, dataclass, fields
from math import isfinite, sqrt
import re

from .contracts import ContractError, _id, _json_digest
from .normalization import NormalizationConfig, normalize_corpus, normalize_text
from .reference_datasets import validate_reference_dataset
from .embeddings import LocalWordEmbeddingProvider, embed_text

PAIR_SCHEMA = 'nlp-lab.equivalence-reference@1'


def parse_normalization_config(value):
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(NormalizationConfig)}:
        raise ContractError('Invalid normalization configuration')
    return NormalizationConfig(**value)


def _seal(body):
    return {**body, 'result_sha256': _json_digest(body)}


def evaluate_normalization(corpus, reference, config, *, incomplete='error'):
    """Compare derived text verbatim to reviewed single-label canonical strings."""
    if incomplete not in ('error', 'exclude'):
        raise ContractError('Invalid incomplete reference policy')
    validate_reference_dataset(reference, corpus)
    if reference['spec']['task'] != 'single_label':
        raise ContractError('Normalization requires canonical strings as single labels')
    candidate = normalize_corpus(corpus, config)
    by_id = {row['record_id']: row for row in candidate['records']}
    rows, excluded = [], []
    correct = changed = 0
    for truth in reference['rows']:
        rid = truth['record_id']
        if truth['status'] != 'annotated':
            if incomplete == 'error':
                raise ContractError(f"{rid}: reference {truth['status']}")
            excluded.append({'record_id': rid, 'reason': truth['status']})
            continue
        derived = by_id[rid]
        actual = derived['derived_text']
        match = actual == truth['value']
        correct += match
        changed += derived['changed']
        rows.append({'record_id': rid, 'expected': truth['value'], 'actual': actual,
                     'correct': match, 'changed': derived['changed']})
    return _seal({'schema': 'nlp-lab.normalization-evaluation@1',
                  'corpus_sha256': corpus.corpus_sha256, 'reference_sha256': reference['result_sha256'],
                  'candidate_sha256': candidate['result_sha256'], 'config': asdict(config),
                  'incomplete': incomplete, 'records': rows, 'excluded': excluded,
                  'metrics': {'evaluated': len(rows), 'correct': correct, 'incorrect': len(rows)-correct,
                              'changed': changed, 'accuracy': correct / len(rows) if rows else None}})


def build_equivalence_reference(corpus, pairs):
    """Bind explicit pair judgments to the source revision. Reviewer IDs are caller supplied."""
    records = {r.record_id: r for r in corpus.records}
    if not isinstance(pairs, list):
        raise ContractError('Pair judgments must be an array')
    result, seen = [], set()
    for pair in pairs:
        if not isinstance(pair, dict) or set(pair) != {'left', 'right', 'equivalent', 'reviewer'}:
            raise ContractError('Each pair requires left, right, equivalent and reviewer')
        left, right = pair['left'], pair['right']
        if (type(left) is not str or type(right) is not str or left not in records
                or right not in records or left == right or type(pair['equivalent']) is not bool):
            raise ContractError('Invalid equivalence pair')
        _id(pair['reviewer'], 'pair reviewer')
        key = tuple(sorted((left, right)))
        if key in seen:
            raise ContractError('Duplicate unordered equivalence pair')
        seen.add(key)
        result.append(dict(pair))
    return _seal({'schema': PAIR_SCHEMA, 'corpus_id': corpus.corpus_id,
                  'corpus_sha256': corpus.corpus_sha256,
                  'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
                  'pairs': result})


def validate_equivalence_reference(reference, corpus):
    if (not isinstance(reference, dict) or set(reference) != {
            'schema', 'corpus_id', 'corpus_sha256', 'selection_sha256', 'pairs', 'result_sha256'}
            or reference != build_equivalence_reference(corpus, reference['pairs'])):
        raise ContractError('Equivalence reference differs from source or judgments')
    return reference


@dataclass(frozen=True)
class EquivalenceConfig:
    method: str = 'token_jaccard'
    threshold: float = 0.8
    normalization: NormalizationConfig = NormalizationConfig(unicode_form='NFC', case='casefold',
                                                              whitespace='collapse_all', strip_edges=True)
    unavailable: str = 'error'

    def __post_init__(self):
        if (self.method not in ('normalized_exact', 'token_jaccard', 'embedding_cosine')
                or type(self.threshold) not in (float, int) or not -1 <= self.threshold <= 1
                or not isfinite(self.threshold)
                or (self.method != 'embedding_cosine' and self.threshold <= 0)
                or not isinstance(self.normalization, NormalizationConfig)
                or self.unavailable not in ('error', 'exclude')):
            raise ContractError('Invalid equivalence evaluation options')


def parse_equivalence_config(value):
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(EquivalenceConfig)}:
        raise ContractError('Invalid equivalence configuration')
    options = dict(value)
    if 'normalization' in options:
        options['normalization'] = parse_normalization_config(options['normalization'])
    return EquivalenceConfig(**options)


def _cosine(a, b):
    if a is None or b is None:
        return None
    # Scale first to avoid overflow with large finite input values.
    sa, sb = max(map(abs, a)), max(map(abs, b))
    if not sa or not sb:
        return None
    a, b = [v / sa for v in a], [v / sb for v in b]
    return max(-1.0, min(1.0, sum(x*y for x, y in zip(a, b)) /
                         (sqrt(sum(x*x for x in a)) * sqrt(sum(y*y for y in b)))))


def evaluate_equivalence(corpus, reference, config=EquivalenceConfig(), *, provider=None):
    """Score only explicitly supplied pairs. Similarity is not proof of equivalence."""
    if not isinstance(config, EquivalenceConfig):
        raise ContractError('Expected equivalence configuration')
    if config.method == 'embedding_cosine':
        if not isinstance(provider, LocalWordEmbeddingProvider):
            raise ContractError('Cosine evaluation requires an explicit local word-vector provider')
    elif provider is not None:
        raise ContractError('Embedding provider only applies to cosine evaluation')
    validate_equivalence_reference(reference, corpus)
    records = {r.record_id: r for r in corpus.records}
    cache, rows, excluded = {}, [], []
    confusion = dict(tp=0, fp=0, tn=0, fn=0)

    def prepare(rid):
        if rid not in cache:
            original = records[rid].original_text
            text = None if original is None else normalize_text(original, config.normalization)
            value, coverage = text, None
            if not text:
                value = None
            elif config.method == 'token_jaccard':
                value = set(re.findall(r'\w+', text, flags=re.UNICODE)) or None
            elif config.method == 'embedding_cosine':
                unit = embed_text(text, provider)[0]
                value = unit['vector']
                coverage = {'matched_tokens': unit['matched_tokens'], 'total_tokens': unit['total_tokens']}
            cache[rid] = (value, coverage)
        return cache[rid]

    for pair in reference['pairs']:
        a, ca = prepare(pair['left'])
        b, cb = prepare(pair['right'])
        score = None
        if a is not None and b is not None:
            if config.method == 'normalized_exact':
                score = float(a == b)
            elif config.method == 'token_jaccard':
                score = len(a & b) / len(a | b)
            else:
                score = _cosine(a, b)
        if score is None:
            if config.unavailable == 'error':
                raise ContractError('Pair has missing, empty or unscorable text')
            excluded.append({**pair, 'reason': 'unscorable'})
            continue
        predicted = score >= config.threshold
        truth = pair['equivalent']
        key = ('tp' if truth else 'fp') if predicted else ('fn' if truth else 'tn')
        confusion[key] += 1
        rows.append({**pair, 'score': score, 'predicted_equivalent': predicted,
                     'coverage': {'left': ca, 'right': cb}})
    tp, fp, tn, fn = (confusion[k] for k in ('tp', 'fp', 'tn', 'fn'))
    return _seal({'schema': 'nlp-lab.equivalence-evaluation@1',
                  'corpus_sha256': corpus.corpus_sha256, 'reference_sha256': reference['result_sha256'],
                  'reference': reference,
                  'provider_sha256': provider.descriptor()['model_sha256'] if provider else None,
                  'config': asdict(config), 'records': rows, 'excluded': excluded,
                  'metrics': {**confusion, 'evaluated': len(rows),
                              'accuracy': (tp+tn)/len(rows) if rows else None,
                              'precision': tp/(tp+fp) if tp+fp else None,
                              'recall': tp/(tp+fn) if tp+fn else None,
                              'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}})


def validate_equivalence_evaluation(report, corpus, reference, config, *, provider=None):
    if report != evaluate_equivalence(corpus, reference, config, provider=provider):
        raise ContractError('Equivalence evaluation differs from source or configuration')
    return report
