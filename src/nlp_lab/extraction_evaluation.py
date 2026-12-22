"""NLP-09D: source-bound entity and action span evaluation."""
from collections import deque
from dataclasses import asdict, dataclass
from math import isfinite

from .contracts import ContractError, _json_digest
from .linguistic_providers import validate_linguistic_result
from .named_entities import NER_CAPABILITY
from .domain_entities import DOMAIN_NER_CAPABILITY
from .procedures import validate_procedural_artifact
from .reference_datasets import validate_reference_dataset
from .segmentation_evaluation import _metrics


@dataclass(frozen=True)
class ExtractionEvaluationConfig:
    label_mode: str = 'label'
    min_iou: float = 0.5
    incomplete: str = 'error'
    unsuccessful: str = 'error'
    ambiguous: str = 'error'

    def __post_init__(self):
        if (self.label_mode not in ('label', 'span')
                or type(self.min_iou) not in (int, float) or not isfinite(self.min_iou)
                or not 0 < self.min_iou <= 1
                or self.incomplete not in ('error', 'exclude')
                or self.unsuccessful not in ('error', 'exclude')
                or self.ambiguous not in ('error', 'exclude', 'include')):
            raise ContractError('Invalid extraction evaluation options')


def _iou(a, b):
    intersection = max(0, min(a['end'], b['end']) - max(a['start'], b['start']))
    return intersection / (max(a['end'], b['end']) - min(a['start'], b['start']))


def _match(predicted, reference, threshold, typed):
    """Maximum-cardinality bipartite matching. Ties are deterministic."""
    edges = []
    for p in predicted:
        eligible = []
        for j, r in enumerate(reference):
            if typed and p['label'] != r['label']:
                continue
            overlap = _iou(p, r)
            if overlap >= threshold:
                eligible.append((-overlap, j))
        edges.append([j for _, j in sorted(eligible)])
    left, right = {}, {}
    for root in range(len(predicted)):
        queue, visited, parents = deque([root]), {root}, {}
        end = None
        while queue and end is None:
            i = queue.popleft()
            for j in edges[i]:
                if j in parents:
                    continue
                parents[j] = i
                if j not in right:
                    end = j
                    break
                next_i = right[j]
                if next_i not in visited:
                    visited.add(next_i)
                    queue.append(next_i)
        if end is not None:
            j = end
            while True:
                i = parents[j]
                previous = left.get(i)
                left[i], right[j] = j, i
                if previous is None:
                    break
                j = previous
    return [{'predicted_index': i, 'reference_index': j,
             'iou': _iou(predicted[i], reference[j])} for i, j in sorted(left.items())]


def _spans(items, label_key):
    spans = [{'start': v['start'], 'end': v['end'], 'label': v[label_key]} for v in items]
    return sorted(spans, key=lambda v: (v['start'], v['end'], v['label'] or ''))


def _evaluate(corpus, reference, candidate, options, kind, candidate_rows):
    if not isinstance(options, ExtractionEvaluationConfig):
        raise ContractError('Expected extraction evaluation options')
    validate_reference_dataset(reference, corpus)
    if reference['spec']['task'] != 'spans':
        raise ContractError('Extraction evaluation requires span references')
    typed = options.label_mode == 'label'
    predictions = {r['record_id']: r for r in candidate_rows}
    rows, excluded = [], []
    totals = {mode: [0, 0, 0] for mode in ('exact', 'overlap')}
    labels = {}
    for truth in reference['rows']:
        rid = truth['record_id']
        row = predictions[rid]
        status = row['analysis_status']
        reason = None
        if truth['status'] != 'annotated':
            reason, policy = 'reference:' + truth['status'], options.incomplete
        elif status == 'ambiguous':
            if options.ambiguous != 'include':
                reason, policy = 'candidate:ambiguous', options.ambiguous
        elif status not in ('ok', 'no_match', 'empty'):
            reason, policy = 'candidate:' + status, options.unsuccessful
        if reason is not None:
            if policy == 'error':
                raise ContractError(f'{rid}: {reason}')
            excluded.append({'record_id': rid, 'reason': reason})
            continue
        items = row['annotations'] if kind == 'entities' else row['actions']
        pred = _spans(items, 'label' if kind == 'entities' else 'canonical_id')
        if typed and any(not p['label'] for p in pred):
            raise ContractError(f'{rid}: typed action evaluation requires canonical IDs')
        gold = _spans(truth['value'], 'label')
        metrics, matches = {}, {}
        for mode, threshold in (('exact', 1), ('overlap', options.min_iou)):
            pairs = _match(pred, gold, threshold, typed)
            matches[mode] = pairs
            counts = (len(pairs), len(pred), len(gold))
            metrics[mode] = _metrics(*counts)
            totals[mode] = [a + b for a, b in zip(totals[mode], counts)]
            if typed:
                for label in sorted({p['label'] for p in pred + gold}):
                    counts = (sum(pred[p['predicted_index']]['label'] == label for p in pairs),
                              sum(p['label'] == label for p in pred),
                              sum(p['label'] == label for p in gold))
                    dest = labels.setdefault(label, {}).setdefault(mode, [0, 0, 0])
                    labels[label][mode] = [a + b for a, b in zip(dest, counts)]
        rows.append({'record_id': rid, 'candidate_status': status, 'predicted': pred,
                     'reference': gold, 'matches': matches, 'metrics': metrics})
    body = {'schema': 'nlp-lab.extraction-evaluation@1', 'kind': kind,
            'corpus_sha256': corpus.corpus_sha256, 'reference_sha256': reference['result_sha256'],
            'candidate_sha256': candidate['result_sha256'], 'candidate_method': candidate['method'],
            'options': asdict(options),
            'records': rows, 'excluded': excluded,
            'micro': {k: _metrics(*v) for k, v in totals.items()},
            'per_label': {label: {k: _metrics(*v) for k, v in modes.items()}
                          for label, modes in sorted(labels.items())}}
    return {**body, 'result_sha256': _json_digest(body)}


def evaluate_entity_extraction(corpus, reference, candidate, options=ExtractionEvaluationConfig()):
    validate_linguistic_result(candidate, corpus)
    if candidate['method']['capability'] not in (NER_CAPABILITY, DOMAIN_NER_CAPABILITY):
        raise ContractError('Expected entity recognition output')
    return _evaluate(corpus, reference, candidate, options, 'entities', candidate['rows'])


def evaluate_action_extraction(corpus, reference, candidate, options=ExtractionEvaluationConfig(label_mode='span')):
    validate_procedural_artifact(candidate, corpus)
    return _evaluate(corpus, reference, candidate, options, 'actions', candidate['records'])


def validate_extraction_evaluation(report, corpus, reference, candidate, options, *, kind):
    if kind not in ('entities', 'actions'):
        raise ContractError('Unknown extraction kind')
    evaluate = evaluate_entity_extraction if kind == 'entities' else evaluate_action_extraction
    if report != evaluate(corpus, reference, candidate, options):
        raise ContractError('Extraction evaluation differs from source or configuration')
    return report
