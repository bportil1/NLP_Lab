"""NLP-09C: source-bound segmentation evaluation against reviewed spans."""
from dataclasses import asdict, dataclass, fields

from .contracts import ContractError, _id, _json_digest
from .context_segmentation import ContextSegmentationConfig, segment_irregular_corpus
from .reference_datasets import validate_reference_dataset
from .segmentation import SegmentationConfig, segment_corpus


@dataclass(frozen=True)
class SegmentationEvaluationConfig:
    reference_label: str
    boundary_tolerance: int = 0
    incomplete: str = 'error'

    def __post_init__(self):
        _id(self.reference_label, 'reference span label')
        if (type(self.boundary_tolerance) is not int or self.boundary_tolerance < 0
                or self.incomplete not in ('error', 'exclude')):
            raise ContractError('Invalid segmentation evaluation options')


def _candidate(corpus, config):
    if isinstance(config, SegmentationConfig):
        return segment_corpus(corpus, config)
    if isinstance(config, ContextSegmentationConfig):
        return segment_irregular_corpus(corpus, config)
    raise ContractError('Expected a supported segmentation configuration')


def parse_candidate_config(value):
    """Decode the explicit JSON configuration used by the local shell."""
    if not isinstance(value, dict) or set(value) != {'engine', 'options'} or not isinstance(value['options'], dict):
        raise ContractError('Expected segmentation engine and options')
    if type(value['engine']) is not str:
        raise ContractError('Unknown segmentation engine')
    cls = {'delimiter': SegmentationConfig, 'context': ContextSegmentationConfig}.get(value['engine'])
    if cls is None or set(value['options']) - {f.name for f in fields(cls)}:
        raise ContractError('Unknown segmentation engine or options')
    options = dict(value['options'])
    if cls is ContextSegmentationConfig and 'action_verbs' in options:
        if not isinstance(options['action_verbs'], list):
            raise ContractError('action_verbs must be an array')
        options['action_verbs'] = tuple(options['action_verbs'])
    try:
        return cls(**options)
    except (TypeError, ValueError) as exc:
        raise ContractError(f'Invalid segmentation configuration: {exc}') from exc


def _metrics(tp, predicted, reference):
    return {'true_positive': tp, 'false_positive': predicted - tp, 'false_negative': reference - tp,
            'precision': tp / predicted if predicted else None,
            'recall': tp / reference if reference else None,
            'f1': 2 * tp / (predicted + reference) if predicted + reference else None}


def _boundary_matches(predicted, reference, tolerance):
    """Maximum-cardinality ordered matching, using earliest eligible offsets."""
    i = j = 0
    matches = []
    while i < len(predicted) and j < len(reference):
        p, r = predicted[i], reference[j]
        if p < r - tolerance:
            i += 1
        elif r < p - tolerance:
            j += 1
        else:
            matches.append({'predicted': p, 'reference': r, 'distance': abs(p - r)})
            i += 1
            j += 1
    return matches


def _spans(values, length):
    spans = sorted((v['start'], v['end']) for v in values)
    previous = -1
    for start, end in spans:
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= length
                or start < previous):
            raise ContractError('Segmentation requires nonempty, nonoverlapping source spans')
        previous = end
    return spans


def evaluate_segmentation(corpus, reference, candidate, *, candidate_config,
                          options: SegmentationEvaluationConfig):
    """Compare exact spans and segment-start boundaries in original code points.

    A boundary is the start of each segment after the first. Delimiter spans
    are ignored. Tolerance matching is one-to-one and maximizes match count.
    """
    if not isinstance(options, SegmentationEvaluationConfig):
        raise ContractError('Expected segmentation evaluation options')
    validate_reference_dataset(reference, corpus)
    spec = reference['spec']
    if spec['task'] != 'spans' or options.reference_label not in spec['labels']:
        raise ContractError('Choose a declared reference span label')
    expected = _candidate(corpus, candidate_config)
    if candidate != expected:
        raise ContractError('Candidate segmentation differs from source or configuration')
    records = {r.record_id: r for r in corpus.records}
    predictions = {r['record_id']: r for r in candidate['records']}
    rows, excluded = [], []
    totals = {name: [0, 0, 0] for name in ('exact_spans', 'exact_boundaries', 'tolerant_boundaries')}
    for truth in reference['rows']:
        rid = truth['record_id']
        if truth['status'] != 'annotated':
            if options.incomplete == 'error':
                raise ContractError('Reference contains unresolved or unreviewed records')
            excluded.append({'record_id': rid, 'reason': truth['status']})
            continue
        record = records[rid]
        if record.original_text is None:
            raise ContractError('Annotated reference lacks source text')
        length = len(record.original_text)
        gold = _spans([v for v in truth['value'] if v['label'] == options.reference_label], length)
        pred = _spans([v for v in predictions[rid]['segments'] if v.get('kind', 'segment') == 'segment'], length)
        exact = sorted(set(pred) & set(gold))
        pb, gb = [s for s, _ in pred[1:]], [s for s, _ in gold[1:]]
        exact_matches = _boundary_matches(pb, gb, 0)
        tolerant = _boundary_matches(pb, gb, options.boundary_tolerance)
        counts = {'exact_spans': (len(exact), len(pred), len(gold)),
                  'exact_boundaries': (len(exact_matches), len(pb), len(gb)),
                  'tolerant_boundaries': (len(tolerant), len(pb), len(gb))}
        for name, values in counts.items():
            totals[name] = [a + b for a, b in zip(totals[name], values)]
        rows.append({'record_id': rid, 'text_sha256': record.text_sha256,
                     'predicted_spans': [list(s) for s in pred], 'reference_spans': [list(s) for s in gold],
                     'exact_span_matches': [list(s) for s in exact], 'boundary_matches': tolerant,
                     'metrics': {name: _metrics(*values) for name, values in counts.items()}})
    body = {'schema': 'nlp-lab.segmentation-evaluation@1', 'corpus_sha256': corpus.corpus_sha256,
            'reference_sha256': reference['result_sha256'], 'candidate_sha256': candidate['result_sha256'],
            'candidate_schema': candidate['schema'], 'candidate_config': candidate['config'],
            'options': asdict(options), 'records': rows, 'excluded': excluded,
            'micro': {name: _metrics(*values) for name, values in totals.items()}}
    return {**body, 'result_sha256': _json_digest(body)}


def run_segmentation_evaluation(corpus, reference, candidate_config, options):
    return evaluate_segmentation(corpus, reference, _candidate(corpus, candidate_config),
                                 candidate_config=candidate_config, options=options)


def validate_segmentation_evaluation(result, corpus, reference, candidate_config, options):
    if result != run_segmentation_evaluation(corpus, reference, candidate_config, options):
        raise ContractError('Segmentation evaluation differs from source or configuration')
    return result
