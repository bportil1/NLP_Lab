"""NLP-09B: revisioned, source-bound reference annotations.

An append-only review history distinguishes missing reviews, explicit empty
annotations and unresolved decisions. Agreement is exact after normalization.
"""
from dataclasses import asdict, dataclass
from math import isfinite
import json

from .contracts import ContractError, _id, _ids, _json, _json_digest
from .corpus import TextCorpus

SCHEMA = 'nlp-lab.reference-dataset@1'


@dataclass(frozen=True)
class ReferenceSpec:
    dataset_id: str
    task: str
    labels: tuple[str, ...] = ()
    minimum_reviewers: int = 2
    allow_overlap: bool = False

    def __post_init__(self):
        _id(self.dataset_id, 'dataset ID')
        if self.task not in ('spans', 'single_label', 'multi_label', 'numeric'):
            raise ContractError('Unsupported reference task')
        if (not isinstance(self.labels, tuple)
                or any(type(v) is not str or not v.strip() or '\x00' in v for v in self.labels)
                or len(set(self.labels)) != len(self.labels)):
            raise ContractError('Reference labels must be distinct nonempty strings')
        if (self.task == 'numeric') != (not self.labels):
            raise ContractError('Numeric tasks have no labels; other tasks require labels')
        if type(self.minimum_reviewers) is not int or self.minimum_reviewers < 1:
            raise ContractError('Minimum reviewers must be a positive integer')
        if type(self.allow_overlap) is not bool or (self.allow_overlap and self.task != 'spans'):
            raise ContractError('Overlap applies only to span annotations')


def _spec_dict(spec):
    return {**asdict(spec), 'labels': list(spec.labels)}


def parse_reference_spec(value):
    if not isinstance(value, dict) or set(value) != {
            'dataset_id', 'task', 'labels', 'minimum_reviewers', 'allow_overlap'}:
        raise ContractError('Invalid reference specification')
    return ReferenceSpec(value['dataset_id'], value['task'], _ids(value['labels'], 'labels', allow_empty=True),
                         value['minimum_reviewers'], value['allow_overlap'])


def _value(record, spec, state, value):
    if state == 'unresolved':
        if value is not None:
            raise ContractError('Unresolved annotations must have null value')
        return None
    if state != 'annotated' or record.original_text is None:
        raise ContractError('Only observed text can be annotated')
    if spec.task == 'numeric':
        if type(value) not in (int, float):
            raise ContractError('Numeric annotation must be finite')
        try:
            if not isfinite(value):
                raise ContractError('Numeric annotation must be finite')
        except OverflowError as exc:
            raise ContractError('Numeric annotation must be finite') from exc
        return value
    if spec.task == 'single_label':
        if type(value) is not str or value not in spec.labels:
            raise ContractError('Unknown reference label')
        return value
    if spec.task == 'multi_label':
        if (not isinstance(value, list) or any(type(v) is not str or v not in spec.labels for v in value)
                or len(set(value)) != len(value)):
            raise ContractError('Invalid multilabel annotation')
        return sorted(value)
    if not isinstance(value, list):
        raise ContractError('Span annotations must be an array')
    spans = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {'start', 'end', 'label'}:
            raise ContractError('Each span requires start, end and label')
        start, end, label = item['start'], item['end'], item['label']
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(record.original_text)
                or type(label) is not str or label not in spec.labels):
            raise ContractError('Invalid source span or label')
        spans.append({'start': start, 'end': end, 'label': label})
    spans.sort(key=lambda s: (s['start'], s['end'], s['label']))
    for i, span in enumerate(spans):
        if i and (span == spans[i-1] or (not spec.allow_overlap and span['start'] < spans[i-1]['end'])):
            raise ContractError('Duplicate or overlapping reference spans')
    return spans


def _header(corpus, spec, record_ids):
    if not isinstance(corpus, TextCorpus) or not isinstance(spec, ReferenceSpec):
        raise ContractError('Expected corpus and reference specification')
    ids = _ids(record_ids, 'reference record IDs')
    records = {r.record_id: r for r in corpus.records}
    if set(ids) - records.keys():
        raise ContractError('Reference selection contains unknown records')
    return {'schema': SCHEMA, 'spec': _spec_dict(spec), 'corpus_id': corpus.corpus_id,
            'corpus_sha256': corpus.corpus_sha256,
            'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
            'records': [{'record_id': rid, 'text_sha256': records[rid].text_sha256,
                         'source_status': records[rid].status.value} for rid in ids]}, records


def _project(corpus, spec, record_ids, entries):
    header, records = _header(corpus, spec, record_ids)
    selected = {r['record_id'] for r in header['records']}
    if not isinstance(entries, list):
        raise ContractError('Reference events must be an array')
    events, latest, adjudications, previous = [], {}, {}, None
    fields = {'record_id', 'reviewer', 'role', 'state', 'value', 'note', 'supersedes', 'evidence_event_ids'}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != fields:
            raise ContractError('Invalid reference event fields')
        rid, reviewer, role = entry['record_id'], entry['reviewer'], entry['role']
        if type(rid) is not str or rid not in selected:
            raise ContractError('Event references an unselected record')
        _id(reviewer, 'reviewer')
        if type(entry['note']) is not str or role not in ('annotator', 'adjudicator'):
            raise ContractError('Invalid reviewer role or note')
        evidence = _ids(entry['evidence_event_ids'], 'evidence event IDs', allow_empty=True)
        votes = latest.setdefault(rid, {})
        expected = votes.get(reviewer) if role == 'annotator' else adjudications.get(rid)
        expected_id = expected['event_id'] if expected else None
        if entry['supersedes'] != expected_id:
            raise ContractError('Event must explicitly supersede the current reviewer decision')
        if role == 'annotator' and evidence:
            raise ContractError('Annotator events cannot cite adjudication evidence')
        if role == 'adjudicator':
            current_ids = sorted(v['event_id'] for v in votes.values())
            if len(votes) < spec.minimum_reviewers or sorted(evidence) != current_ids:
                raise ContractError('Adjudication must cite all current reviewer events')
        value = _value(records[rid], spec, entry['state'], entry['value'])
        payload = {**entry, 'value': value, 'evidence_event_ids': sorted(evidence),
                   'sequence': len(events), 'previous_event_id': previous}
        event = {**payload, 'event_id': _json_digest(payload)}
        events.append(event)
        previous = event['event_id']
        if role == 'annotator':
            votes[reviewer] = event
        else:
            adjudications[rid] = event
    rows = []
    for rid in record_ids:
        votes = latest.get(rid, {})
        evidence_ids = sorted(v['event_id'] for v in votes.values())
        adjudication = adjudications.get(rid)
        current = (adjudication if adjudication and adjudication['evidence_event_ids'] == evidence_ids else None)
        if current:
            status, value = current['state'], current['value']
            resolution = current['event_id']
        elif not votes:
            status, value, resolution = 'unreviewed', None, None
        elif len(votes) < spec.minimum_reviewers:
            status, value, resolution = 'pending', None, None
        elif any(v['state'] == 'unresolved' for v in votes.values()):
            status, value, resolution = 'unresolved', None, None
        elif len({_json(v['value']) for v in votes.values()}) != 1:
            status, value, resolution = 'disagreement', None, None
        else:
            status, value, resolution = 'annotated', next(iter(votes.values()))['value'], 'agreement'
        rows.append({'record_id': rid, 'status': status, 'value': value,
                     'reviewer_event_ids': evidence_ids, 'resolution': resolution})
    body = {**header, 'events': events, 'rows': rows}
    return {**body, 'result_sha256': _json_digest(body)}


def create_reference_dataset(corpus, spec, record_ids):
    ids = _ids(record_ids, 'reference record IDs')
    return _project(corpus, spec, ids, [])


def validate_reference_dataset(dataset, corpus):
    fields = {'schema', 'spec', 'corpus_id', 'corpus_sha256', 'selection_sha256',
              'records', 'events', 'rows', 'result_sha256'}
    if not isinstance(dataset, dict) or set(dataset) != fields or dataset['schema'] != SCHEMA:
        raise ContractError('Invalid reference dataset envelope')
    if dataset['result_sha256'] != _json_digest({k:v for k,v in dataset.items() if k != 'result_sha256'}):
        raise ContractError('Reference dataset checksum mismatch')
    try:
        ids = _ids([r['record_id'] for r in dataset['records']], 'reference record IDs')
        spec = parse_reference_spec(dataset['spec'])
        entries = [{k:v for k,v in event.items() if k not in ('sequence', 'previous_event_id', 'event_id')}
                   for event in dataset['events']]
        expected = _project(corpus, spec, ids, entries)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ContractError('Malformed reference dataset') from exc
    if dataset != expected:
        raise ContractError('Reference dataset differs from source or review history')
    return dataset


def append_reference_event(dataset, corpus, *, record_id, reviewer, role, state, value=None,
                           note='', supersedes=None, evidence_event_ids=()):
    """Append one decision. Caller supplies the prior decision and evidence IDs."""
    validate_reference_dataset(dataset, corpus)
    spec = parse_reference_spec(dataset['spec'])
    entries = [{k:v for k,v in event.items() if k not in ('sequence', 'previous_event_id', 'event_id')}
               for event in dataset['events']]
    if not isinstance(evidence_event_ids, tuple):
        raise ContractError('Evidence event IDs must be a tuple')
    entries.append({'record_id': record_id, 'reviewer': reviewer, 'role': role, 'state': state,
                    'value': json.loads(_json(value)), 'note': note, 'supersedes': supersedes,
                    'evidence_event_ids': list(evidence_event_ids)})
    return _project(corpus, spec, tuple(r['record_id'] for r in dataset['records']), entries)


def reference_projection(dataset, corpus, *, require_complete=False):
    """Return resolved reference values, retaining status for every selected record."""
    if type(require_complete) is not bool:
        raise ContractError('require_complete must be boolean')
    validate_reference_dataset(dataset, corpus)
    if require_complete and any(r['status'] != 'annotated' for r in dataset['rows']):
        raise ContractError('Reference dataset contains unresolved or unreviewed records')
    body = {'schema': 'nlp-lab.reference-projection@1', 'dataset_sha256': dataset['result_sha256'],
            'corpus_sha256': corpus.corpus_sha256, 'spec': dataset['spec'], 'rows': dataset['rows']}
    return json.loads(_json({**body, 'result_sha256': _json_digest(body)}))


def reference_record_details(dataset, corpus, record_id):
    """Inspect source text and current review IDs for an explicit next decision."""
    validate_reference_dataset(dataset, corpus)
    row = next((r for r in dataset['rows'] if r['record_id'] == record_id), None)
    if row is None:
        raise ContractError('Record is outside the reference dataset')
    record = next(r for r in corpus.records if r.record_id == record_id)
    events = [e for e in dataset['events'] if e['record_id'] == record_id]
    votes, adjudication = {}, None
    for event in events:
        if event['role'] == 'annotator':
            votes[event['reviewer']] = event['event_id']
        else:
            adjudication = event['event_id']
    return {'record_id': record_id, 'original_text': record.original_text, 'row': row,
            'events': events, 'current_annotator_events': votes, 'latest_adjudication': adjudication}
