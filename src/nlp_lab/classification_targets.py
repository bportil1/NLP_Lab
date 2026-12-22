"""NLP-05A: source-bound classification targets and annotation revisions."""
from dataclasses import dataclass, asdict

from .contracts import ContractError, _id, _json_digest
from .corpus import TextCorpus


@dataclass(frozen=True)
class TargetLabel:
    id: str
    name: str
    parents: tuple[str, ...] = ()

    def __post_init__(self):
        _id(self.id, 'label ID')
        _id(self.name, 'label name')
        if not isinstance(self.parents, tuple) or len(set(self.parents)) != len(self.parents):
            raise ContractError('Invalid label parents')
        for parent in self.parents:
            _id(parent, 'parent ID')


@dataclass(frozen=True)
class TargetSpec:
    id: str
    labels: tuple[TargetLabel, ...]
    mode: str = 'single'

    def __post_init__(self):
        _id(self.id, 'target ID')
        if (self.mode not in ('single', 'multi') or not isinstance(self.labels, tuple)
                or not self.labels or any(not isinstance(l, TargetLabel) for l in self.labels)):
            raise ContractError('Invalid target specification')
        by_id = {l.id:l for l in self.labels}
        if len(by_id) != len(self.labels):
            raise ContractError('Duplicate label IDs')
        pending = {l.id:set(l.parents) for l in self.labels}
        if any(parents - by_id.keys() for parents in pending.values()):
            raise ContractError('Unknown parent label')
        while pending:
            roots = {k for k,v in pending.items() if not v}
            if not roots:
                raise ContractError('Label hierarchy contains a cycle')
            pending = {k:v-roots for k,v in pending.items() if k not in roots}


@dataclass(frozen=True)
class TargetDecision:
    record_id: str
    labels: tuple[str, ...] | None
    reviewer: str
    note: str = ''

    def __post_init__(self):
        _id(self.record_id, 'record ID')
        _id(self.reviewer, 'reviewer')
        if self.labels is not None and (not isinstance(self.labels, tuple)
                or any(type(x) is not str for x in self.labels) or len(set(self.labels)) != len(self.labels)):
            raise ContractError('Labels must be distinct IDs or null')
        if type(self.note) is not str:
            raise ContractError('Review note must be text')


def build_target_annotations(corpus, spec, decisions=()):
    """Materialize explicit decisions; absent decisions remain unreviewed."""
    if not isinstance(corpus, TextCorpus) or not isinstance(spec, TargetSpec):
        raise ContractError('Expected corpus and target specification')
    if not isinstance(decisions, tuple) or any(not isinstance(d, TargetDecision) for d in decisions):
        raise ContractError('Expected tuple of target decisions')
    known = {r.record_id for r in corpus.records}
    labels = {l.id for l in spec.labels}
    by_id = {}
    for d in decisions:
        if d.record_id not in known or d.record_id in by_id:
            raise ContractError('Unknown or duplicate record decision')
        if d.labels is not None and (set(d.labels) - labels or (spec.mode == 'single' and len(d.labels) != 1)):
            raise ContractError('Invalid labels for target')
        by_id[d.record_id] = d
    rows = []
    for r in corpus.records:
        d = by_id.get(r.record_id)
        rows.append({'record_id': r.record_id, 'text_sha256': r.text_sha256,
                     'state': 'unreviewed' if d is None else 'unresolved' if d.labels is None else 'labeled',
                     'labels': None if d is None or d.labels is None else list(d.labels),
                     'reviewer': None if d is None else d.reviewer, 'note': None if d is None else d.note})
    body = {'schema': 'nlp-lab.target-annotations@1', 'corpus_sha256': corpus.corpus_sha256,
            'spec': {'id': spec.id, 'mode': spec.mode,
                     'labels': [{'id': l.id, 'name': l.name, 'parents': list(l.parents)} for l in spec.labels]},
            'rows': rows}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_target_annotations(artifact, corpus, spec, decisions=()):
    if artifact != build_target_annotations(corpus, spec, decisions):
        raise ContractError('Target annotations differ from source or decisions')
    return artifact
