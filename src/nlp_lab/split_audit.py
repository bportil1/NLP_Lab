"""NLP-09J: source-bound holdout split auditing and guarded model execution."""
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
import random
import unicodedata

from .contracts import ContractError, _id, _json_digest
from .modeling_workbench import validate_modeling_configuration, run_modeling_workbench

PARTS = ('train', 'validation', 'test')


@dataclass(frozen=True)
class SplitPolicy:
    duplicates: str = 'normalized'
    require_groups: bool = False
    temporal: bool = False
    require_complete: bool = False

    def __post_init__(self):
        if (self.duplicates not in ('none', 'exact', 'normalized')
                or any(type(getattr(self, k)) is not bool for k in
                       ('require_groups', 'temporal', 'require_complete'))):
            raise ContractError('Invalid split policy')


def parse_split_policy(value):
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(SplitPolicy)}:
        raise ContractError('Invalid split policy fields')
    return SplitPolicy(**value)


def _text_key(text, mode):
    if text is None or not text.strip() or mode == 'none':
        return None
    if mode == 'normalized':
        text = ' '.join(unicodedata.normalize('NFC', text).casefold().split())
    return sha256(text.encode('utf-8')).hexdigest()


def _timestamp(value):
    if type(value) is not str:
        raise ContractError('Timestamps must be timezone-aware ISO 8601 strings')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError('timezone required')
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ContractError('Timestamps must be timezone-aware ISO 8601 strings') from exc


def _metadata(values, known, name):
    if values is None:
        return {}
    if not isinstance(values, dict) or any(type(k) is not str or k not in known for k in values):
        raise ContractError(f'Invalid {name} record IDs')
    for value in values.values():
        _id(value, name)
        if name == 'timestamp':
            _timestamp(value)
    return dict(values)


def audit_splits(corpus, splits, policy=SplitPolicy(), *, groups=None, timestamps=None):
    """Return violations without modifying or silently reassigning any record."""
    if not isinstance(policy, SplitPolicy) or not isinstance(splits, dict) or set(splits) != set(PARTS):
        raise ContractError('Provide train, validation and test splits')
    records = {r.record_id:r for r in corpus.records}
    groups = _metadata(groups, records, 'group')
    timestamps = _metadata(timestamps, records, 'timestamp')
    assigned, clean = {}, {}
    for part in PARTS:
        ids = splits[part]
        if not isinstance(ids, (list, tuple)) or any(type(r) is not str or r not in records for r in ids):
            raise ContractError(f'Invalid {part} record IDs')
        if len(set(ids)) != len(ids) or set(ids) & assigned.keys():
            raise ContractError('A record cannot appear more than once across splits')
        clean[part] = list(ids)
        assigned.update((rid, part) for rid in ids)
    if not clean['train'] or not clean['test']:
        raise ContractError('Training and test splits must be nonempty')
    violations, warnings = [], []
    unused = sorted(records.keys() - assigned.keys())
    if unused:
        (violations if policy.require_complete else warnings).append({'kind':'unassigned', 'record_ids':unused})
    buckets = defaultdict(list)
    for rid, part in assigned.items():
        record = records[rid]
        if record.original_text is None:
            violations.append({'kind':'missing_text', 'record_ids':[rid]})
        elif not record.original_text.strip():
            warnings.append({'kind':'blank_text', 'record_ids':[rid]})
        if policy.require_groups and rid not in groups:
            violations.append({'kind':'missing_group', 'record_ids':[rid]})
        if rid in groups:
            buckets[('group', groups[rid])].append(rid)
        key = _text_key(record.original_text, policy.duplicates)
        if key is not None:
            buckets[('duplicate_text', key)].append(rid)
    within_train = []
    for (kind, key), ids in sorted(buckets.items()):
        parts = sorted({assigned[r] for r in ids}, key=PARTS.index)
        if len(parts) > 1:
            violations.append({'kind':kind, 'key':key, 'splits':parts, 'record_ids':sorted(ids)})
        if sum(assigned[r] == 'train' for r in ids) > 1:
            within_train.append({'kind':kind, 'key':key,
                                 'record_ids':sorted(r for r in ids if assigned[r] == 'train')})
    if within_train:
        warnings.append({'kind':'related_training_records', 'groups':within_train})
    if policy.temporal:
        missing = sorted(assigned.keys() - timestamps.keys())
        if missing:
            violations.append({'kind':'missing_timestamp', 'record_ids':missing})
        timed = [(part, [_timestamp(timestamps[r]) for r in clean[part] if r in timestamps])
                 for part in PARTS]
        populated = [(part, times) for part,times in timed if times]
        for (a, left), (b, right) in zip(populated, populated[1:]):
            if max(left) >= min(right):
                violations.append({'kind':'temporal_overlap', 'splits':[a,b]})
    warnings.append({'kind':'cv_scope', 'detail':
        'Holdout auditing does not isolate preprocessing or groups within ML_Lab cross-validation.'})
    body = {'schema':'nlp-lab.split-audit@1', 'corpus_sha256':corpus.corpus_sha256,
            'policy':asdict(policy), 'splits':clean, 'groups':groups, 'timestamps':timestamps,
            'counts':{p:len(clean[p]) for p in PARTS}, 'violations':violations,
            'warnings':warnings, 'safe':not violations}
    return {**body, 'result_sha256':_json_digest(body)}


def validate_split_audit(audit, corpus):
    if not isinstance(audit, dict):
        raise ContractError('Expected split audit')
    try:
        expected = audit_splits(corpus, audit['splits'], parse_split_policy(audit['policy']),
                                groups=audit['groups'], timestamps=audit['timestamps'])
    except KeyError as exc:
        raise ContractError('Incomplete split audit') from exc
    if audit != expected:
        raise ContractError('Split audit differs from source or policy')
    return audit


def propose_grouped_splits(corpus, *, train_fraction=0.7, validation_fraction=0.15, seed=42,
                           groups=None, policy=SplitPolicy()):
    """Deterministic group/duplicate-preserving proposal. Temporal splits require explicit ordering."""
    if (not isinstance(policy, SplitPolicy) or policy.temporal or type(seed) is not int
            or type(train_fraction) not in (float, int) or type(validation_fraction) not in (float, int)
            or not 0 < train_fraction < 1 or not 0 <= validation_fraction < 1-train_fraction):
        raise ContractError('Invalid split fractions or temporal proposal policy')
    records = {r.record_id:r for r in corpus.records}
    groups = _metadata(groups, records, 'group')
    parent = {rid:rid for rid in records}
    def root(rid):
        while parent[rid] != rid:
            parent[rid] = parent[parent[rid]]
            rid = parent[rid]
        return rid
    seen = {}
    for rid, record in records.items():
        keys = []
        if rid in groups:
            keys.append(('group', groups[rid]))
        key = _text_key(record.original_text, policy.duplicates)
        if key is not None:
            keys.append(('text', key))
        for key in keys:
            if key in seen:
                parent[root(rid)] = root(seen[key])
            else:
                seen[key] = rid
    components = defaultdict(list)
    for rid in records:
        components[root(rid)].append(rid)
    fractions = {'train':train_fraction, 'validation':validation_fraction,
                 'test':1-train_fraction-validation_fraction}
    active = [p for p in PARTS if fractions[p] > 0]
    units = list(components.values())
    if len(units) < len(active):
        raise ContractError('Too few independent groups for requested splits')
    random.Random(seed).shuffle(units)
    units.sort(key=len, reverse=True)
    result = {p:[] for p in PARTS}
    targets = {p:fractions[p]*len(records) for p in active}
    for i, unit in enumerate(units):
        if i < len(active):
            part = sorted(active, key=lambda p: -fractions[p])[i]
        else:
            # Minimize the change in squared deviation from desired counts.
            part = min(active, key=lambda p: (len(result[p])+len(unit)-targets[p])**2
                       - (len(result[p])-targets[p])**2)
        result[part].extend(unit)
    order = {rid:i for i,rid in enumerate(records)}
    for part in PARTS:
        result[part].sort(key=order.get)
    return audit_splits(corpus, result, policy, groups=groups)


def run_guarded_modeling(corpus, source, config, audit):
    """Run only after a verified holdout audit matching the modeling split."""
    validate_split_audit(audit, corpus)
    if not audit['safe']:
        raise ContractError('Split audit contains violations')
    _, options, _, _, _, _, _, _, _ = validate_modeling_configuration(corpus, source, config)
    if set(options.train_ids) != set(audit['splits']['train']) or set(options.test_ids) != set(audit['splits']['test']):
        raise ContractError('Modeling train/test IDs differ from the audited split')
    result = run_modeling_workbench(corpus, source, config)
    body = {'schema':'nlp-lab.guarded-modeling@1', 'corpus_sha256':corpus.corpus_sha256,
            'split_audit':audit, 'result':result,
            'scope':'Holdout separation only. Internal CV preprocessing and grouping are not fold-isolated.'}
    return {**body, 'result_sha256':_json_digest(body)}


def run_audited_folds(corpus, config, holdout_audit, folds):
    """Evaluate explicit outer folds inside the audited training set only.

    Each fold fits its own text vectorizer. A single parameter combination
    prevents selection against ungrouped or non-temporal internal CV folds.
    """
    from dataclasses import replace
    from itertools import product
    from .classification_targets import build_target_annotations
    from .model_evaluation import _owner_metrics
    from .text_classification import classify_text

    validate_split_audit(holdout_audit, corpus)
    if not holdout_audit['safe']:
        raise ContractError('Holdout audit contains violations')
    task, options, text, predictors, _, _, spec, decisions, _ = validate_modeling_configuration(corpus, None, config)
    if task != 'classification' or predictors is not None or spec.mode != 'single':
        raise ContractError('Audited folds require text-only single-label classification')
    if (set(options.train_ids) != set(holdout_audit['splits']['train'])
            or set(options.test_ids) != set(holdout_audit['splits']['test'])):
        raise ContractError('Modeling split differs from holdout audit')
    grid = config['parameter_grid']
    grids = [grid] if isinstance(grid, dict) else grid
    combinations = sum(_grid_size(g) for g in grids)
    if combinations != 1:
        raise ContractError('Audited folds require one fixed parameter combination')
    if not isinstance(folds, list) or len(folds) < 2:
        raise ContractError('Provide at least two explicit outer folds')
    policy = parse_split_policy(holdout_audit['policy'])
    training = set(options.train_ids)
    seen_validation, audits = set(), []
    for fold in folds:
        if not isinstance(fold, dict) or set(fold) != {'train', 'validation'}:
            raise ContractError('Each fold requires train and validation IDs')
        a, b = fold['train'], fold['validation']
        if (not isinstance(a, list) or not isinstance(b, list)
                or any(type(r) is not str for r in a+b) or (set(a) | set(b)) - training
                or set(b) & seen_validation):
            raise ContractError('Fold IDs must be within training and validation folds must be disjoint')
        seen_validation.update(b)
        audit = audit_splits(corpus, {'train':a, 'validation':[], 'test':b},
            SplitPolicy(duplicates=policy.duplicates, require_groups=policy.require_groups,
                        temporal=policy.temporal, require_complete=False),
            groups=holdout_audit['groups'], timestamps=holdout_audit['timestamps'])
        if not audit['safe']:
            raise ContractError('An outer fold violates the split policy')
        audits.append(audit)
    truth = {d.record_id:d.labels[0] for d in decisions if d.labels is not None}
    annotations = build_target_annotations(corpus, spec, decisions)
    results, actual, predicted = [], [], []
    for audit in audits:
        fold_options = replace(options, train_ids=tuple(audit['splits']['train']),
                               test_ids=tuple(audit['splits']['test']))
        result = classify_text(corpus, annotations, spec, decisions, fold_options,
                               parameter_grid=grid, text_config=text)
        rows = result['classification']['test_predictions']
        actual.extend(truth[r['record_id']] for r in rows)
        predicted.extend(r['label'] for r in rows)
        results.append({'audit':audit, 'result':result})
    body = {'schema':'nlp-lab.audited-folds@1', 'corpus_sha256':corpus.corpus_sha256,
            'holdout_audit_sha256':holdout_audit['result_sha256'], 'folds':results,
            'metrics':_owner_metrics('single', actual, predicted, {l.id for l in spec.labels}),
            'unvalidated_training_ids':sorted(training - seen_validation),
            'scope':'Outer folds are isolated. ML_Lab internal CV is ungrouped and uses full outer-training vectors.'}
    return {**body, 'result_sha256':_json_digest(body)}


def _grid_size(grid):
    from math import prod
    if not isinstance(grid, dict) or any(not isinstance(v, list) or not v for v in grid.values()):
        raise ContractError('Invalid parameter grid')
    return prod(len(v) for v in grid.values())
