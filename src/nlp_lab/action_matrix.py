"""NLP-07N: source-bound sparse action presence and frequency matrices.

Counts refer to selected action annotations, not verified executions. Unknown
rows remain null under the default policies. Vocabulary order is explicit or
deterministically derived from usable rows.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .contracts import ContractError, _id, _json_digest
from .corpus import TextCorpus
from .procedures import validate_procedural_artifact

SCHEMA = 'nlp-lab.action-matrix@1'


@dataclass(frozen=True)
class ActionMatrixConfig:
    canonical_ids: tuple[str, ...] | None = None
    measures: tuple[str, ...] = ('presence', 'frequency')
    review_statuses: tuple[str, ...] = ('candidate', 'accepted')
    ambiguous_policy: str = 'null'
    unmapped_policy: str = 'null'

    def __post_init__(self):
        if self.canonical_ids is not None:
            if not isinstance(self.canonical_ids, tuple):
                raise ContractError('canonical_ids must be a tuple or null')
            for value in self.canonical_ids:
                _id(value, 'canonical_id')
            if len(set(self.canonical_ids)) != len(self.canonical_ids):
                raise ContractError('Duplicate canonical IDs')
        for values, allowed in ((self.measures, {'presence', 'frequency'}),
                                (self.review_statuses, {'candidate', 'accepted'})):
            if (not isinstance(values, tuple) or not values
                    or any(type(v) is not str or v not in allowed for v in values)
                    or len(set(values)) != len(values)):
                raise ContractError('Invalid matrix measures or review statuses')
        if self.ambiguous_policy not in ('null', 'include') or self.unmapped_policy not in ('null', 'exclude'):
            raise ContractError('Invalid matrix ambiguity or unmapped policy')


def _settings(config):
    return {'canonical_ids': list(config.canonical_ids) if config.canonical_ids is not None else None,
            'measures': list(config.measures), 'review_statuses': list(config.review_statuses),
            'ambiguous_policy': config.ambiguous_policy, 'unmapped_policy': config.unmapped_policy}


def _feature(canonical, measure):
    return {'feature_id': _json_digest({'schema': 'nlp-lab.action-feature-id@1',
                                       'canonical_id': canonical, 'measure': measure}),
            'canonical_id': canonical, 'measure': measure, 'label': f'{measure}::{canonical}'}


def _count_row(row, config):
    status = row['analysis_status']
    details = {'selected_actions': 0, 'filtered_actions': 0, 'unmapped_actions': 0,
               'outside_vocabulary_actions': 0}
    if status in ('null', 'absent', 'not_processed', 'unsupported', 'failed'):
        return status, None, details
    if status == 'ambiguous' and config.ambiguous_policy == 'null':
        return 'ambiguous', None, details
    counts = Counter()
    selected = set(config.review_statuses)
    for action in row['actions']:
        if action['review_status'] not in selected:
            details['filtered_actions'] += 1
            continue
        details['selected_actions'] += 1
        if action['canonical_id'] is None:
            details['unmapped_actions'] += 1
        else:
            counts[action['canonical_id']] += 1
    if details['unmapped_actions'] and config.unmapped_policy == 'null':
        return 'unmapped', None, details
    partial = status == 'ambiguous' or bool(details['unmapped_actions'])
    return 'partial' if partial else 'observed', counts, details


def build_action_matrix(corpus: TextCorpus, procedural: dict,
                        config: ActionMatrixConfig = ActionMatrixConfig()) -> dict:
    """Build sparse numeric features in canonical-ID then measure order."""
    if not isinstance(config, ActionMatrixConfig):
        raise ContractError('Expected ActionMatrixConfig')
    validate_procedural_artifact(procedural, corpus)
    counted = [_count_row(row, config) for row in procedural['records']]
    if config.canonical_ids is None:
        canonical_ids = sorted({key for _, counts, _ in counted if counts is not None for key in counts})
    else:
        canonical_ids = list(config.canonical_ids)
    selected_ids = set(canonical_ids)
    features = [_feature(canonical, measure) for canonical in canonical_ids for measure in config.measures]
    indices = {(f['canonical_id'], f['measure']): i for i, f in enumerate(features)}
    rows = []
    for source, (status, counts, details) in zip(procedural['records'], counted):
        entries = None
        if counts is not None:
            details['outside_vocabulary_actions'] = sum(n for key, n in counts.items() if key not in selected_ids)
            entries = []
            for canonical, count in counts.items():
                if canonical not in selected_ids:
                    continue
                for measure in config.measures:
                    entries.append([indices[canonical, measure], 1 if measure == 'presence' else count])
            entries.sort(key=lambda pair: pair[0])
        rows.append({'record_id': source['record_id'], 'source_status': source['source_status'],
                     'source_text_sha256': source['source_text_sha256'],
                     'analysis_status': source['analysis_status'], 'status': status,
                     'coverage': details, 'entries': entries})
    settings = _settings(config)
    body = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
            'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
            'upstream_sha256': procedural['result_sha256'], 'settings': settings,
            'settings_sha256': _json_digest(settings), 'canonical_ids': canonical_ids,
            'features': features, 'shape': [len(rows), len(features)], 'rows': rows}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_action_matrix(matrix: dict, corpus: TextCorpus, procedural: dict,
                           config: ActionMatrixConfig = ActionMatrixConfig()) -> dict:
    """Recompute all values, feature identities and coverage against the source."""
    if not isinstance(matrix, dict) or matrix != build_action_matrix(corpus, procedural, config):
        raise ContractError('Action matrix does not match its source and configuration')
    return matrix


def dense_action_rows(matrix: dict, corpus: TextCorpus, procedural: dict,
                      config: ActionMatrixConfig = ActionMatrixConfig(), *, max_cells: int | None = None) -> list:
    """Explicitly materialize rows, preserving null rows. Optional caller budget."""
    validate_action_matrix(matrix, corpus, procedural, config)
    if max_cells is not None and (type(max_cells) is not int or max_cells < 0):
        raise ContractError('max_cells must be nonnegative or null')
    height, width = matrix['shape']
    if max_cells is not None and height * width > max_cells:
        raise ContractError('Dense action matrix exceeds caller budget')
    result = []
    for row in matrix['rows']:
        if row['entries'] is None:
            result.append(None)
        else:
            values = [0] * width
            for index, count in row['entries']:
                values[index] = count
            result.append(values)
    return result
