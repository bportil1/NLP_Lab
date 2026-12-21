"""NLP-07O: linked, source-bound action parameter and relation tables.

Tables preserve recorded annotations and relation direction. No numeric
conversion, relationship inference or external publication occurs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy

from .contracts import ContractError, TextCellRef, _json_digest
from .corpus import TextCorpus
from .procedures import _ROLES, validate_procedural_artifact

SCHEMA = 'nlp-lab.linked-action-tables@1'
_STATUSES = frozenset({'candidate', 'accepted'})


@dataclass(frozen=True)
class LinkedTableConfig:
    action_statuses: tuple[str, ...] = ('candidate', 'accepted')
    relation_statuses: tuple[str, ...] = ('candidate', 'accepted')
    parameter_roles: tuple[str, ...] = ('parameter', 'quantity', 'unit')

    def __post_init__(self):
        for values, allowed in ((self.action_statuses, _STATUSES), (self.relation_statuses, _STATUSES),
                                (self.parameter_roles, _ROLES)):
            if (not isinstance(values, tuple) or not values
                    or any(type(v) is not str or v not in allowed for v in values)
                    or len(set(values)) != len(values)):
                raise ContractError('Linked table selectors must be distinct supported values')


def build_linked_action_tables(corpus: TextCorpus, procedural: dict,
                               config: LinkedTableConfig = LinkedTableConfig()) -> dict:
    """Project recorded annotations into tables with explicit foreign keys."""
    if not isinstance(config, LinkedTableConfig):
        raise ContractError('Expected LinkedTableConfig')
    validate_procedural_artifact(procedural, corpus)
    tables = {name: [] for name in ('records', 'actions', 'arguments', 'parameters',
                                     'relations', 'excluded_actions', 'excluded_relations')}
    for record, row in zip(corpus.records, procedural['records']):
        ref = record.reference
        tables['records'].append({'record_id': record.record_id, 'source_status': row['source_status'],
            'source_text_sha256': row['source_text_sha256'], 'analysis_status': row['analysis_status'],
            'source_reference': {'kind': 'matrix' if isinstance(ref, TextCellRef) else 'native',
                                 'value': asdict(ref)}})
        included = set()
        for action in row['actions']:
            if action['review_status'] not in config.action_statuses:
                tables['excluded_actions'].append({'record_id': record.record_id, 'action_id': action['id'],
                                                    'reason': 'action_status'})
                continue
            included.add(action['id'])
            tables['actions'].append({'record_id': record.record_id, 'action_id': action['id'],
                **{k: copy.deepcopy(action[k]) for k in ('start', 'end', 'text', 'canonical_id',
                    'evidence_kind', 'review_status', 'interpretation')}})
            for argument in action['arguments']:
                tables['arguments'].append({'record_id': record.record_id, 'action_id': action['id'],
                    'argument_id': argument['id'], **{k: copy.deepcopy(argument[k]) for k in (
                        'role', 'start', 'end', 'text', 'normalized_value', 'unit', 'evidence_kind')}})
                if argument['role'] in config.parameter_roles:
                    tables['parameters'].append({'record_id': record.record_id, 'action_id': action['id'],
                        'argument_id': argument['id'], **{k: argument[k] for k in (
                            'role', 'normalized_value', 'unit')}})
        for relation in row['relations']:
            if relation['review_status'] not in config.relation_statuses:
                reason = 'relation_status'
            elif relation['source_id'] not in included or relation['target_id'] not in included:
                reason = 'excluded_endpoint'
            else:
                tables['relations'].append({'record_id': record.record_id, 'relation_id': relation['id'],
                    'source_action_id': relation['source_id'], 'target_action_id': relation['target_id'],
                    **{k: copy.deepcopy(relation[k]) for k in (
                        'kind', 'evidence_kind', 'review_status', 'evidence')}})
                continue
            tables['excluded_relations'].append({'record_id': record.record_id,
                                                 'relation_id': relation['id'], 'reason': reason})
    settings = {'action_statuses': list(config.action_statuses),
                'relation_statuses': list(config.relation_statuses), 'parameter_roles': list(config.parameter_roles)}
    body = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
            'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
            'upstream_sha256': procedural['result_sha256'], 'settings': settings,
            'tables': tables, 'table_sha256': {name: _json_digest(values) for name, values in tables.items()}}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_linked_action_tables(result: dict, corpus: TextCorpus, procedural: dict,
                                  config: LinkedTableConfig = LinkedTableConfig()) -> dict:
    """Verify every table and link by recomputing the source-bound projection."""
    if not isinstance(result, dict) or result != build_linked_action_tables(corpus, procedural, config):
        raise ContractError('Linked action tables do not match their source and configuration')
    return result
