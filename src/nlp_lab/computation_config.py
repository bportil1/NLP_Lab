"""Explicit NLP configuration for an optional Computation Lab composition.

Configuration controls native navigation only. It never starts analysis, opens
sources, changes provider permissions or grants external communication.
"""
from dataclasses import dataclass
import json

from .contracts import ContractError, _json_digest
from .workbench_catalog import WORKBENCHES

SCHEMA = 'nlp-lab.computation-config@1'
DEFAULT_ORDER = tuple(w[0] for w in WORKBENCHES)


@dataclass(frozen=True)
class ComputationConfig:
    workbench_order: tuple[str, ...] = DEFAULT_ORDER
    initial_workbench: str = 'corpus'

    def __post_init__(self):
        order = self.workbench_order
        if (not isinstance(order, tuple) or not order
                or any(type(key) is not str or key not in DEFAULT_ORDER for key in order)
                or len(set(order)) != len(order)):
            raise ContractError('Workbench order must contain unique known NLP workbench IDs')
        if self.initial_workbench not in order:
            raise ContractError('Initial workbench must be included in workbench order')

    def to_dict(self):
        return {'schema':SCHEMA, 'workbench_order':list(self.workbench_order),
                'initial_workbench':self.initial_workbench}

    @property
    def sha256(self):
        return _json_digest(self.to_dict())

    def workbenches(self):
        catalog = {w[0]:w for w in WORKBENCHES}
        return tuple(catalog[key] for key in self.workbench_order)


def parse_computation_config(value=None):
    if value is None:
        return ComputationConfig()
    if isinstance(value, ComputationConfig):
        return value
    if not isinstance(value, dict) or set(value) != {'schema','workbench_order','initial_workbench'}:
        raise ContractError('Expected a complete NLP Computation Lab configuration')
    if value['schema'] != SCHEMA or not isinstance(value['workbench_order'], list):
        raise ContractError('Unsupported computation configuration schema or workbench order')
    return ComputationConfig(tuple(value['workbench_order']), value['initial_workbench'])


def parse_config_json(text):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ContractError('Duplicate computation configuration key')
            obj[key] = value
        return obj
    try:
        value = json.loads(text, object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ContractError('Invalid computation configuration JSON') from exc
    if value is None:
        raise ContractError('Configuration JSON must be an object')
    return parse_computation_config(value)


def config_from_composition(composition):
    """Read this module's section; sibling modules retain their own settings."""
    if composition is None:
        return ComputationConfig()
    if not isinstance(composition, dict):
        raise ContractError('computation_lab must be a mapping')
    if 'nlp_lab' not in composition:
        return ComputationConfig()
    if composition['nlp_lab'] is None:
        raise ContractError('nlp_lab configuration cannot be null')
    return parse_computation_config(composition['nlp_lab'])
