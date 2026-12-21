"""NLP-07H: flat action taxonomies and empirical category proposals.

User categories are explicit. Discovered categories are review candidates
derived from observed NLP-07G groups, never automatic semantic equivalences.
"""
from __future__ import annotations

from dataclasses import dataclass

from .action_grouping import GroupingConfig, validate_action_groups
from .contracts import ContractError, _id, _json_digest
from .corpus import TextCorpus
from .procedures import validate_procedural_artifact

TAXONOMY_SCHEMA = 'nlp-lab.action-taxonomy@1'
DISCOVERY_SCHEMA = 'nlp-lab.action-taxonomy-discovery@1'
PROMOTION_SCHEMA = 'nlp-lab.action-taxonomy-promotion@1'


@dataclass(frozen=True)
class TaxonomyCategory:
    category_id: str
    label: str
    canonical_ids: tuple[str, ...]

    def __post_init__(self):
        _id(self.category_id, 'category_id')
        _id(self.label, 'label')
        if not isinstance(self.canonical_ids, tuple) or not self.canonical_ids:
            raise ContractError('Category requires canonical IDs')
        for value in self.canonical_ids:
            _id(value, 'canonical_id')
        if len(set(self.canonical_ids)) != len(self.canonical_ids):
            raise ContractError('Duplicate canonical ID in category')


@dataclass(frozen=True)
class DiscoveryConfig:
    min_terms: int = 2
    min_records_per_term: int = 2
    require_all_pairs: bool = True

    def __post_init__(self):
        if (type(self.min_terms) is not int or self.min_terms < 2
                or type(self.min_records_per_term) is not int or self.min_records_per_term < 1
                or type(self.require_all_pairs) is not bool):
            raise ContractError('Invalid taxonomy discovery settings')


@dataclass(frozen=True)
class TaxonomyApproval:
    candidate_id: str
    category_id: str
    label: str

    def __post_init__(self):
        for name in ('candidate_id', 'category_id', 'label'):
            _id(getattr(self, name), name)


def _seal(body):
    return {**body, 'result_sha256': _json_digest(body)}


def _categories(categories):
    if (not isinstance(categories, tuple)
            or any(not isinstance(c, TaxonomyCategory) for c in categories)
            or len({c.category_id for c in categories}) != len(categories)):
        raise ContractError('Provide a tuple of distinct taxonomy categories')
    return [{'category_id': c.category_id, 'label': c.label,
             'canonical_ids': sorted(c.canonical_ids)}
            for c in sorted(categories, key=lambda c: c.category_id)]


def build_action_taxonomy(corpus: TextCorpus, procedural: dict,
                          categories: tuple[TaxonomyCategory, ...]) -> dict:
    """Apply explicit flat categories, allowing an action in multiple categories."""
    validate_procedural_artifact(procedural, corpus)
    definitions = _categories(categories)
    index = {}
    for category in definitions:
        for canonical in category['canonical_ids']:
            index.setdefault(canonical, []).append(category['category_id'])
    assignments, unassigned, observed = [], [], set()
    for row in procedural['records']:
        for action in row['actions']:
            ref = {'record_id': row['record_id'], 'action_id': action['id'],
                   'canonical_id': action['canonical_id']}
            if action['review_status'] in ('rejected', 'needs_review'):
                unassigned.append({'action': ref, 'reason': 'action_requires_review'})
                continue
            canonical = action['canonical_id']
            if canonical is not None:
                observed.add(canonical)
            labels = index.get(canonical, ())
            if labels:
                assignments.append({'action': ref, 'category_ids': sorted(labels)})
            else:
                unassigned.append({'action': ref, 'reason':
                                   'missing_canonical_id' if canonical is None else 'no_category'})
    return _seal({'schema': TAXONOMY_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'upstream_sha256': procedural['result_sha256'], 'categories': definitions,
                  'assignments': assignments, 'unassigned': unassigned,
                  'unused_canonical_ids': sorted(set(index) - observed)})


def validate_action_taxonomy(result: dict, corpus: TextCorpus, procedural: dict,
                             categories: tuple[TaxonomyCategory, ...]) -> dict:
    if not isinstance(result, dict) or result != build_action_taxonomy(corpus, procedural, categories):
        raise ContractError('Taxonomy does not match source and category definitions')
    return result


def discover_action_taxonomies(corpus: TextCorpus, procedural: dict, groups: dict,
                               grouping_config: GroupingConfig, config: DiscoveryConfig) -> dict:
    """Propose exact sets of canonical IDs supported by observed candidate groups.

    Support is counted in distinct source records per term. Only identical
    member sets across groups are combined. Proposals have no inferred labels.
    """
    if not isinstance(config, DiscoveryConfig):
        raise ContractError('Expected DiscoveryConfig')
    validate_action_groups(groups, corpus, procedural, grouping_config)
    settings = {'min_terms': config.min_terms, 'min_records_per_term': config.min_records_per_term,
                'require_all_pairs': config.require_all_pairs}
    buckets, skipped = {}, []
    for group in groups['groups']:
        members = group['members']
        terms = tuple(sorted({m['canonical_id'] for m in members}))
        if config.require_all_pairs and not group['all_pairs_linked']:
            skipped.append({'group_id': group['group_id'], 'reason': 'indirect_links'})
            continue
        if len(terms) < config.min_terms:
            skipped.append({'group_id': group['group_id'], 'reason': 'too_few_distinct_terms'})
            continue
        bucket = buckets.setdefault(terms, {'group_ids': [], 'records': {t: set() for t in terms}})
        bucket['group_ids'].append(group['group_id'])
        for member in members:
            bucket['records'][member['canonical_id']].add(member['record_id'])
    candidates, insufficient = [], []
    for terms, bucket in sorted(buckets.items()):
        support = {term: sorted(bucket['records'][term]) for term in terms}
        if any(len(records) < config.min_records_per_term for records in support.values()):
            insufficient.append({'canonical_ids': list(terms), 'group_ids': sorted(bucket['group_ids']),
                                 'reason': 'insufficient_record_support'})
            continue
        candidate_id = _json_digest({'schema': DISCOVERY_SCHEMA, 'groups_sha256': groups['result_sha256'],
                                     'settings': settings, 'canonical_ids': list(terms)})
        candidates.append({'candidate_id': candidate_id, 'canonical_ids': list(terms),
                           'label': None, 'group_ids': sorted(bucket['group_ids']),
                           'record_ids_by_term': support})
    return _seal({'schema': DISCOVERY_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'upstream_sha256': procedural['result_sha256'], 'groups_sha256': groups['result_sha256'],
                  'settings': settings, 'candidates': candidates, 'skipped_groups': skipped,
                  'insufficient_support': insufficient})


def validate_taxonomy_discovery(result: dict, corpus: TextCorpus, procedural: dict, groups: dict,
                                grouping_config: GroupingConfig, config: DiscoveryConfig) -> dict:
    expected = discover_action_taxonomies(corpus, procedural, groups, grouping_config, config)
    if not isinstance(result, dict) or result != expected:
        raise ContractError('Taxonomy discovery does not match source groups and settings')
    return result


def promote_taxonomy_candidates(corpus: TextCorpus, procedural: dict, groups: dict,
                                grouping_config: GroupingConfig, config: DiscoveryConfig,
                                discovery: dict, approvals: tuple[TaxonomyApproval, ...]) -> dict:
    """Create a flat taxonomy only for explicitly named and approved proposals."""
    validate_taxonomy_discovery(discovery, corpus, procedural, groups, grouping_config, config)
    if (not isinstance(approvals, tuple) or any(not isinstance(a, TaxonomyApproval) for a in approvals)
            or len({a.candidate_id for a in approvals}) != len(approvals)
            or len({a.category_id for a in approvals}) != len(approvals)):
        raise ContractError('Approvals must have distinct candidate and category IDs')
    candidates = {c['candidate_id']: c for c in discovery['candidates']}
    categories = []
    for approval in approvals:
        if approval.candidate_id not in candidates:
            raise ContractError('Approval refers to an unknown candidate')
        categories.append(TaxonomyCategory(approval.category_id, approval.label,
                          tuple(candidates[approval.candidate_id]['canonical_ids'])))
    taxonomy = build_action_taxonomy(corpus, procedural, tuple(categories))
    return _seal({'schema': PROMOTION_SCHEMA, 'discovery_sha256': discovery['result_sha256'],
                  'approvals': [{'candidate_id': a.candidate_id, 'category_id': a.category_id,
                                 'label': a.label} for a in approvals], 'taxonomy': taxonomy})
