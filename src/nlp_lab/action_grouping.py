"""NLP-07G: candidate action groups from explicit concept features.

Cosine similarity proposes links for review. Connected components can contain
indirect links and never assert semantic equivalence or merge source actions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .contracts import ContractError, _id, _json_digest
from .corpus import TextCorpus
from .procedures import _INTERPRETATION, _ROLES, validate_procedural_artifact

SCHEMA = 'nlp-lab.action-grouping@1'


def _fold(text):
    return ' '.join(text.casefold().split())


def _positive(value, name):
    try:
        number = float(value) if type(value) in (int, float) else float('nan')
    except OverflowError:
        number = float('nan')
    if not math.isfinite(number) or number <= 0:
        raise ContractError(f'{name} must be a finite positive number')
    return number


@dataclass(frozen=True)
class ActionConcepts:
    """Caller-declared concept weights for one canonical action ID."""
    canonical_id: str
    concepts: tuple[tuple[str, float], ...]

    def __post_init__(self):
        _id(self.canonical_id, 'canonical_id')
        if not isinstance(self.concepts, tuple) or not self.concepts:
            raise ContractError('Provide nonempty concept weights')
        seen = set()
        for pair in self.concepts:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ContractError('Concept weights must be pairs')
            name, weight = pair
            _id(name, 'concept ID')
            _positive(weight, 'concept weight')
            if name in seen:
                raise ContractError('Duplicate concept ID')
            seen.add(name)


@dataclass(frozen=True)
class GroupingConfig:
    concepts: tuple[ActionConcepts, ...] = ()
    min_similarity: float = 0.8
    matching_roles: tuple[str, ...] = ('object',)
    matching_facets: tuple[str, ...] = ('polarity', 'activity', 'outcome', 'conditionality')
    identity_fallback: bool = True

    def __post_init__(self):
        if (not isinstance(self.concepts, tuple)
                or any(not isinstance(c, ActionConcepts) for c in self.concepts)
                or len({c.canonical_id for c in self.concepts}) != len(self.concepts)):
            raise ContractError('Concept profiles must have distinct canonical IDs')
        if _positive(self.min_similarity, 'min_similarity') > 1:
            raise ContractError('min_similarity must be at most 1')
        for values, allowed, name in ((self.matching_roles, _ROLES, 'roles'),
                                      (self.matching_facets, _INTERPRETATION, 'facets')):
            if (not isinstance(values, tuple)
                    or any(type(v) is not str or v not in allowed for v in values)
                    or len(set(values)) != len(values)):
                raise ContractError(f'Invalid matching {name}')
        if type(self.identity_fallback) is not bool:
            raise ContractError('identity_fallback must be boolean')


def _unit_vector(features):
    # Scale first to avoid overflow when the caller supplies large weights.
    scale = max(features.values())
    scaled = {k: v / scale for k, v in features.items()}
    norm = math.hypot(*scaled.values())
    return {k: v / norm for k, v in scaled.items()}


def _settings(config):
    return {'concepts': [{'canonical_id': c.canonical_id,
                          'concepts': [[name, float(weight)] for name, weight in c.concepts]}
                         for c in config.concepts],
            'min_similarity': float(config.min_similarity),
            'matching_roles': list(config.matching_roles),
            'matching_facets': list(config.matching_facets),
            'identity_fallback': config.identity_fallback}


def group_action_candidates(corpus: TextCorpus, procedural: dict, config: GroupingConfig) -> dict:
    """Propose similarity links and connected components without modifying actions."""
    if not isinstance(corpus, TextCorpus) or not isinstance(config, GroupingConfig):
        raise ContractError('Expected TextCorpus and GroupingConfig')
    validate_procedural_artifact(procedural, corpus)
    profiles = {c.canonical_id: {('concept', name): float(weight) for name, weight in c.concepts}
                for c in config.concepts}
    settings = _settings(config)
    settings_sha256 = _json_digest(settings)
    eligible = []
    excluded = []
    postings = {}
    for row in procedural['records']:
        for action in row['actions']:
            ref = {'record_id': row['record_id'], 'action_id': action['id'],
                   'canonical_id': action['canonical_id'], 'start': action['start'],
                   'end': action['end']}
            if action['review_status'] in ('rejected', 'needs_review'):
                excluded.append({'action': ref, 'reason': 'action_requires_review'})
                continue
            canonical = action['canonical_id']
            if canonical is None:
                excluded.append({'action': ref, 'reason': 'missing_canonical_id'})
                continue
            features = profiles.get(canonical)
            if features is None:
                if not config.identity_fallback:
                    excluded.append({'action': ref, 'reason': 'missing_concept_profile'})
                    continue
                features = {('identity', canonical): 1.0}
            context = []
            for role in config.matching_roles:
                values = tuple(sorted(_fold(a['text']) for a in action['arguments'] if a['role'] == role))
                if not values:
                    break
                context.append((role, values))
            else:
                facets = tuple((f, action['interpretation'][f]) for f in config.matching_facets)
                bucket = (tuple(context), facets)
                vector = _unit_vector(features)
                i = len(eligible)
                eligible.append((ref, vector, bucket))
                for feature in vector:
                    postings.setdefault((bucket, feature), []).append(i)
                continue
            excluded.append({'action': ref, 'reason': 'missing_required_role'})

    parent = list(range(len(eligible)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = []
    for i, (left, vector, bucket) in enumerate(eligible):
        candidates = set()
        for feature in vector:
            candidates.update(j for j in postings[(bucket, feature)] if j > i)
        for j in sorted(candidates):
            right, other, _ = eligible[j]
            shared = sorted(vector.keys() & other.keys())
            contributions = [vector[k] * other[k] for k in shared]
            score = min(1.0, math.fsum(contributions))
            if math.isclose(score, 1.0, rel_tol=0, abs_tol=1e-12):
                score = 1.0
            if score < config.min_similarity:
                continue
            links.append({'left_action_id': left['action_id'], 'right_action_id': right['action_id'],
                          'similarity': score,
                          'shared_features': [{'kind': k[0], 'id': k[1], 'contribution': v}
                                              for k, v in zip(shared, contributions)]})
            a, b = root(i), root(j)
            if a != b:
                parent[max(a, b)] = min(a, b)

    components = {}
    for i, (ref, _, _) in enumerate(eligible):
        components.setdefault(root(i), []).append(ref)
    link_counts = {}
    index_by_id = {ref['action_id']: i for i, (ref, _, _) in enumerate(eligible)}
    for link in links:
        r = root(index_by_id[link['left_action_id']])
        link_counts[r] = link_counts.get(r, 0) + 1
    groups, singletons = [], []
    for r, members in components.items():
        if len(members) == 1:
            singletons.append(members[0])
            continue
        ids = sorted(m['action_id'] for m in members)
        count = link_counts[r]
        groups.append({'group_id': _json_digest({'schema': SCHEMA, 'settings_sha256': settings_sha256,
                                                'members': ids}),
                       'members': members, 'link_count': count,
                       'all_pairs_linked': count == len(ids) * (len(ids) - 1) // 2})
    result = {'schema': SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
              'upstream_sha256': procedural['result_sha256'], 'settings': settings,
              'settings_sha256': settings_sha256, 'groups': groups, 'links': links,
              'singletons': singletons, 'excluded': excluded}
    result['result_sha256'] = _json_digest(result)
    return result


def validate_action_groups(result: dict, corpus: TextCorpus, procedural: dict,
                           config: GroupingConfig) -> dict:
    """Recompute the projection against its pinned inputs and declared configuration."""
    if not isinstance(result, dict) or result != group_action_candidates(corpus, procedural, config):
        raise ContractError('Action grouping does not match its source and configuration')
    return result
