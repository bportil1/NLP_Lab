"""NLP-04D: source-bound candidate phrase and syntactic containment trees.

Conservative English heuristics project NLP-04C dependency tokens into S, NP,
PP and VP *candidates*. These are not trained constituency parses. The graph
contains original token dependency edges plus explicit ``member_of`` edges
from child phrases/tokens to their immediate containing phrase. Original text
is never rewritten, network providers are never discovered or invoked.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from .contracts import ContractError, EvidenceKind, ProviderDescriptor, _json_digest
from .corpus import TextCorpus
from .dependency_parsing import (BASIC_DEPENDENCIES, LocalRuleDependencyParser)
from .linguistic_providers import (LinguisticProvider, REQUEST_SCHEMA, RESPONSE_SCHEMA,
                                   analyze_linguistic_corpus, validate_linguistic_result)
from .pos_tagging import UPOS_TAGS

PHRASE_CAPABILITY = 'nlp-lab.phrase-extract@1'
PHRASE_LABELS = frozenset({'S', 'NP', 'VP', 'PP'})
_NOMINAL = frozenset({'NOUN', 'PROPN', 'PRON'})
_NP_COMPONENTS = frozenset({'DET', 'ADJ', 'NUM', 'NOUN', 'PROPN', 'PRON'})
# The same-span ordering makes S the root even for a one-token sentence.
_PRIORITY = {'S': 0, 'VP': 1, 'PP': 2, 'NP': 3}


def _phrase_order(phrase: dict) -> tuple:
    return (phrase['start'], -phrase['end'], _PRIORITY[phrase['label']], phrase['id'])


def _candidate_phrases(tokens: list[dict], token_edges: list[dict],
                       text: str, sentence_index: int) -> list[dict]:
    """Linear phrase candidate generation; every span references source text."""
    if not tokens:
        return []
    phrases: list[dict] = []

    def add(label: str, first: int, last: int, head: int, rule: str) -> None:
        if first >= last:
            return
        start, end = tokens[first]['start'], tokens[last - 1]['end']
        phrases.append({
            'id': f'phrase-{sentence_index}-{label}-{start}-{end}',
            'start': start, 'end': end, 'text': text[start:end], 'label': label,
            'attributes': {
                'kind': 'phrase', 'sentence_index': sentence_index,
                'head_token_id': tokens[head]['id'], 'rule': rule,
                'interpretation': 'heuristic_not_validated',
            },
        })

    # The sentence root is defined by the validated dependency-root proposal.
    roots = [edge['source_id'] for edge in token_edges if edge['label'] == 'root']
    if len(roots) != 1:
        raise ContractError('Phrase extraction requires one dependency root per sentence')
    root_id = roots[0]
    root = next((i for i, t in enumerate(tokens) if t['id'] == root_id), None)
    if root is None:
        raise ContractError('Dependency root does not belong to its sentence')
    add('S', 0, len(tokens), root, 'source_token_sentence')

    # Noun phrases are simple contiguous UPOS-compatible runs. Unknown (X)
    # words do not get silently promoted to nominal heads.
    noun_runs: list[tuple[int, int, int]] = []
    cursor = 0
    while cursor < len(tokens):
        if tokens[cursor]['label'] not in _NP_COMPONENTS:
            cursor += 1
            continue
        first = cursor
        head = None
        while cursor < len(tokens) and tokens[cursor]['label'] in _NP_COMPONENTS:
            if tokens[cursor]['label'] in _NOMINAL:
                head = cursor
            cursor += 1
        if head is not None:
            noun_runs.append((first, cursor, head))
            add('NP', first, cursor, head, 'contiguous_nominal_upos')

    # PP candidate comprises ADP + an immediately following NP. Its NP remains
    # a child; it is not fused into a new untraceable token.
    for first, last, head in noun_runs:
        if first > 0 and tokens[first - 1]['label'] == 'ADP':
            add('PP', first - 1, last, head, 'adposition_plus_np')

    # Precompute next clause boundary in one backward pass. Avoid quadratic
    # per-verb scanning for long multi-action procedures.
    next_boundary = len(tokens)
    boundaries = [len(tokens)] * len(tokens)
    for i in range(len(tokens) - 1, -1, -1):
        token = tokens[i]
        boundaries[i] = next_boundary
        if token['label'] == 'VERB' or (token['label'] == 'PUNCT' and token['text'] in ';.!?:'):
            next_boundary = i
    for i, token in enumerate(tokens):
        if token['label'] != 'VERB':
            continue
        stop = boundaries[i]
        # Exclude a clause connector immediately preceding the next verb.
        if stop > i + 1 and tokens[stop - 1]['label'] == 'CCONJ':
            stop -= 1
        add('VP', i, max(stop, i + 1), i, 'verb_to_next_clause_boundary')

    # Candidate spans form a laminar hierarchy. Any crossing is a structural
    # error, not permission to invent nesting for an ambiguous grammar.
    phrases.sort(key=_phrase_order)
    stack: list[dict] = []
    for phrase in phrases:
        while stack and phrase['start'] >= stack[-1]['end']:
            stack.pop()
        if stack and phrase['end'] > stack[-1]['end']:
            raise ContractError('Crossing phrase candidates require manual review')
        if stack and phrase['start'] == stack[-1]['start'] and phrase['end'] == stack[-1]['end']:
            if _PRIORITY[phrase['label']] <= _PRIORITY[stack[-1]['label']]:
                raise ContractError('Invalid equal-span phrase hierarchy')
        stack.append(phrase)
    return phrases


def _phrase_graph(text: str, tokens: list[dict], dependencies: list[dict]) -> tuple[list[dict], list[dict]]:
    by_sentence: dict[int, list[dict]] = defaultdict(list)
    for token in tokens:
        by_sentence[token['attributes']['sentence_index']].append(token)
    token_to_sentence = {t['id']: t['attributes']['sentence_index'] for t in tokens}
    edges_by_sentence: dict[int, list[dict]] = defaultdict(list)
    for edge in dependencies:
        edges_by_sentence[token_to_sentence[edge['source_id']]].append(edge)

    phrases: list[dict] = []
    memberships: list[dict] = []
    for si, sentence_tokens in sorted(by_sentence.items()):
        members = _candidate_phrases(sentence_tokens, edges_by_sentence[si], text, si)
        phrases.extend(members)
        stack: list[dict] = []
        for phrase in members:
            while stack and phrase['start'] >= stack[-1]['end']:
                stack.pop()
            if stack:
                memberships.append({'source_id': phrase['id'], 'target_id': stack[-1]['id'],
                                    'label': 'member_of'})
            stack.append(phrase)

        # Assign each token to exactly its smallest surrounding phrase.
        stack = []
        phrase_cursor = 0
        for token in sentence_tokens:
            while phrase_cursor < len(members) and members[phrase_cursor]['start'] <= token['start']:
                candidate = members[phrase_cursor]
                while stack and candidate['start'] >= stack[-1]['end']:
                    stack.pop()
                stack.append(candidate)
                phrase_cursor += 1
            while stack and token['start'] >= stack[-1]['end']:
                stack.pop()
            if not stack or token['end'] > stack[-1]['end']:
                raise ContractError('Token has no enclosing phrase')
            memberships.append({'source_id': token['id'], 'target_id': stack[-1]['id'],
                                'label': 'member_of'})
    # Preserve the independent dependency edges; both graph types are read-only.
    return tokens + phrases, dependencies + memberships


class LocalRulePhraseExtractor:
    """Explicit offline phrase provider built on the pinned NLP-04C parser."""

    def __init__(self, *, lexicon: Mapping[str, str] | None = None,
                 action_verbs: Iterable[str] | None = None):
        self._dependency = LocalRuleDependencyParser(lexicon=lexicon, action_verbs=action_verbs)

    def describe(self) -> ProviderDescriptor:
        digest = _json_digest({
            'schema': 'nlp-lab.local-rule-phrases@1',
            'dependency_model_sha256': self._dependency.describe().model_sha256,
            'labels': sorted(PHRASE_LABELS), 'rules': 'upostag-contiguous-phrase@1',
            'graph': 'token-dependencies-and-child-to-parent-membership@1',
            'language': 'en',
        })
        return ProviderDescriptor(
            'nlp-lab.local-rule-phrases.en', '1', (PHRASE_CAPABILITY,),
            EvidenceKind.DETERMINISTIC, execution='local',
            model_id='nlp-lab.en-rule-phrases', model_revision='1', model_sha256=digest,
        )

    def analyze(self, request: dict[str, Any]) -> dict[str, Any]:
        if (not isinstance(request, dict) or request.get('schema') != REQUEST_SCHEMA
                or request.get('capability') != PHRASE_CAPABILITY
                or request.get('request_sha256') != _json_digest({
                    k: v for k, v in request.items() if k != 'request_sha256'})):
            raise ContractError('Expected an intact NLP-04A phrase request')
        settings = request.get('settings')
        allowed = {'language', 'sentence_newlines', 'include_punctuation'}
        if not isinstance(settings, dict) or set(settings) - allowed:
            raise ContractError('Unknown phrase extractor settings')
        language = settings.get('language', 'en')
        newline = settings.get('sentence_newlines', False)
        punctuation = settings.get('include_punctuation', True)
        if type(newline) is not bool or type(punctuation) is not bool or type(language) is not str:
            raise ContractError('Invalid phrase extractor settings')
        records = request.get('records')
        if not isinstance(records, list):
            raise ContractError('Phrase request records must be a list')
        output = []
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get('text'), str):
                raise ContractError('Phrase request contains invalid observed text')
            if language != 'en':
                row = {'record_id': record['record_id'], 'text_sha256': record['text_sha256'],
                       'status': 'unsupported', 'annotations': [], 'relations': [],
                       'details': 'Only explicit language=en is supported'}
            else:
                tokens, dependencies = self._dependency._parse(record['text'], newline, punctuation)
                annotations, relations = _phrase_graph(record['text'], tokens, dependencies)
                row = {'record_id': record['record_id'], 'text_sha256': record['text_sha256'],
                       'status': 'ok' if annotations else 'no_match',
                       'annotations': annotations, 'relations': relations}
            output.append(row)
        return {'schema': RESPONSE_SCHEMA, 'request_sha256': request['request_sha256'],
                'records': output}


def extract_phrase_corpus(corpus: TextCorpus, provider: LinguisticProvider, *,
                          settings=None) -> dict:
    """Produce an immutable-source, model-pinned candidate phrase graph."""
    result = analyze_linguistic_corpus(corpus, provider, capability=PHRASE_CAPABILITY,
                                       settings=settings)
    return validate_phrase_result(result, corpus, expected_provider=provider.describe())


def validate_phrase_result(artifact: dict, corpus: TextCorpus, *,
                           expected_provider: ProviderDescriptor | None = None) -> dict:
    """Validate a source-bound, laminar phrase hierarchy and dependency edges.

    Structural validity alone does not establish linguistic accuracy.
    """
    validate_linguistic_result(artifact, corpus, expected_provider=expected_provider,
                               expected_capability=PHRASE_CAPABILITY)
    for row in artifact['rows']:
        if row['annotations'] is None:
            continue
        annotations = row['annotations']
        if row['analysis_status'] != 'ok':
            if annotations or row['relations']:
                raise ContractError('Unsuccessful phrase result contains annotations')
            continue
        if not annotations:
            raise ContractError('Successful phrase result requires annotations')
        tokens: dict[str, dict] = {}
        phrases: dict[str, dict] = {}
        sentence_tokens: dict[int, list[dict]] = defaultdict(list)
        sentence_phrases: dict[int, list[dict]] = defaultdict(list)
        for item in annotations:
            attributes = item.get('attributes')
            if not isinstance(attributes, dict) or type(attributes.get('sentence_index')) is not int:
                raise ContractError('Phrase annotations need integer sentence indexes')
            si = attributes['sentence_index']
            if si < 0:
                raise ContractError('Negative sentence index')
            kind = attributes.get('kind')
            if kind == 'phrase':
                if item['label'] not in PHRASE_LABELS or not isinstance(attributes.get('head_token_id'), str):
                    raise ContractError('Invalid phrase label or head identity')
                phrases[item['id']] = item
                sentence_phrases[si].append(item)
            elif item['label'] in UPOS_TAGS and kind in (None, 'token'):
                tokens[item['id']] = item
                sentence_tokens[si].append(item)
            else:
                raise ContractError('Unknown phrase annotation type')
        if not tokens or not phrases or set(sentence_tokens) != set(sentence_phrases):
            raise ContractError('Each phrase sentence requires source-aligned tokens')
        if set(sentence_tokens) != set(range(len(sentence_tokens))):
            raise ContractError('Sentence indices must be consecutive starting at zero')
        last_sentence_end = -1
        for si, group in sorted(sentence_tokens.items()):
            group.sort(key=lambda t: (t['start'], t['end']))
            if group[0]['start'] < last_sentence_end:
                raise ContractError('Phrase sentences overlap or are out of source order')
            last_sentence_end = group[-1]['end']
            if any(a['end'] > b['start'] for a, b in zip(group, group[1:])):
                raise ContractError('Phrase tokens overlap')
            sentence = sentence_phrases[si]
            sentence.sort(key=_phrase_order)
            roots = [ph for ph in sentence if ph['label'] == 'S']
            if len(roots) != 1:
                raise ContractError('Each sentence must have exactly one S root')
            if (roots[0]['start'] != group[0]['start'] or roots[0]['end'] != group[-1]['end']):
                raise ContractError('Sentence phrase does not cover its tokens')
            boundaries_start = {token['start'] for token in group}
            boundaries_end = {token['end'] for token in group}
            for ph in sentence:
                if ph['start'] not in boundaries_start or ph['end'] not in boundaries_end:
                    raise ContractError('Phrase boundaries must align to source tokens')
                head = tokens.get(ph['attributes']['head_token_id'])
                if (head is None or head['attributes']['sentence_index'] != si
                        or not ph['start'] <= head['start'] < head['end'] <= ph['end']):
                    raise ContractError('Phrase head is not a contained token')
            stack = []
            for ph in sentence:
                while stack and ph['start'] >= stack[-1]['end']:
                    stack.pop()
                if stack and ph['end'] > stack[-1]['end']:
                    raise ContractError('Crossing phrase spans')
                if stack and ph['start'] == stack[-1]['start'] and ph['end'] == stack[-1]['end']:
                    if _PRIORITY[ph['label']] <= _PRIORITY[stack[-1]['label']]:
                        raise ContractError('Ambiguous equal-span phrase nesting')
                stack.append(ph)

        # Calculate the canonical nearest phrase parent for every phrase and
        # token, then match it against the supplied child->parent graph. This
        # detects orphan/cyclic/incorrect containment even with a valid hash.
        expected_membership: dict[str, str] = {}
        for si, group in sentence_tokens.items():
            sentence = sentence_phrases[si]
            stack = []
            for ph in sentence:
                while stack and ph['start'] >= stack[-1]['end']:
                    stack.pop()
                if stack:
                    expected_membership[ph['id']] = stack[-1]['id']
                elif ph['label'] != 'S':
                    raise ContractError('Non-sentence phrase is orphaned')
                stack.append(ph)
            stack = []
            cursor = 0
            for token in group:
                while cursor < len(sentence) and sentence[cursor]['start'] <= token['start']:
                    ph = sentence[cursor]
                    while stack and ph['start'] >= stack[-1]['end']:
                        stack.pop()
                    stack.append(ph)
                    cursor += 1
                while stack and token['start'] >= stack[-1]['end']:
                    stack.pop()
                if not stack or token['end'] > stack[-1]['end']:
                    raise ContractError('Token has no containing phrase')
                expected_membership[token['id']] = stack[-1]['id']

        actual_membership: dict[str, str] = {}
        dependency_heads: dict[str, str | None] = {}
        dependency_roots: dict[int, int] = defaultdict(int)
        for edge in row['relations']:
            source, target, label = edge['source_id'], edge['target_id'], edge['label']
            if label == 'member_of':
                if source in actual_membership or source not in expected_membership or target not in phrases:
                    raise ContractError('Duplicate, unknown or malformed phrase membership')
                actual_membership[source] = target
            elif label in BASIC_DEPENDENCIES:
                if source not in tokens or source in dependency_heads:
                    raise ContractError('Duplicate or unknown dependency token')
                source_si = tokens[source]['attributes']['sentence_index']
                if label == 'root':
                    if target is not None:
                        raise ContractError('Root dependency cannot have a head')
                    dependency_roots[source_si] += 1
                elif (target not in tokens or
                      tokens[target]['attributes']['sentence_index'] != source_si):
                    raise ContractError('Dependency head is outside the sentence')
                dependency_heads[source] = target
            else:
                raise ContractError('Unexpected phrase graph relation type')
        if actual_membership != expected_membership:
            raise ContractError('Phrase graph membership is missing or misattached')
        if set(dependency_heads) != set(tokens) or any(dependency_roots[si] != 1 for si in sentence_tokens):
            raise ContractError('Phrase graph must preserve one dependency head/root per token/sentence')
        # Iterative traversal: no Python recursion or arbitrary nesting limit.
        finished = set()
        for source in dependency_heads:
            if source in finished:
                continue
            visited = set()
            cursor = source
            while cursor is not None and cursor not in finished:
                if cursor in visited:
                    raise ContractError('Cyclic phrase-source dependencies')
                visited.add(cursor)
                cursor = dependency_heads[cursor]
            finished.update(visited)
    return artifact
