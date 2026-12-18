"""NLP-04C: structurally checked dependency trees via explicit local providers.

A minimal English *heuristic* parser is included for procedural text. Its
Universal-Dependencies-style edges are candidates, NOT model-quality syntax
parses. Structural validation works independently with any pinned local
provider implementing the NLP-04A linguistic contract. Each token has exactly
one head (or is a root); relation direction is dependent -> head.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .contracts import ContractError, EvidenceKind, ProviderDescriptor, _json_digest
from .corpus import TextCorpus
from .linguistic_providers import (LinguisticProvider, REQUEST_SCHEMA, RESPONSE_SCHEMA,
                                   analyze_linguistic_corpus, validate_linguistic_result)
from .pos_tagging import LocalRulePOSTagger, UPOS_TAGS
from .tokenization import TokenizationConfig, tokenize_text

DEPENDENCY_CAPABILITY = 'nlp-lab.dependency-parse@1'
# Basic UD relation names (no language-specific subtypes). Labels classify
# proposed edges; accepting an edge is NOT proof of grammatical correctness.
BASIC_DEPENDENCIES = frozenset({
    'acl', 'advcl', 'advmod', 'amod', 'appos', 'aux', 'case', 'cc', 'ccomp', 'clf',
    'compound', 'conj', 'cop', 'csubj', 'dep', 'det', 'discourse', 'dislocated',
    'expl', 'fixed', 'flat', 'goeswith', 'iobj', 'list', 'mark', 'nmod', 'nsubj',
    'nummod', 'obj', 'obl', 'orphan', 'parataxis', 'punct', 'reparandum', 'root',
    'vocative', 'xcomp',
})
_NOMINAL = frozenset({'NOUN', 'PROPN', 'PRON'})
_ADJUNCTS = {'DET': 'det', 'ADJ': 'amod', 'NUM': 'nummod', 'ADP': 'case'}


class LocalRuleDependencyParser:
    """Conservative deterministic *candidate* trees, no model or remote I/O.

    A root is the first recognized verb in a sentence, or the first non-
    punctuation token as an explicitly marked fallback. Only simple nearby
    relations are labeled; ambiguous attachments use ``dep``. This is not
    intended to replace a grammar-trained, explicitly supplied local provider.
    """

    def __init__(self, *, lexicon: Mapping[str, str] | None = None,
                 action_verbs: Iterable[str] | None = None):
        self._pos = LocalRulePOSTagger(lexicon=lexicon, action_verbs=action_verbs)

    def describe(self) -> ProviderDescriptor:
        digest = _json_digest({
            'schema': 'nlp-lab.local-rule-dependency-model@1',
            'language': 'en', 'pos_descriptor_sha256': self._pos.describe().model_sha256,
            'sentence_splitter': 'nlp-02b-sentence',
            'tokenizer': 'nlp-02b-word-with-punctuation',
            'rules': 'conservative-nearby-attachments@1',
            'fallback': 'first-nonpunctuation-or-first-token',
            'ambiguous_label': 'dep',
        })
        return ProviderDescriptor(
            'nlp-lab.local-rule-dependency.en', '1', (DEPENDENCY_CAPABILITY,),
            EvidenceKind.DETERMINISTIC, execution='local',
            model_id='nlp-lab.en-rule-dependency', model_revision='1',
            model_sha256=digest,
        )

    def analyze(self, request: dict[str, Any]) -> dict[str, Any]:
        if (not isinstance(request, dict) or request.get('schema') != REQUEST_SCHEMA
                or request.get('capability') != DEPENDENCY_CAPABILITY
                or request.get('request_sha256') != _json_digest({
                    k: v for k, v in request.items() if k != 'request_sha256'})):
            raise ContractError('Expected an intact NLP-04A dependency parse request')
        settings = request.get('settings')
        if not isinstance(settings, dict) or set(settings) - {'language', 'sentence_newlines', 'include_punctuation'}:
            raise ContractError('Unknown local dependency parser settings')
        language = settings.get('language', 'en')
        newline = settings.get('sentence_newlines', False)
        punctuation = settings.get('include_punctuation', True)
        if type(newline) is not bool or type(punctuation) is not bool:
            raise ContractError('Dependency parser settings flags must be boolean')
        records = request.get('records')
        if not isinstance(records, list):
            raise ContractError('Dependency request records must be a list')
        rows = []
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get('text'), str):
                raise ContractError('Dependency request contains invalid observed text')
            if language != 'en':
                row = {'record_id': record['record_id'],
                       'text_sha256': record['text_sha256'], 'status': 'unsupported',
                       'annotations': [], 'relations': [],
                       'details': 'Only explicit language=en is supported'}
            else:
                annotations, relations = self._parse(record['text'], newline, punctuation)
                row = {'record_id': record['record_id'],
                       'text_sha256': record['text_sha256'],
                       'status': 'ok' if annotations else 'no_match',
                       'annotations': annotations, 'relations': relations}
            rows.append(row)
        return {'schema': RESPONSE_SCHEMA,
                'request_sha256': request['request_sha256'], 'records': rows}

    def _parse(self, text: str, sentence_newlines: bool, include_punctuation: bool):
        sentences = tokenize_text(text, TokenizationConfig(
            level='sentence', sentence_newlines=sentence_newlines))
        annotations, relations = [], []
        sentence_index = 0
        for sentence in sentences:
            start = sentence['start']
            words = tokenize_text(sentence['text'], TokenizationConfig(
                level='word', include_punctuation=include_punctuation))
            if not words:
                continue
            tags = [self._pos._tag(word['text']) for word in words]
            labels = [tag[0] for tag in tags]
            # Deterministic one-root fallback; avoids assuming a subject or
            # executable action when no verb is actually recognized.
            root = next((i for i, label in enumerate(labels) if label == 'VERB'), None)
            used_fallback = root is None
            if root is None:
                root = next((i for i, label in enumerate(labels) if label in
                             ('NOUN', 'PROPN', 'PRON', 'ADJ', 'NUM', 'X')), None)
            if root is None:
                root = next((i for i, label in enumerate(labels) if label not in ('PUNCT', 'SYM')), 0)
            ids = [f'token-{len(annotations) + i}' for i in range(len(words))]
            # O(n) nearest-right nominal/verb lookup; no hidden size ceiling.
            nominal_right = [None] * len(words)
            verb_right = [None] * len(words)
            next_nominal = next_verb = None
            for i in range(len(words) - 1, -1, -1):
                nominal_right[i], verb_right[i] = next_nominal, next_verb
                if labels[i] in _NOMINAL:
                    next_nominal = i
                if labels[i] == 'VERB':
                    next_verb = i
            prev_verb = None
            prev_adp = None
            connector_since_verb = False
            for i, (word, (label, pos_rule)) in enumerate(zip(words, tags)):
                annotations.append({
                    'id': ids[i], 'start': start + word['start'],
                    'end': start + word['end'], 'text': word['text'],
                    'label': label,
                    'attributes': {'sentence_index': sentence_index,
                                   'tagset': 'UPOS', 'pos_rule': pos_rule,
                                   'interpretation': 'heuristic_not_validated'},
                })
                head, relation, rule = root, 'dep', 'ambiguous_fallback'
                if i == root:
                    head, relation = None, 'root'
                    rule = 'fallback_root' if used_fallback else 'first_recognized_verb'
                elif label == 'PUNCT':
                    relation, rule = 'punct', 'punctuation_to_root'
                elif label in _ADJUNCTS:
                    nominal = nominal_right[i]
                    next_verb_index = verb_right[i]
                    if nominal is not None and (next_verb_index is None or nominal < next_verb_index):
                        head, relation, rule = nominal, _ADJUNCTS[label], 'nearest_right_nominal'
                elif label == 'CCONJ':
                    follow = verb_right[i]
                    if follow is not None:
                        head, relation, rule = follow, 'cc', 'following_verb'
                elif label == 'VERB' and prev_verb is not None and connector_since_verb:
                    head, relation, rule = prev_verb, 'conj', 'explicit_connector'
                elif label in _NOMINAL and labels[root] == 'VERB':
                    if i < root and prev_adp is None:
                        head, relation, rule = root, 'nsubj', 'preceding_nominal'
                    elif i > root and prev_verb is not None:
                        if prev_adp is not None and prev_adp > prev_verb:
                            head, relation, rule = prev_verb, 'obl', 'prepositional_nominal'
                        else:
                            head, relation, rule = prev_verb, 'obj', 'following_nominal'
                relations.append({'source_id': ids[i],
                                  'target_id': None if head is None else ids[head],
                                  'label': relation,
                                  'attributes': {'rule': rule,
                                                 'interpretation': 'heuristic_not_validated'}})
                # State updates apply to subsequent tokens in this sentence.
                if label == 'VERB':
                    prev_verb = i
                    connector_since_verb = False
                    prev_adp = None
                elif word['text'] == ';' or label == 'CCONJ':
                    connector_since_verb = True
                if label == 'ADP':
                    prev_adp = i
            sentence_index += 1
        return annotations, relations


def parse_dependency_corpus(corpus: TextCorpus, provider: LinguisticProvider, *,
                            settings: dict | None = None) -> dict:
    """Run one explicitly supplied local dependency parser, no discovery/fallback."""
    artifact = analyze_linguistic_corpus(
        corpus, provider, capability=DEPENDENCY_CAPABILITY, settings=settings)
    return validate_dependency_result(artifact, corpus, expected_provider=provider.describe())


def validate_dependency_result(artifact: dict, corpus: TextCorpus, *,
                               expected_provider: ProviderDescriptor | None = None) -> dict:
    """Validate a rooted, acyclic dependency tree per annotated sentence.

    Annotation labels must be UPOS. ``sentence_index`` groups contiguous source
    spans; there is exactly one root per sentence. Each annotation has one
    outgoing head relation, including a ``root`` relation targeting ``None``.
    This validates topology and source binding, not parsing accuracy.
    """
    validate_linguistic_result(artifact, corpus, expected_provider=expected_provider,
                               expected_capability=DEPENDENCY_CAPABILITY)
    for row in artifact['rows']:
        annotations = row['annotations']
        if annotations is None:
            continue  # absent/null originals are handled by base validator
        if row['analysis_status'] == 'ok' and not annotations:
            raise ContractError('Successful dependency result must include token annotations')
        if not annotations:
            continue
        group: dict[int, list[str]] = {}
        by_id: dict[str, int] = {}
        last_end = -1
        last_sentence = 0
        for token in annotations:
            if token['label'] not in UPOS_TAGS:
                raise ContractError('Dependency annotation must have a UPOS label')
            attrs = token.get('attributes')
            if not isinstance(attrs, dict) or type(attrs.get('sentence_index')) is not int:
                raise ContractError('Dependency tokens require integer sentence_index')
            si = attrs['sentence_index']
            if si < 0 or si < last_sentence or (not group and si != 0) or (group and si > last_sentence + 1):
                raise ContractError('Dependency sentence indices must be contiguous and ordered')
            if token['start'] < last_end:
                raise ContractError('Dependency tokens overlap or are out of source order')
            last_end = token['end']
            last_sentence = si
            group.setdefault(si, []).append(token['id'])
            by_id[token['id']] = si
        if len(row['relations']) != len(annotations):
            raise ContractError('Dependency results require exactly one head relation per token')
        heads: dict[str, str | None] = {}
        roots: dict[int, int] = {si: 0 for si in group}
        for edge in row['relations']:
            source, target, label = edge['source_id'], edge['target_id'], edge['label']
            if label not in BASIC_DEPENDENCIES:
                raise ContractError('Unknown basic dependency label')
            if source in heads:
                raise ContractError('Duplicate dependency head for token')
            if label == 'root':
                if target is not None:
                    raise ContractError('Dependency root relation must have null head')
                roots[by_id[source]] += 1
            elif target is None or by_id[source] != by_id[target]:
                raise ContractError('Dependency relation must head a token in the same sentence')
            heads[source] = target
        if any(count != 1 for count in roots.values()):
            raise ContractError('Each dependency sentence must have exactly one root')
        if set(heads) != set(by_id):
            raise ContractError('Every dependency token must have one head')
        # O(n) cycle/reachability check avoids recursion for long procedures.
        done: set[str] = set()
        for first in heads:
            if first in done:
                continue
            visited: set[str] = set()
            current: str | None = first
            while current is not None and current not in done:
                if current in visited:
                    raise ContractError('Cyclic grammatical dependency structure')
                visited.add(current)
                current = heads[current]
            done.update(visited)
    return artifact
