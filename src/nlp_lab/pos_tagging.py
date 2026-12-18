"""NLP-04B: explicit, offline English rule/lexicon POS provider.

This intentionally conservative implementation is *not* a trained tagger. It
uses a small fixed closed-class lexicon, caller-provided single-token tags and
an opt-in verb list, retaining X for unresolved tokens instead of fabricating
high-confidence grammatical predictions. All source spans are original text.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import unicodedata
from typing import Any

from .contracts import (ContractError, EvidenceKind, ProviderDescriptor,
                        _json_digest)
from .corpus import TextCorpus
from .linguistic_providers import (LinguisticProvider, REQUEST_SCHEMA, RESPONSE_SCHEMA,
                                   analyze_linguistic_corpus,
                                   validate_linguistic_result)
from .tokenization import TokenizationConfig, tokenize_text

POS_CAPABILITY = 'nlp-lab.pos-tag@1'
UPOS_TAGS = frozenset({
    'ADJ', 'ADP', 'ADV', 'AUX', 'CCONJ', 'DET', 'INTJ', 'NOUN', 'NUM',
    'PART', 'PRON', 'PROPN', 'PUNCT', 'SCONJ', 'SYM', 'VERB', 'X',
})
# Small illustrative English closed-class lexicon, not a complete dictionary.
_CLOSED_CLASSES = {
    'DET': ('a', 'an', 'the', 'this', 'that', 'these', 'those', 'each', 'every'),
    'PRON': ('i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
             'someone', 'anyone', 'nothing', 'something'),
    'ADP': ('in', 'on', 'at', 'by', 'for', 'with', 'from', 'into', 'onto', 'under',
            'over', 'before', 'after', 'between', 'through', 'without', 'of'),
    'CCONJ': ('and', 'or', 'but', 'nor', 'yet'),
    'SCONJ': ('if', 'unless', 'while', 'although', 'because', 'when', 'until'),
    'PART': ('not', 'to', "n't"),
    'AUX': ('am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'can', 'could',
            'should', 'shall', 'may', 'might', 'must'),
}
_FUNCTION_WORDS = {word: tag for tag, words in _CLOSED_CLASSES.items() for word in words}
# Purposefully modest procedural vocabulary. These are ambiguous in general
# English: an explicit per-project lexicon can override every default.
_ACTION_VERBS = frozenset({
    'open', 'close', 'inspect', 'check', 'measure', 'record', 'verify',
    'start', 'stop', 'turn', 'connect', 'disconnect', 'read', 'write',
    'press', 'release', 'replace', 'install', 'remove', 'set', 'reset',
    'run', 'load', 'save', 'compare', 'select', 'send', 'receive',
    'activate', 'deactivate', 'monitor', 'wait', 'repeat', 'confirm',
})
_TOKEN_CONFIG = TokenizationConfig(level='word', include_punctuation=True)


def _single_token(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or not value.strip() or '\x00' in value:
        raise ContractError(f'{name} must be a nonempty token')
    # This provider intentionally handles one surface token at a time; multiword
    # terms belong to the separate terminology/phrase matching workbench.
    word = tokenize_text(value)
    if len(word) != 1 or word[0]['text'] != value:
        raise ContractError(f'{name} must be one complete word token')
    return value.casefold()


def _lexicon_copy(value: Mapping[str, str] | None) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ContractError('Custom POS lexicon must be a mapping of surface tokens to UPOS tags')
    result: dict[str, str] = {}
    for word, tag in value.items():
        key = _single_token(word, 'Lexicon entry')
        if not isinstance(tag, str) or tag not in UPOS_TAGS:
            raise ContractError('Lexicon value is not a valid UPOS tag')
        if key in result:  # Includes casefold collisions; never silently overwrite.
            raise ContractError('Duplicate POS lexicon entry after case folding')
        result[key] = tag
    return result


def _verb_copy(value: Iterable[str] | None) -> frozenset[str]:
    if value is None:
        return _ACTION_VERBS
    if isinstance(value, str):
        raise ContractError('Action verbs must be an iterable of tokens, not a string')
    try:
        verbs = [_single_token(item, 'Action verb') for item in value]
    except TypeError as exc:
        raise ContractError('Action verbs must be iterable') from exc
    if len(set(verbs)) != len(verbs):
        raise ContractError('Duplicate action verbs after case folding')
    return frozenset(verbs)


class LocalRulePOSTagger:
    """Deterministic English UPOS *candidate* labels; unknown words remain X.

    This is a concrete local NLP-04A provider, but no statistical POS accuracy
    is claimed. A caller can supply a vetted trained local model as a separate
    provider under the same contract without replacing this one implicitly.
    """

    def __init__(self, *, lexicon: Mapping[str, str] | None = None,
                 action_verbs: Iterable[str] | None = None):
        self._lexicon = _lexicon_copy(lexicon)
        self._verbs = _verb_copy(action_verbs)

    def describe(self) -> ProviderDescriptor:
        # Recalculate to detect accidental mutation of a provider after it was
        # registered. The registry and orchestrator pin the entire descriptor.
        digest = _json_digest({
            'schema': 'nlp-lab.local-rule-pos-model@1', 'language': 'en',
            'closed_classes': {label: list(words) for label, words in _CLOSED_CLASSES.items()},
            'action_verbs': sorted(self._verbs),
            'lexicon': self._lexicon,
            'unknown_policy': 'X', 'tokenizer': 'nlp-02b-word-with-punctuation',
        })
        return ProviderDescriptor(
            'nlp-lab.local-rule-pos.en', '1', (POS_CAPABILITY,),
            EvidenceKind.DETERMINISTIC, execution='local',
            model_id='nlp-lab.en-rule-pos', model_revision='1', model_sha256=digest,
        )

    def _tag(self, text: str) -> tuple[str, str]:
        key = text.casefold()
        if key in self._lexicon:
            return self._lexicon[key], 'caller_lexicon'
        if text.isdecimal():
            return 'NUM', 'decimal'
        if all(unicodedata.category(c).startswith('P') for c in text):
            return 'PUNCT', 'unicode_punctuation'
        if all(unicodedata.category(c).startswith('S') for c in text):
            return 'SYM', 'unicode_symbol'
        if key in _FUNCTION_WORDS:
            return _FUNCTION_WORDS[key], 'function_word'
        if key in self._verbs:
            return 'VERB', 'action_lexicon'
        return 'X', 'unresolved'

    def analyze(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict) or request.get('schema') != REQUEST_SCHEMA or request.get('capability') != POS_CAPABILITY:
            raise ContractError('Expected NLP-04A part-of-speech request')
        if request.get('request_sha256') != _json_digest({k: v for k, v in request.items() if k != 'request_sha256'}):
            raise ContractError('Linguistic request integrity mismatch')
        settings = request.get('settings')
        if not isinstance(settings, dict) or set(settings) - {'language', 'include_punctuation'}:
            raise ContractError('Unknown or invalid local POS settings')
        language = settings.get('language', 'en')
        include_punctuation = settings.get('include_punctuation', True)
        if type(include_punctuation) is not bool:
            raise ContractError('include_punctuation must be a boolean')
        records = request.get('records')
        if not isinstance(records, list):
            raise ContractError('Linguistic request records must be a list')
        config = _TOKEN_CONFIG if include_punctuation else TokenizationConfig(level='word')
        rows = []
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get('text'), str):
                raise ContractError('Local POS request contains invalid observed text')
            text = record['text']
            if language != 'en':
                status, tags, details = 'unsupported', [], 'Only explicit language=en is supported'
            else:
                tokens = tokenize_text(text, config)
                tags = []
                for token in tokens:
                    label, rule = self._tag(token['text'])
                    tags.append({
                        'id': f"token-{token['index']}", 'start': token['start'],
                        'end': token['end'], 'text': token['text'], 'label': label,
                        'attributes': {'rule': rule, 'tagset': 'UPOS',
                                       'interpretation': 'heuristic_not_calibrated'},
                    })
                status, details = ('ok' if tags else 'no_match'), None
            row = {'record_id': record['record_id'],
                   'text_sha256': record['text_sha256'], 'status': status,
                   'annotations': tags, 'relations': []}
            if details is not None:
                row['details'] = details
            rows.append(row)
        return {'schema': RESPONSE_SCHEMA,
                'request_sha256': request['request_sha256'], 'records': rows}


def tag_pos_corpus(corpus: TextCorpus, provider: LinguisticProvider, *,
                   settings: dict | None = None) -> dict:
    """Explicitly tag corpus using a caller-selected local POS provider.

    Never downloads, installs, discovers or silently substitutes another model.
    """
    artifact = analyze_linguistic_corpus(
        corpus, provider, capability=POS_CAPABILITY, settings=settings)
    return validate_pos_result(artifact, corpus, expected_provider=provider.describe())


def validate_pos_result(artifact: dict, corpus: TextCorpus, *,
                        expected_provider: ProviderDescriptor | None = None) -> dict:
    """Validate source binding plus nonoverlapping UPOS labels for POS outputs.

    This is a structural check, *not* a claim of grammar or model accuracy.
    """
    validate_linguistic_result(artifact, corpus, expected_provider=expected_provider,
                               expected_capability=POS_CAPABILITY)
    for row in artifact['rows']:
        if row['annotations'] is None:
            continue
        previous_end = -1
        for annotation in row['annotations']:
            if annotation['label'] not in UPOS_TAGS:
                raise ContractError('POS annotation is not a known Universal POS label')
            if annotation['start'] < previous_end:
                raise ContractError('POS token annotations must not overlap or be out of order')
            previous_end = annotation['end']
        if row['relations']:
            raise ContractError('POS-only annotations cannot include syntactic relations')
    return artifact
