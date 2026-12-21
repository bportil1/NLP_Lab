"""NLP-04G: explicit offline lexical cues for negation, modality and context.

The output is *candidate cue locations*, never a truth claim, logical scope,
condition evaluation, action authorization or grammatical interpretation.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from .contracts import (ContractError, EvidenceKind, ProviderDescriptor,
                        _id, _json_digest)
from .corpus import TextCorpus
from .linguistic_providers import (
    REQUEST_SCHEMA, RESPONSE_SCHEMA, LinguisticProvider,
    analyze_linguistic_corpus, validate_linguistic_result,
)

CONTEXT_CAPABILITY = 'nlp-lab.context-expression@1'
CUE_TYPES = frozenset({'NEGATION', 'MODALITY', 'CONDITIONAL', 'CONTEXT'})

# The list is intentionally conservative. These are string cues, not semantic
# claims: e.g. "may" is ambiguous and "if" need not make an action conditional.
DEFAULT_CUES: dict[str, dict[str, str]] = {
    'NEGATION': {
        'do not': 'negative', 'does not': 'negative', 'did not': 'negative',
        'not': 'negative', 'never': 'negative', 'no': 'negative',
        'without': 'negative', 'cannot': 'negative', "can't": 'negative',
        'can’t': 'negative', "don't": 'negative', 'don’t': 'negative',
        'prohibited': 'prohibition', 'forbidden': 'prohibition',
    },
    'MODALITY': {
        'must': 'obligation', 'shall': 'obligation', 'required to': 'obligation',
        'should': 'recommendation', 'may': 'possibility', 'might': 'possibility',
        'can': 'possibility', 'could': 'possibility', 'optional': 'permission',
        'permitted to': 'permission',
    },
    'CONDITIONAL': {
        'only if': 'restriction', 'if': 'condition', 'unless': 'exception_condition',
        'provided that': 'condition', 'in case': 'condition',
        'as long as': 'condition',
    },
    'CONTEXT': {
        'before': 'temporal', 'after': 'temporal', 'until': 'temporal',
        'during': 'temporal', 'while': 'temporal', 'then': 'sequence',
        'otherwise': 'alternative', 'except': 'exception', 'instead': 'alternative',
    },
}


_BUILTIN_BY_TERM = {surface.casefold(): (group, subtype)
                    for group, words in DEFAULT_CUES.items()
                    for surface, subtype in words.items()}

def _extra_cues(value: Mapping[str, Mapping[str, str]] | None) -> dict[str, dict[str, str]]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ContractError('Extra context cues must map cue types to literal text and subtype')
    result: dict[str, dict[str, str]] = {}
    for typ, entries in value.items():
        if typ not in CUE_TYPES:
            raise ContractError('Unsupported extra context cue type')
        if not isinstance(entries, Mapping):
            raise ContractError('Extra context cues must map each literal to a subtype')
        parsed: dict[str, str] = {}
        for term, subtype in entries.items():
            if (not isinstance(term, str) or not term or term != term.strip()
                    or any(c in term for c in '\r\n\x00') or not isinstance(subtype, str)):
                raise ContractError('Context cue must be a nonempty single-line literal and subtype')
            _id(subtype, 'context subtype')
            parsed[term] = subtype
        result[typ] = dict(sorted(parsed.items()))
    return dict(sorted(result.items()))


def _settings(value: Any) -> tuple[str, set[str], bool]:
    if not isinstance(value, dict) or set(value) - {'language', 'cue_types', 'include_quoted'}:
        raise ContractError('Unexpected contextual-expression settings')
    language = value.get('language', 'en')
    if not isinstance(language, str):
        raise ContractError('Context language must be a string')
    types = value.get('cue_types')
    if types is not None and (not isinstance(types, list)
                              or any(not isinstance(t, str) or t not in CUE_TYPES for t in types)
                              or len(types) != len(set(types))):
        raise ContractError('cue_types must be a unique list of supported cue types')
    include_quoted = value.get('include_quoted', False)
    if type(include_quoted) is not bool:
        raise ContractError('include_quoted must be boolean')
    return language, set(CUE_TYPES) if types is None else set(types), include_quoted


def _quoted_regions(text: str) -> list[tuple[int, int]]:
    """Return paired ASCII quote/backtick regions, ignoring contractions.

    Unmatched quotation marks are *not* interpreted as covering the remainder
    of an irregular record. This deliberately does not attempt full parsing.
    """
    pairs = []
    opener = None
    at = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == '\\' and i + 1 < len(text):
            i += 2
            continue
        if char in ('"', "'", '`'):
            if char == "'" and 0 < i < len(text) - 1 and text[i-1].isalnum() and text[i+1].isalnum():
                i += 1
                continue
            if opener is None:
                opener, at = char, i
            elif opener == char:
                pairs.append((at, i + 1))
                opener = None
        i += 1
    return pairs


class LocalContextExpressionProvider:
    """Deterministic English lexical candidate provider; no inference or I/O."""

    def __init__(self, *, extra_cues: Mapping[str, Mapping[str, str]] | None = None,
                 case_sensitive: bool = False):
        if type(case_sensitive) is not bool:
            raise ContractError('case_sensitive must be boolean')
        self._extras = _extra_cues(extra_cues)
        self._case_sensitive = case_sensitive
        catalog = []
        known = set()
        for origin, groups in (('builtin', DEFAULT_CUES), ('custom', self._extras)):
            for typ, terms in groups.items():
                for surface, subtype in terms.items():
                    key = surface.casefold()
                    if key in known:
                        raise ContractError('Ambiguous or duplicate context cue literal')
                    known.add(key)
                    # Whitespace between words stays on the same line.
                    interior = r'[ \t]+'.join(re.escape(token) for token in surface.split())
                    flags = 0 if case_sensitive else re.IGNORECASE
                    compiled = re.compile(r'(?<!\w)' + interior + r'(?!\w)', flags)
                    catalog.append((typ, surface, subtype, origin, compiled))
        self._catalog = catalog

    def describe(self) -> ProviderDescriptor:
        digest = _json_digest({
            'schema': 'nlp-lab.local-context-cues@1',
            'language': 'en', 'catalog': DEFAULT_CUES,
            'extra_cues': self._extras, 'case_sensitive': self._case_sensitive,
            'algorithm': 'word-boundary-leftmost-longest-quoted-optional-v1',
        })
        return ProviderDescriptor(
            'nlp-lab.local-context-cues.en', '1', (CONTEXT_CAPABILITY,),
            EvidenceKind.DETERMINISTIC, execution='local',
            model_id='nlp-lab.en-context-lexical-cues', model_revision='1',
            model_sha256=digest,
        )

    def _cues(self, text: str, enabled: set[str], *, include_quoted: bool) -> list[dict]:
        candidates = []
        for typ, surface, subtype, origin, pattern in self._catalog:
            if typ not in enabled:
                continue
            for match in pattern.finditer(text):
                start, end = match.span()
                candidates.append((start, -(end - start), typ, end, subtype, origin))
        candidates.sort()
        regions = [] if include_quoted else _quoted_regions(text)
        output = []
        previous_end = 0
        region_index = 0
        for start, _, typ, end, subtype, origin in candidates:
            if start < previous_end:
                continue
            while region_index < len(regions) and regions[region_index][1] <= start:
                region_index += 1
            if (region_index < len(regions)
                    and start < regions[region_index][1]
                    and end > regions[region_index][0]):
                continue
            output.append({
                'id': f'context-cue-{len(output)}', 'start': start, 'end': end,
                'text': text[start:end], 'label': typ + '_CUE',
                'attributes': {
                    'cue_type': typ, 'subtype': subtype, 'origin': origin,
                    'interpretation': 'lexical_candidate',
                },
            })
            previous_end = end
        return output

    def analyze(self, request: dict[str, Any]) -> dict[str, Any]:
        if (not isinstance(request, dict) or request.get('schema') != REQUEST_SCHEMA
                or request.get('capability') != CONTEXT_CAPABILITY):
            raise ContractError('Expected NLP-04A context expression request')
        if request.get('request_sha256') != _json_digest({
                key: val for key, val in request.items() if key != 'request_sha256'}):
            raise ContractError('Context request integrity mismatch')
        language, enabled, include_quoted = _settings(request.get('settings'))
        records = request.get('records')
        if not isinstance(records, list):
            raise ContractError('Context request records must be a list')
        rows = []
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get('text'), str):
                raise ContractError('Context request has invalid observed text')
            if language != 'en':
                annotations, status = [], 'unsupported'
            else:
                annotations = self._cues(record['text'], enabled, include_quoted=include_quoted)
                status = 'ok' if annotations else 'no_match'
            row = {'record_id': record['record_id'], 'text_sha256': record['text_sha256'],
                   'status': status, 'annotations': annotations, 'relations': []}
            if status == 'unsupported':
                row['details'] = 'Only explicitly selected language=en is supported'
            rows.append(row)
        return {'schema': RESPONSE_SCHEMA, 'request_sha256': request['request_sha256'],
                'records': rows}


def detect_context_expressions(corpus: TextCorpus, provider: LinguisticProvider, *,
                               settings: dict | None = None) -> dict:
    """Explicitly run one offline provider; no implied semantic interpretation."""
    artifact = analyze_linguistic_corpus(
        corpus, provider, capability=CONTEXT_CAPABILITY, settings=settings)
    return validate_context_result(artifact, corpus, expected_provider=provider.describe())


def validate_context_result(artifact: dict, corpus: TextCorpus, *,
                            expected_provider: ProviderDescriptor | None = None) -> dict:
    """Validate structural candidate cues, source revision and model declaration."""
    validate_linguistic_result(artifact, corpus, expected_provider=expected_provider,
                               expected_capability=CONTEXT_CAPABILITY)
    settings = json.loads(artifact['method']['settings_json'])
    _, enabled, include_quoted = _settings(settings)
    for record, row in zip(corpus.records, artifact['rows']):
        annotations = row['annotations']
        if annotations is None:
            continue
        if row['relations']:
            raise ContractError('Context cue provider cannot emit semantic relations')
        if row['analysis_status'] in ('ok', 'no_match'):
            if (row['analysis_status'] == 'ok') != bool(annotations):
                raise ContractError('Context cue status inconsistent with matches')
        previous_end = 0
        regions = [] if include_quoted else _quoted_regions(record.original_text)
        for ann in annotations:
            if ann['start'] < previous_end:
                raise ContractError('Context cues overlap or are out of source order')
            previous_end = ann['end']
            typ = ann['label'].removesuffix('_CUE') if isinstance(ann['label'], str) else None
            attrs = ann.get('attributes')
            if (typ not in enabled or ann['label'] != typ + '_CUE'
                    or not isinstance(attrs, dict)
                    or set(attrs) != {'cue_type', 'subtype', 'origin', 'interpretation'}
                    or attrs['cue_type'] != typ
                    or attrs['origin'] not in ('builtin', 'custom')
                    or attrs['interpretation'] != 'lexical_candidate'):
                raise ContractError('Invalid contextual expression annotation')
            _id(attrs['subtype'], 'context subtype')
            canonical = ann['text'].casefold()
            if attrs['origin'] == 'builtin':
                if _BUILTIN_BY_TERM.get(canonical) != (typ, attrs['subtype']):
                    raise ContractError('Context builtin cue differs from declared rule')
            elif canonical in _BUILTIN_BY_TERM:
                raise ContractError('Context custom cue shadows a builtin rule')
            for left, right in regions:
                if ann['start'] < right and ann['end'] > left:
                    raise ContractError('Context cue is inside a protected quoted region')
    return artifact
