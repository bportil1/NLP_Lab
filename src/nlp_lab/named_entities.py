"""NLP-04E: deterministic, source-bound English named-entity *candidates*.

This is deliberately NOT a trained NER model. Person/place/organization labels
are emitted only for explicit caller-supplied surface forms. A few unambiguous
structured expressions have local heuristic recognition. Source text is never
rewritten, and there are no network/model downloads or implicit dictionaries.
"""
from __future__ import annotations

from datetime import date
import re
from typing import Any, Mapping

from .contracts import ContractError, EvidenceKind, ProviderDescriptor, _json_digest
from .corpus import TextCorpus
from .linguistic_providers import (
    LinguisticProvider, REQUEST_SCHEMA, RESPONSE_SCHEMA, analyze_linguistic_corpus,
    validate_linguistic_result,
)

NER_CAPABILITY = 'nlp-lab.ner@1'
# Standard general-purpose types; domain-specific taxonomies belong to NLP-04F.
NER_LABELS = frozenset({
    'PERSON', 'ORG', 'GPE', 'LOC', 'FAC', 'PRODUCT', 'EVENT', 'NORP',
    'DATE', 'TIME', 'MONEY', 'PERCENT',
})
PATTERN_LABELS = frozenset({'DATE', 'TIME', 'MONEY', 'PERCENT'})
_PATTERN_ORDER = ('DATE', 'TIME', 'MONEY', 'PERCENT')
# Deliberately restrictive patterns, followed by semantic validity checks.
_PATTERNS = {
    'DATE': re.compile(r'(?<!\w)\d{4}-\d{2}-\d{2}(?!\w)'),
    'TIME': re.compile(r'(?<!\w)\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp][Mm])?(?!\w)'),
    'MONEY': re.compile(r'(?<!\w)\$(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?(?![\w.,])'),
    'PERCENT': re.compile(r'(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)\s?%(?!\w)'),
}


def _gazetteer(value: Mapping[str, str] | None) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ContractError('NER gazetteer must map literal names to standard entity labels')
    copy = {}
    for literal, label in value.items():
        if not isinstance(literal, str) or not literal or not literal.strip() or '\x00' in literal:
            raise ContractError('NER names must be nonempty literal strings')
        if not isinstance(label, str) or label not in NER_LABELS:
            raise ContractError('NER gazetteer has an unsupported entity label')
        key = literal.casefold()
        if key in copy:
            raise ContractError('Duplicate NER name after case folding')
        copy[key] = (literal, label)
    return {literal: label for literal, label in sorted(copy.values(), key=lambda item: item[0].casefold())}


def _valid_pattern(label: str, value: str) -> bool:
    if label == 'DATE':
        try:
            date.fromisoformat(value)
            return True
        except ValueError:
            return False
    if label == 'TIME':
        match = re.fullmatch(r'(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s?([AaPp][Mm]))?', value)
        if match is None:
            return False
        hour, minute, second, ap = match.groups()
        return ((1 <= int(hour) <= 12 if ap else 0 <= int(hour) <= 23)
                and int(minute) < 60 and (second is None or int(second) < 60))
    return True


def _pattern_settings(value: Any) -> tuple[str, ...]:
    if value is None:
        return _PATTERN_ORDER
    if not isinstance(value, list) or any(not isinstance(x, str) or x not in PATTERN_LABELS for x in value):
        raise ContractError('pattern_labels must be a list of supported NER pattern types')
    if len(set(value)) != len(value):
        raise ContractError('Duplicate NER pattern label')
    return tuple(label for label in _PATTERN_ORDER if label in value)


class LocalRuleNERProvider:
    """Offline surface-gazetteer + structured-expression NER candidate provider.

    Never infers proper names from capitalization alone. The caller controls
    gazetteer entries, pattern selection and case matching explicitly.
    """

    def __init__(self, *, gazetteer: Mapping[str, str] | None = None,
                 case_sensitive: bool = False):
        if type(case_sensitive) is not bool:
            raise ContractError('case_sensitive must be a boolean')
        self._gazetteer = _gazetteer(gazetteer)
        self._case_sensitive = case_sensitive
        # Escaping makes all entries literal, with no caller-provided regex.
        # Longest matches at the same position win deterministically.
        self._name_patterns = [
            (name, label, re.compile(r'(?<!\w)' + re.escape(name) + r'(?!\w)',
                                     0 if case_sensitive else re.IGNORECASE))
            for name, label in sorted(self._gazetteer.items(), key=lambda kv: (-len(kv[0]), kv[0]))
        ]

    def describe(self) -> ProviderDescriptor:
        digest = _json_digest({
            'schema': 'nlp-lab.local-rule-ner-model@1', 'language': 'en',
            'gazetteer': self._gazetteer, 'case_sensitive': self._case_sensitive,
            'pattern_order': list(_PATTERN_ORDER),
            'rules': 'iso-date-validated-clock-usd-percent-v1',
            'overlap_policy': 'leftmost-longest-gazetteer-first',
        })
        return ProviderDescriptor(
            'nlp-lab.local-rule-ner.en', '1', (NER_CAPABILITY,),
            EvidenceKind.DETERMINISTIC, execution='local',
            model_id='nlp-lab.en-rule-ner', model_revision='1', model_sha256=digest,
        )

    def _matches(self, text: str, pattern_labels: tuple[str, ...]) -> list[dict]:
        # (start, -length, priority, label, method, matched_text). Exact source
        # slices are used; casefold expansion never changes offset arithmetic.
        candidates = []
        for index, (_, label, pattern) in enumerate(self._name_patterns):
            for match in pattern.finditer(text):
                start, end = match.span()
                candidates.append((start, -(end - start), 0, index, end, label, 'gazetteer'))
        for index, label in enumerate(pattern_labels):
            for match in _PATTERNS[label].finditer(text):
                start, end = match.span()
                if _valid_pattern(label, match.group()):
                    candidates.append((start, -(end - start), 1, index, end, label, 'pattern'))
        candidates.sort()
        annotations = []
        prior_end = 0
        for start, _, _, _, end, label, origin in candidates:
            if start < prior_end:
                continue
            annotations.append({
                'id': f'entity-{len(annotations)}', 'start': start, 'end': end,
                'text': text[start:end], 'label': label,
                'attributes': {'evidence': origin, 'interpretation': 'heuristic_candidate'},
            })
            prior_end = end
        return annotations

    def analyze(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict) or request.get('schema') != REQUEST_SCHEMA or request.get('capability') != NER_CAPABILITY:
            raise ContractError('Expected NLP-04A NER request')
        if request.get('request_sha256') != _json_digest({k: v for k, v in request.items() if k != 'request_sha256'}):
            raise ContractError('NER request integrity mismatch')
        settings = request.get('settings')
        if not isinstance(settings, dict) or set(settings) - {'language', 'pattern_labels'}:
            raise ContractError('Unknown or invalid local NER settings')
        language = settings.get('language', 'en')
        if not isinstance(language, str):
            raise ContractError('NER language must be a string')
        patterns = _pattern_settings(settings.get('pattern_labels'))
        records = request.get('records')
        if not isinstance(records, list):
            raise ContractError('NER request records must be a list')
        rows = []
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get('text'), str):
                raise ContractError('Local NER request contains invalid observed text')
            if language != 'en':
                annotations, status = [], 'unsupported'
            else:
                annotations = self._matches(record['text'], patterns)
                status = 'ok' if annotations else 'no_match'
            row = {'record_id': record['record_id'], 'text_sha256': record['text_sha256'],
                   'status': status, 'annotations': annotations, 'relations': []}
            if status == 'unsupported':
                row['details'] = 'Only explicit language=en is supported'
            rows.append(row)
        return {'schema': RESPONSE_SCHEMA, 'request_sha256': request['request_sha256'],
                'records': rows}


def recognize_entities(corpus: TextCorpus, provider: LinguisticProvider, *,
                       settings: dict | None = None) -> dict:
    """Explicitly execute caller-selected local NER; never discover or download models."""
    artifact = analyze_linguistic_corpus(
        corpus, provider, capability=NER_CAPABILITY, settings=settings)
    return validate_ner_result(artifact, corpus, expected_provider=provider.describe())


def validate_ner_result(artifact: dict, corpus: TextCorpus, *,
                        expected_provider: ProviderDescriptor | None = None) -> dict:
    """Validate NER labels, exact spans and non-overlap, not statistical accuracy."""
    validate_linguistic_result(artifact, corpus, expected_provider=expected_provider,
                               expected_capability=NER_CAPABILITY)
    for row in artifact['rows']:
        annotations = row['annotations']
        if annotations is None:
            continue
        if row['relations']:
            raise ContractError('NER annotations cannot contain grammatical relations')
        if row['analysis_status'] == 'ok' and not annotations:
            raise ContractError('NER ok status requires at least one entity')
        previous_end = 0
        for annotation in annotations:
            if annotation['label'] not in NER_LABELS:
                raise ContractError('NER annotation uses unknown standard entity label')
            if annotation['start'] < previous_end:
                raise ContractError('NER annotations must be ordered and nonoverlapping')
            previous_end = annotation['end']
    return artifact
