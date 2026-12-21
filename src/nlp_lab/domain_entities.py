"""NLP-04F: explicit local domain entity *candidates* with pinned taxonomy.

A domain label is a caller-declared category, not a learned linguistic fact.
The provider accepts literal aliases and optional prefix-plus-digits code rules.
It never executes caller-supplied regular expressions or reads external data.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .contracts import ContractError, EvidenceKind, ProviderDescriptor, _id, _json_digest
from .corpus import TextCorpus
from .linguistic_providers import (
    LinguisticProvider, REQUEST_SCHEMA, RESPONSE_SCHEMA, analyze_linguistic_corpus,
    validate_linguistic_result,
)

DOMAIN_NER_CAPABILITY = 'nlp-lab.domain-ner@1'
DOMAIN_ENTITY_PREFIX = 'DOMAIN_'
_TYPE_PATTERN = re.compile(r'[A-Z][A-Z0-9_]*\Z', re.ASCII)


def _entity_type(value: Any) -> str:
    if not isinstance(value, str) or not _TYPE_PATTERN.fullmatch(value):
        raise ContractError('Domain entity types require uppercase ASCII identifiers')
    return value


def _alias(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ContractError('Domain entity aliases must be nonempty literal text')
    return value


def _taxonomy(value: Mapping[str, Mapping[str, str]]) -> dict[str, dict[str, str]]:
    if not isinstance(value, Mapping) or not value:
        raise ContractError('Domain entity taxonomy must define at least one type')
    normalized = {}
    all_aliases = set()
    for typ, aliases in value.items():
        typ = _entity_type(typ)
        if not isinstance(aliases, Mapping):
            raise ContractError('Each domain entity type needs an alias-to-canonical-ID mapping')
        entries = {}
        for raw, canonical in aliases.items():
            raw = _alias(raw)
            canonical = _id(canonical, 'canonical entity ID')
            key = raw.casefold()
            if key in all_aliases:
                raise ContractError('Ambiguous domain alias across types or case variants')
            all_aliases.add(key)
            entries[raw] = canonical
        normalized[typ] = dict(sorted(entries.items()))
    return dict(sorted(normalized.items()))


def _code_rules(value: Mapping[str, Mapping[str, Any]] | None,
                types: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ContractError('Code rules must map domain types to explicit templates')
    rules = {}
    prefixes = set()
    for typ, rule in value.items():
        if _entity_type(typ) not in types:
            raise ContractError('Code rule references an undeclared domain type')
        if not isinstance(rule, Mapping) or set(rule) != {'prefix', 'min_digits', 'max_digits'}:
            raise ContractError('Code rules require prefix, min_digits and max_digits')
        prefix, minimum, maximum = rule['prefix'], rule['min_digits'], rule['max_digits']
        if not isinstance(prefix, str) or not prefix or not prefix.strip() or '\x00' in prefix:
            raise ContractError('Code prefix must be nonempty literal text')
        if (type(minimum) is not int or type(maximum) is not int
                or minimum < 1 or maximum < minimum):
            raise ContractError('Code digit bounds must be positive and ordered')
        if prefix.casefold() in prefixes:
            raise ContractError('Code prefixes must be unambiguous across types')
        prefixes.add(prefix.casefold())
        rules[typ] = {'prefix': prefix, 'min_digits': minimum, 'max_digits': maximum}
    return dict(sorted(rules.items()))


def _requested_types(settings: Any, available: Mapping[str, Any]) -> set[str]:
    if not isinstance(settings, dict) or set(settings) - {'language', 'entity_types'}:
        raise ContractError('Unknown domain NER settings')
    if not isinstance(settings.get('language', 'en'), str):
        raise ContractError('Domain NER language must be text')
    selected = settings.get('entity_types')
    if selected is None:
        return set(available)
    if (not isinstance(selected, list)
            or any(not isinstance(v, str) or v not in available for v in selected)
            or len(set(selected)) != len(selected)):
        raise ContractError('entity_types must be an ordered, unique list of declared types')
    return set(selected)


class LocalDomainEntityProvider:
    """Deterministic offline candidate recognizer for caller-defined domains.

    Aliases map literal surface forms to stable canonical IDs, including
    synonyms. Optional code rules match a literal prefix and an ASCII decimal
    suffix, with caller-chosen bounds. No implicit taxonomy, model or regex.
    """

    def __init__(self, *, entity_types: Mapping[str, Mapping[str, str]],
                 code_rules: Mapping[str, Mapping[str, Any]] | None = None,
                 case_sensitive: bool = False):
        if type(case_sensitive) is not bool:
            raise ContractError('case_sensitive must be boolean')
        self._types = _taxonomy(entity_types)
        self._rules = _code_rules(code_rules, self._types)
        self._case_sensitive = case_sensitive
        flags = 0 if case_sensitive else re.IGNORECASE
        self._literal_patterns = [
            (typ, surface, canonical, re.compile(r'(?<!\w)' + re.escape(surface) + r'(?!\w)', flags))
            for typ, entries in self._types.items() for surface, canonical in entries.items()
        ]
        self._code_patterns = [
            (typ, spec, re.compile(r'(?<!\w)' + re.escape(spec['prefix']) + r'([0-9]+)(?!\w)', flags))
            for typ, spec in self._rules.items()
        ]

    def describe(self) -> ProviderDescriptor:
        checksum = _json_digest({
            'schema': 'nlp-lab.local-domain-ner-model@1',
            'language': 'en', 'entity_types': self._types, 'code_rules': self._rules,
            'case_sensitive': self._case_sensitive,
            'rules': 'literal-whole-token-and-prefixed-ascii-digits-v1',
            'overlap_policy': 'leftmost-longest-literal-before-code',
        })
        return ProviderDescriptor(
            'nlp-lab.local-domain-ner.en', '1', (DOMAIN_NER_CAPABILITY,),
            EvidenceKind.DETERMINISTIC, execution='local',
            model_id='nlp-lab.en-domain-rule-ner', model_revision='1', model_sha256=checksum,
        )

    def _matches(self, text: str, selected: set[str]) -> list[dict]:
        candidates = []
        for typ, surface, canonical, regex in self._literal_patterns:
            if typ not in selected:
                continue
            for match in regex.finditer(text):
                start, end = match.span()
                candidates.append((start, -(end - start), 0, typ, end, canonical, 'alias'))
        for typ, rule, regex in self._code_patterns:
            if typ not in selected:
                continue
            for match in regex.finditer(text):
                digits = match.group(1)
                if not rule['min_digits'] <= len(digits) <= rule['max_digits']:
                    continue
                start, end = match.span()
                # Canonicalize only the *declared* prefix; preserve digits verbatim.
                canonical = rule['prefix'] + digits
                candidates.append((start, -(end - start), 1, typ, end, canonical, 'code_rule'))
        candidates.sort()
        output = []
        prior_end = 0
        for start, _, _, typ, end, canonical, origin in candidates:
            if start < prior_end:
                continue
            output.append({
                'id': f'domain-entity-{len(output)}', 'start': start, 'end': end,
                'text': text[start:end], 'label': DOMAIN_ENTITY_PREFIX + typ,
                'attributes': {
                    'domain_type': typ, 'canonical_id': canonical,
                    'evidence': origin, 'interpretation': 'deterministic_candidate',
                },
            })
            prior_end = end
        return output

    def analyze(self, request: dict[str, Any]) -> dict[str, Any]:
        if (not isinstance(request, dict) or request.get('schema') != REQUEST_SCHEMA
                or request.get('capability') != DOMAIN_NER_CAPABILITY):
            raise ContractError('Expected NLP-04A domain NER request')
        if request.get('request_sha256') != _json_digest({
                key: value for key, value in request.items() if key != 'request_sha256'}):
            raise ContractError('Domain NER request integrity mismatch')
        settings = request.get('settings')
        selected = _requested_types(settings, self._types)
        records = request.get('records')
        if not isinstance(records, list):
            raise ContractError('Domain NER request records must be a list')
        rows = []
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get('text'), str):
                raise ContractError('Domain NER request contains invalid observed text')
            if settings.get('language', 'en') != 'en':
                annotations, status = [], 'unsupported'
            else:
                annotations = self._matches(record['text'], selected)
                status = 'ok' if annotations else 'no_match'
            row = {'record_id': record['record_id'], 'text_sha256': record['text_sha256'],
                   'status': status, 'annotations': annotations, 'relations': []}
            if status == 'unsupported':
                row['details'] = 'Only explicit language=en is supported'
            rows.append(row)
        return {'schema': RESPONSE_SCHEMA, 'request_sha256': request['request_sha256'],
                'records': rows}


def recognize_domain_entities(corpus: TextCorpus, provider: LinguisticProvider, *,
                              settings: dict | None = None) -> dict:
    """Run only the caller-selected, local provider; preserve original corpus."""
    artifact = analyze_linguistic_corpus(
        corpus, provider, capability=DOMAIN_NER_CAPABILITY, settings=settings)
    return validate_domain_entity_result(artifact, corpus, expected_provider=provider.describe())


def validate_domain_entity_result(artifact: dict, corpus: TextCorpus, *,
                                  expected_provider: ProviderDescriptor | None = None) -> dict:
    """Validate domain annotation structure, not entity accuracy or truth."""
    validate_linguistic_result(artifact, corpus, expected_provider=expected_provider,
                               expected_capability=DOMAIN_NER_CAPABILITY)
    import json
    settings = json.loads(artifact['method']['settings_json'])
    selected = settings.get('entity_types')
    for row in artifact['rows']:
        annotations = row['annotations']
        if annotations is None:
            continue
        if row['relations']:
            raise ContractError('Domain NER cannot emit entity relations')
        if (row['analysis_status'] == 'ok') != bool(annotations):
            if row['analysis_status'] in ('ok', 'no_match'):
                raise ContractError('Domain NER status is inconsistent with entity matches')
        previous_end = 0
        for ann in annotations:
            label = ann['label']
            if not isinstance(label, str) or not label.startswith(DOMAIN_ENTITY_PREFIX):
                raise ContractError('Domain annotations need a domain-prefixed type')
            typ = _entity_type(label[len(DOMAIN_ENTITY_PREFIX):])
            if selected is not None and typ not in selected:
                raise ContractError('Domain entity type not selected for this analysis')
            if ann['start'] < previous_end:
                raise ContractError('Domain entities cannot overlap')
            previous_end = ann['end']
            attrs = ann.get('attributes')
            if (not isinstance(attrs, dict) or set(attrs) != {
                    'domain_type', 'canonical_id', 'evidence', 'interpretation'}
                    or attrs['domain_type'] != typ
                    or attrs['evidence'] not in ('alias', 'code_rule')
                    or attrs['interpretation'] != 'deterministic_candidate'):
                raise ContractError('Invalid domain entity annotation attributes')
            _id(attrs['canonical_id'], 'domain canonical ID')
    return artifact
