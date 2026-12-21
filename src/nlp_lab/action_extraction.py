"""NLP-07B: conservative, offline action *candidate* extraction.

Explicit caller-supplied action vocabulary + NLP-02E quote/bracket-aware
segmentation. No verified actions, execution order, objects, conditions,
outcomes or activity states are inferred. All spans address original text.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re

from .context_segmentation import ContextSegmentationConfig, segment_irregular_text
from .contracts import ContractError, EvidenceKind, ResultStatus, _json_digest
from .corpus import TextCorpus
from .procedures import action_for_span, build_procedural_artifact, empty_procedure_row

EXTRACTION_SCHEMA = 'nlp-lab.action-extraction-inspection@1'
EXTRACTOR_ID = 'nlp-lab.local-action-candidates'
EXTRACTOR_REVISION = '1'
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_LEADING_MARKER = re.compile(r'(?:\d+[.)]|[-*•])(?=\s)')
# These are syntactic introductory words only; they do not establish polarity,
# modality, activity, or whether an action actually took place.
_INTRO = frozenset({'please', 'then', 'next', 'do', 'not', "don't", 'never',
                    'must', 'should', 'may', 'could', 'can', 'will', 'would',
                    'to', 'try', 'attempt', 'attempted'})
_CLOSE = {'(': ')', '[': ']', '{': '}'}


@dataclass(frozen=True)
class ActionExtractionConfig:
    """An explicit, versioned vocabulary; never infer a language or download it.

    `anywhere` is deliberately marked ambiguous for non-leading matches.
    Commas split only when the next clause starts with a declared action verb
    after optional introductory words. Unrecognized clauses are retained in
    the companion inspection artifact, not asserted as actions.
    """
    action_verbs: tuple[str, ...]
    split_semicolons: bool = True
    split_newlines: bool = True
    split_conjunctions: bool = True
    split_verb_commas: bool = True
    strict_context: bool = False
    match_policy: str = 'leading'  # 'leading' or 'anywhere'

    def __post_init__(self):
        if (not isinstance(self.action_verbs, tuple) or not self.action_verbs
                or any(type(verb) is not str or not _WORD.fullmatch(verb)
                       for verb in self.action_verbs)):
            raise ContractError('action_verbs must be a nonempty tuple of single Unicode words')
        folded = [verb.casefold() for verb in self.action_verbs]
        if len(set(folded)) != len(folded):
            raise ContractError('Duplicate casefolded action verb')
        if any(type(getattr(self, key)) is not bool for key in (
                'split_semicolons', 'split_newlines', 'split_conjunctions',
                'split_verb_commas', 'strict_context')):
            raise ContractError('Segmentation switches must be booleans')
        if self.match_policy not in ('leading', 'anywhere'):
            raise ContractError('match_policy must be leading or anywhere')


def _strip_marker(text: str, start: int, end: int) -> int:
    """Skip a list marker only if immediately followed by whitespace."""
    while start < end and text[start].isspace():
        start += 1
    match = _LEADING_MARKER.match(text, start, end)
    if match:
        start = match.end()
        while start < end and text[start].isspace():
            start += 1
    return start


def _verb_match(text: str, start: int, end: int, verbs: frozenset[str], policy: str):
    """Return (recognized verb, non-leading inference) or (None, False)."""
    start = _strip_marker(text, start, end)
    seen_content = False
    for token in _WORD.finditer(text, start, end):
        word = token.group().casefold()
        if word in verbs:
            return word, seen_content
        if word in _INTRO and not seen_content:
            continue
        if policy == 'leading':
            return None, False
        seen_content = True
    return None, False


def _comma_boundaries(text: str, start: int, end: int, verbs: frozenset[str]):
    """Single pass over a segmented clause, respecting quoted/nested context.

    The upstream NLP-02E segmenter protects semicolons/newlines and reports
    unbalanced contexts. This scanner only adds optional verb-led commas.
    """
    quote = None
    stack: list[str] = []
    escaped = False
    index = start
    while index < end:
        char = text[index]
        if escaped:
            escaped = False
        elif char == '\\':
            escaped = True
        elif quote is not None:
            if char == quote:
                if index + 1 < end and text[index + 1] == quote:
                    index += 1
                else:
                    quote = None
        elif char == "'" and index > start and index + 1 < end and text[index - 1].isalpha() and text[index + 1].isalpha():
            pass  # Word-internal apostrophe, not a quote boundary.
        elif char in ('"', "'"):
            quote = char
        elif char in _CLOSE:
            stack.append(_CLOSE[char])
        elif char in _CLOSE.values():
            if stack and char == stack[-1]:
                stack.pop()
        elif char == ',' and not stack:
            # Only an explicit next verb can turn a comma into a boundary.
            verb, inferred = _verb_match(text, index + 1, end, verbs, 'leading')
            if verb is not None and not inferred:
                yield index
        index += 1


def _split_commas(text: str, segment: dict, verbs: frozenset[str], enabled: bool):
    start, end = segment['start'], segment['end']
    boundaries = list(_comma_boundaries(text, start, end, verbs)) if enabled else []
    cursor = start
    for boundary in boundaries:
        a, b = cursor, boundary
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            yield a, b, 'verb_led_comma'
        cursor = boundary + 1
    a, b = cursor, end
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    if segment['boundary_after'] == 'verb_led_conjunction':
        # NLP-02E may split at 'then' after a comma. The comma is then
        # boundary punctuation, not part of the preceding candidate.
        while b > a and (text[b - 1].isspace() or text[b - 1] == ','):
            b -= 1
    if a < b:
        yield a, b, segment['boundary_after']


def _extract(corpus: TextCorpus, config: ActionExtractionConfig):
    if not isinstance(corpus, TextCorpus) or not isinstance(config, ActionExtractionConfig):
        raise ContractError('Expected original TextCorpus and ActionExtractionConfig')
    verbs = frozenset(verb.casefold() for verb in config.action_verbs)
    segment_config = ContextSegmentationConfig(
        action_verbs=config.action_verbs,
        split_semicolons=config.split_semicolons,
        split_newlines=config.split_newlines,
        split_conjunctions=config.split_conjunctions,
        strict_context=config.strict_context,
    )
    rows = []
    inspected = []
    for record in corpus.records:
        row = empty_procedure_row(record)
        traces = []
        diagnostics = []
        ambiguous = False
        if record.status == ResultStatus.OK:
            result = segment_irregular_text(record.original_text, segment_config)
            diagnostics = result['diagnostics']
            ambiguous = bool(diagnostics)
            for segment in result['segments']:
                for start, end, boundary in _split_commas(record.original_text, segment,
                                                          verbs, config.split_verb_commas):
                    match, nonleading = _verb_match(record.original_text, start, end,
                                                    verbs, config.match_policy)
                    # The original span is never normalized, trimmed beyond outer
                    # whitespace or made into a purported verified action.
                    status = 'candidate' if match is not None else 'unmatched'
                    if match is not None:
                        action = action_for_span(record, _strip_marker(record.original_text, start, end), end,
                            occurrence_key='NLP-07B-local-v1',
                            evidence_kind=EvidenceKind.DETERMINISTIC)
                        row['actions'].append(action)
                    else:
                        ambiguous = True
                    if nonleading:
                        ambiguous = True
                    traces.append({'start': start, 'end': end,
                                   'text': record.original_text[start:end],
                                   'status': status, 'matched_verb': match,
                                   'nonleading_match': nonleading,
                                   'boundary_after': boundary,
                                   'action_id': action['id'] if match else None})
            row['analysis_status'] = ('ambiguous' if ambiguous else
                                      'ok' if row['actions'] else 'no_match')
            # An unmatched-only record has no *recognized* action; preserve its
            # unmatched clauses in inspection instead of implying their absence.
            if not row['actions'] and traces and not diagnostics:
                row['analysis_status'] = 'no_match'
        rows.append(row)
        inspected.append({'record_id': record.record_id,
                          'source_status': record.status.value,
                          'source_text_sha256': record.text_sha256,
                          'analysis_status': row['analysis_status'],
                          'segments': traces, 'diagnostics': diagnostics})
    config_data = {**asdict(config), 'action_verbs': list(config.action_verbs)}
    settings = {'config': config_data, 'segmentation_schema': 'nlp-lab.context-segments@1',
                'matcher_revision': EXTRACTOR_REVISION}
    artifact = build_procedural_artifact(
        corpus, rows, producer_id=EXTRACTOR_ID,
        producer_revision=EXTRACTOR_REVISION,
        evidence_kind=EvidenceKind.DETERMINISTIC, settings=settings)
    inspection = {'schema': EXTRACTION_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
                  'procedural_sha256': artifact['result_sha256'],
                  'config': config_data,
                  'config_sha256': _json_digest(config_data),
                  'records': inspected}
    inspection['result_sha256'] = _json_digest(inspection)
    return artifact, inspection


def extract_action_candidates(corpus: TextCorpus, config: ActionExtractionConfig) -> dict:
    """Return validated NLP-07A procedural artifact; no source mutation."""
    return _extract(corpus, config)[0]


def inspect_action_candidates(corpus: TextCorpus, config: ActionExtractionConfig) -> dict:
    """Return separate source-aligned matched/unmatched spans and diagnostics."""
    return _extract(corpus, config)[1]
