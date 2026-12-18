"""NLP-02H: source-bound, non-destructive candidate segmentation review.

A review is a derived artifact; edits are exact source codepoint spans, never
replacement text. Caller-selected batch actions are explicit, not inferred.
"""
from __future__ import annotations

from dataclasses import dataclass
from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .context_segmentation import ContextSegmentationConfig, segment_irregular_corpus

REVIEW_SCHEMA = 'nlp-lab.segmentation-review@1'


@dataclass(frozen=True)
class SpanCorrection:
    record_id: str
    spans: tuple[tuple[int, int], ...]
    note: str = ''

    def __post_init__(self):
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ContractError('Correction requires record_id')
        if not isinstance(self.spans, tuple) or any(
            not isinstance(span, tuple) or len(span) != 2 or
            any(type(n) is not int for n in span) for span in self.spans
        ):
            raise ContractError('Correction spans must be tuples of integer pairs')
        if not isinstance(self.note, str):
            raise ContractError('Correction note must be text')


def inspect_segments(corpus: TextCorpus, *, config: ContextSegmentationConfig = ContextSegmentationConfig(),
                     offset: int = 0, limit: int = 50) -> dict:
    """Read-only paginated inspection; no arbitrary total-record ceiling."""
    if not isinstance(corpus, TextCorpus) or not isinstance(config, ContextSegmentationConfig):
        raise ContractError('Expected corpus and segmentation config')
    if type(offset) is not int or type(limit) is not int or offset < 0 or limit <= 0:
        raise ContractError('offset must be nonnegative and limit positive')
    candidates = segment_irregular_corpus(corpus, config)
    page = candidates['records'][offset:offset + limit]
    return {'schema': 'nlp-lab.segmentation-inspection@1',
            'corpus_sha256': corpus.corpus_sha256,
            'candidate_sha256': candidates['result_sha256'],
            'total': len(candidates['records']), 'offset': offset, 'limit': limit,
            'records': page}


def review_segments(corpus: TextCorpus, *, config: ContextSegmentationConfig = ContextSegmentationConfig(),
                    corrections: tuple[SpanCorrection, ...] = (),
                    accept_record_ids: tuple[str, ...] = (),
                    reject_record_ids: tuple[str, ...] = ()) -> dict:
    """Review candidate records, with optional exact-span manual replacement.

    Unreviewed records retain candidate status. Accepted records retain their
    candidate spans. Rejected records have no approved segments. Corrected
    records have exactly the caller-supplied spans (possibly empty).
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(config, ContextSegmentationConfig):
        raise ContractError('Expected corpus and segmentation config')
    if not isinstance(corrections, tuple) or any(not isinstance(c, SpanCorrection) for c in corrections):
        raise ContractError('corrections must be a tuple of SpanCorrection')
    for ids in (accept_record_ids, reject_record_ids):
        if not isinstance(ids, tuple) or any(not isinstance(i, str) for i in ids):
            raise ContractError('Review IDs must be tuples of strings')
    corrected = {c.record_id: c for c in corrections}
    accepted, rejected = set(accept_record_ids), set(reject_record_ids)
    if len(corrected) != len(corrections) or len(accepted) != len(accept_record_ids) or len(rejected) != len(reject_record_ids):
        raise ContractError('Duplicate record review operation')
    if (set(corrected) & (accepted | rejected)) or (accepted & rejected):
        raise ContractError('Conflicting record review operations')
    records_by_id = {r.record_id: r for r in corpus.records}
    if (set(corrected) | accepted | rejected) - set(records_by_id):
        raise ContractError('Review references unknown or stale record_id')
    candidates = segment_irregular_corpus(corpus, config)
    reviewed = []
    for item in candidates['records']:
        rid = item['record_id']
        source = records_by_id[rid]
        if rid in corrected:
            spans = corrected[rid].spans
            if source.original_text is None and spans:
                raise ContractError('Missing text cannot have correction spans')
            previous_end = -1
            segments = []
            for start, end in spans:
                if start < 0 or end <= start or start < previous_end:
                    raise ContractError('Correction spans must be positive, ordered and nonoverlapping')
                value = source.extract(source.span(start, end))
                segments.append({'index': len(segments), 'start': start, 'end': end,
                                 'text': value, 'interpretation': 'manual_correction'})
                previous_end = end
            status = 'corrected'
            note = corrected[rid].note
        elif rid in rejected:
            segments = []
            status = 'rejected'
            note = ''
        else:
            segments = item['segments']
            status = 'accepted' if rid in accepted else 'pending'
            note = ''
        reviewed.append({'record_id': rid, 'source_status': item['source_status'],
                         'source_text_sha256': item['source_text_sha256'],
                         'review_status': status, 'note': note,
                         'candidate_count': len(item['segments']),
                         'segments': segments, 'diagnostics': item['diagnostics']})
    result = {'schema': REVIEW_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
              'candidate_sha256': candidates['result_sha256'], 'records': reviewed,
              'counts': {state: sum(r['review_status'] == state for r in reviewed)
                         for state in ('pending', 'accepted', 'corrected', 'rejected')}}
    result['result_sha256'] = _json_digest(result)
    return result
