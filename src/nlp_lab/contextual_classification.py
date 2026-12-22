"""Local, source-linked lexicon and context classification (NLP-05E).

Scores are configurable rule evidence, not calibrated probabilities.
"""
from dataclasses import asdict, dataclass
from math import isfinite
import re
import json

from .contracts import ContractError, _id, _json_digest
from .corpus import TextCorpus

_TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)


def _phrase(value):
    return tuple(m.group().casefold() for m in _TOKEN.finditer(value))


@dataclass(frozen=True)
class ContextCue:
    phrase: str
    label: str
    weight: float = 1.0
    kind: str = 'context'

    def __post_init__(self):
        _id(self.label, 'cue label')
        if (not isinstance(self.phrase, str) or not _phrase(self.phrase)
                or type(self.weight) not in (int, float) or not isfinite(self.weight)
                or self.kind not in ('sentiment', 'context')):
            raise ContractError('Invalid context cue')


@dataclass(frozen=True)
class ContextConfig:
    cues: tuple[ContextCue, ...]
    sentiment_inverses: tuple[tuple[str, str], ...] = ()
    negators: tuple[str, ...] = ('not', 'no', 'never')
    modifiers: tuple[tuple[str, float], ...] = (('very', 1.5), ('slightly', 0.5))
    preceding_tokens: int = 3
    minimum_score: float = 0.0
    tie_tolerance: float = 1e-9

    def __post_init__(self):
        if (not isinstance(self.cues, tuple) or not self.cues
                or any(not isinstance(c, ContextCue) for c in self.cues)
                or len({_phrase(c.phrase) for c in self.cues}) != len(self.cues)):
            raise ContractError('Provide distinct cue phrases')
        if (not isinstance(self.sentiment_inverses, tuple)
                or any(not isinstance(p, tuple) or len(p) != 2
                       or any(type(x) is not str for x in p) or p[0] == p[1]
                       for p in self.sentiment_inverses)):
            raise ContractError('Invalid sentiment inverse mapping')
        inverse = dict(self.sentiment_inverses)
        sentiment_labels = {c.label for c in self.cues if c.kind == 'sentiment'}
        if (len(inverse) != len(self.sentiment_inverses)
                or any(inverse.get(v) != k or k not in sentiment_labels or v not in sentiment_labels
                       for k, v in inverse.items())
                or any(c.kind == 'sentiment' and (c.label not in inverse or c.weight <= 0)
                       for c in self.cues)):
            raise ContractError('Sentiment cues require positive weights and paired inverse labels')
        if (not isinstance(self.negators, tuple) or not isinstance(self.modifiers, tuple)
                or any(not isinstance(n, str) or len(_phrase(n)) != 1 for n in self.negators)
                or any(not isinstance(m, tuple) or len(m) != 2 or not isinstance(m[0], str)
                       or len(_phrase(m[0])) != 1 or type(m[1]) not in (int, float)
                       or not isfinite(m[1]) or m[1] <= 0 for m in self.modifiers)
                or len({_phrase(m[0]) for m in self.modifiers}) != len(self.modifiers)
                or {_phrase(n) for n in self.negators} & {_phrase(m[0]) for m in self.modifiers}
                or type(self.preceding_tokens) is not int or self.preceding_tokens < 0
                or any(type(v) not in (int, float) or not isfinite(v) or v < 0
                       for v in (self.minimum_score, self.tie_tolerance))):
            raise ContractError('Invalid context rules')


def classify_context(corpus, config):
    """Classify each original record using explicit local rules.

    Longest matching cue wins at each token. Sentiment cue weights are
    negated by odd negator counts within the preceding punctuation-bounded
    window. Modifiers multiply those weights. Context cues remain unchanged.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(config, ContextConfig):
        raise ContractError('Expected corpus and context configuration')
    cues = sorted(((_phrase(c.phrase), c) for c in config.cues),
                  key=lambda pair: (-len(pair[0]), pair[0]))
    inverses = dict(config.sentiment_inverses)
    negators = {_phrase(n)[0] for n in config.negators}
    modifiers = {_phrase(n)[0]: v for n, v in config.modifiers}
    labels = sorted({c.label for c in config.cues})
    rows = []
    for record in corpus.records:
        text = record.original_text
        evidence, scores = [], {label: 0.0 for label in labels}
        if text is None or text == '':
            rows.append({'record_id': record.record_id, 'text_sha256': record.text_sha256,
                         'state': record.status.value, 'label': None,
                         'scores': scores, 'evidence': evidence})
            continue
        matches = list(_TOKEN.finditer(text))
        tokens = [m.group().casefold() for m in matches]
        i = 0
        while i < len(tokens):
            found = next(((phrase, cue) for phrase, cue in cues
                          if tuple(tokens[i:i + len(phrase)]) == phrase), None)
            if found is None:
                i += 1
                continue
            phrase, cue = found
            start = max(0, i - config.preceding_tokens)
            for j in range(i - 1, start - 1, -1):
                if not any(ch.isalnum() or ch == '_' for ch in tokens[j]):
                    start = j + 1
                    break
            preceding = tokens[start:i]
            negation_count = sum(t in negators for t in preceding) if cue.kind == 'sentiment' else 0
            multiplier = 1.0
            if cue.kind == 'sentiment':
                for t in preceding:
                    multiplier *= modifiers.get(t, 1.0)
            label = inverses[cue.label] if negation_count % 2 else cue.label
            value = cue.weight * multiplier
            if not isfinite(value) or not isfinite(scores[label] + value):
                raise ContractError('Context score overflow')
            scores[label] += value
            end = i + len(phrase)
            a, b = matches[i].start(), matches[end - 1].end()
            record.span(a, b)
            evidence.append({'start': a, 'end': b, 'text': text[a:b],
                             'label': label, 'cue_label': cue.label, 'kind': cue.kind, 'weight': cue.weight,
                             'negation_count': negation_count, 'multiplier': multiplier,
                             'score': value})
            i = end
        ranked = sorted(scores, key=lambda label: (-scores[label], label))
        best = scores[ranked[0]]
        tied = [label for label in ranked if abs(scores[label] - best) <= config.tie_tolerance]
        state = ('no_evidence' if not evidence else 'below_threshold' if best <= config.minimum_score
                 else 'ambiguous' if len(tied) > 1 else 'classified')
        rows.append({'record_id': record.record_id, 'text_sha256': record.text_sha256,
                     'state': state, 'label': ranked[0] if state == 'classified' else None,
                     'scores': scores, 'evidence': evidence})
    body = {'schema': 'nlp-lab.context-classification@1', 'corpus_sha256': corpus.corpus_sha256,
            'config': json.loads(json.dumps(asdict(config))), 'rows': rows}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_context_classification(artifact, corpus, config):
    if artifact != classify_context(corpus, config):
        raise ContractError('Context classification differs from source or rules')
    return artifact
