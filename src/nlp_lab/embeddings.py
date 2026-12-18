"""NLP-03H: explicitly supplied, offline word-vector embedding provider.

No automatic pretrained model downloads, remote calls, or inferred semantic quality.
Sentence and document vectors use deterministic mean pooling of matched words.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Mapping

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .tokenization import TokenizationConfig, tokenize_text

MODEL_SCHEMA = 'nlp-lab.local-word-embedding@1'
RESULT_SCHEMA = 'nlp-lab.local-embedding-matrix@1'


def _check_vector(vector, width=None):
    if not isinstance(vector, (tuple, list)) or not vector:
        raise ContractError('Embedding vector must be nonempty')
    if width is not None and len(vector) != width:
        raise ContractError('Embedding dimension mismatch')
    if any(type(x) not in (int, float) or not isfinite(x) for x in vector):
        raise ContractError('Embedding values must be finite real numbers')
    return [float(x) for x in vector]


@dataclass(frozen=True)
class LocalWordEmbeddingProvider:
    """Caller-supplied word vectors; never acquires resources itself."""
    vectors: Mapping[str, tuple[float, ...] | list[float]]
    casefold: bool = True

    def __post_init__(self):
        if type(self.casefold) is not bool or not isinstance(self.vectors, Mapping) or not self.vectors:
            raise ContractError('Nonempty word-vector mapping and boolean casefold required')
        clean = {}
        width = None
        for term, vector in self.vectors.items():
            if not isinstance(term, str) or not term or term != term.strip():
                raise ContractError('Embedding terms must be nonempty trimmed strings')
            key = term.casefold() if self.casefold else term
            if key in clean:
                raise ContractError('Duplicate normalized embedding term')
            value = _check_vector(vector, width)
            width = len(value)
            clean[key] = tuple(value)
        object.__setattr__(self, 'vectors', clean)

    @property
    def dimensions(self):
        return len(next(iter(self.vectors.values())))

    def descriptor(self):
        result = {'schema': MODEL_SCHEMA, 'dimensions': self.dimensions,
                  'casefold': self.casefold, 'vectors': {key: list(self.vectors[key]) for key in sorted(self.vectors)}}
        result['model_sha256'] = _json_digest(result)
        return result

    def word(self, text: str):
        if not isinstance(text, str):
            raise ContractError('Word input must be text')
        return list(self.vectors.get(text.casefold() if self.casefold else text, ())) or None


def _tokens(text):
    return tokenize_text(text, TokenizationConfig(level='word'))


def embed_text(text: str, provider: LocalWordEmbeddingProvider, *, level='document', normalize=False):
    """Return observed token coverage and mean-pooled vectors.

    Sentence splitting is the existing heuristic tokenizer. Word mode returns
    individual matched word vectors; sentence/document modes return pooled rows.
    """
    if not isinstance(text, str) or not isinstance(provider, LocalWordEmbeddingProvider):
        raise ContractError('Expected text and local embedding provider')
    if level not in ('word', 'sentence', 'document') or type(normalize) is not bool:
        raise ContractError('Invalid embedding level or normalization option')
    units = (_tokens(text) if level == 'word' else
             tokenize_text(text, TokenizationConfig(level='sentence')) if level == 'sentence' else
             [{'text': text, 'start': 0, 'end': len(text)}])
    output = []
    for unit in units:
        tokens = [unit] if level == 'word' else _tokens(unit['text'])
        matched = [provider.word(token['text']) for token in tokens]
        found = [vector for vector in matched if vector is not None]
        vector = None
        if found:
            vector = [sum(v[i] for v in found) / len(found) for i in range(provider.dimensions)]
            if normalize:
                norm = sqrt(sum(v * v for v in vector))
                if norm:
                    vector = [v / norm for v in vector]
        output.append({'start': unit['start'], 'end': unit['end'],
                       'vector': vector, 'matched_tokens': len(found),
                       'total_tokens': len(tokens)})
    return output


def embed_corpus(corpus: TextCorpus, provider: LocalWordEmbeddingProvider, *, level='document', normalize=False):
    """Produce a revision-pinned dense embedding artifact with nullable rows.

    For sentence/word modes each record contains a list of units, not a single
    rectangular row. No unrequested source files are read or written.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(provider, LocalWordEmbeddingProvider):
        raise ContractError('Expected corpus and local provider')
    if level not in ('word', 'sentence', 'document') or type(normalize) is not bool:
        raise ContractError('Invalid embedding configuration')
    rows = []
    for record in corpus.records:
        units = None if record.original_text is None else embed_text(record.original_text, provider, level=level, normalize=normalize)
        rows.append({'record_id': record.record_id, 'status': record.status.value,
                     'text_sha256': record.text_sha256, 'units': units})
    result = {'schema': RESULT_SCHEMA, 'corpus_id': corpus.corpus_id,
              'corpus_sha256': corpus.corpus_sha256,
              'selection_sha256': corpus.selection.selection_sha256 if corpus.selection else None,
              'provider_sha256': provider.descriptor()['model_sha256'],
              'dimensions': provider.dimensions, 'level': level,
              'normalize': normalize, 'rows': rows}
    result['result_sha256'] = _json_digest(result)
    return result
