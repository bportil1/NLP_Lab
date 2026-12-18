"""Deterministic, non-destructive Unicode/text cleaning (NLP-02A).

No tokenization, action segmentation, automatic language inference, or I/O.
The original source records are immutable and always remain the authority.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import unicodedata

from .contracts import ContractError, ResultStatus, _json_digest
from .corpus import TextCorpus

NORMALIZATION_SCHEMA = 'nlp-lab.normalization@1'


@dataclass(frozen=True)
class NormalizationConfig:
    unicode_form: str | None = None
    case: str = 'preserve'
    newline: str = 'preserve'
    whitespace: str = 'preserve'
    strip_edges: bool = False
    remove_control_characters: bool = False

    def __post_init__(self):
        if self.unicode_form not in (None, 'NFC', 'NFD', 'NFKC', 'NFKD'):
            raise ContractError('Invalid Unicode normalization form')
        if self.case not in ('preserve', 'lower', 'upper', 'casefold'):
            raise ContractError('Invalid case transformation')
        if self.newline not in ('preserve', 'lf'):
            raise ContractError('Invalid newline transformation')
        if self.whitespace not in ('preserve', 'collapse_horizontal', 'collapse_all'):
            raise ContractError('Invalid whitespace transformation')
        for key in ('strip_edges', 'remove_control_characters'):
            if type(getattr(self, key)) is not bool:
                raise ContractError(f'{key} must be a boolean')


def normalize_text(text: str, config: NormalizationConfig) -> str:
    """Apply an explicitly configured, ordered transformation to a string."""
    if not isinstance(text, str) or not isinstance(config, NormalizationConfig):
        raise ContractError('Expected text and NormalizationConfig')
    if config.unicode_form:
        text = unicodedata.normalize(config.unicode_form, text)
    if config.case == 'lower':
        text = text.lower()
    elif config.case == 'upper':
        text = text.upper()
    elif config.case == 'casefold':
        text = text.casefold()
    if config.newline == 'lf':
        text = text.replace('\r\n', '\n').replace('\r', '\n')
    if config.remove_control_characters:
        # Preserve tabs and newlines unless a separate whitespace operation changes them.
        text = ''.join(c for c in text if c in '\t\n\r' or unicodedata.category(c) != 'Cc')
    if config.whitespace == 'collapse_horizontal':
        import re
        text = re.sub(r'[^\S\r\n]+', ' ', text)
    elif config.whitespace == 'collapse_all':
        text = ' '.join(text.split())
    if config.strip_edges:
        text = text.strip()
    return text


def normalize_corpus(corpus: TextCorpus, config: NormalizationConfig) -> dict:
    """Detached JSON-compatible view, preserving source record IDs and states.

    An observed nonempty source can normalize to empty; this is a derived state,
    never a rewrite of the source state. No offset alignment is claimed.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(config, NormalizationConfig):
        raise ContractError('Expected canonical TextCorpus and NormalizationConfig')
    entries = []
    for record in corpus.records:
        original = record.original_text
        derived = None if original is None else normalize_text(original, config)
        entries.append({
            'record_id': record.record_id,
            'source_status': record.status.value,
            'source_text_sha256': record.text_sha256,
            'derived_text': derived,
            'derived_status': record.status.value if derived is None else ('empty' if derived == '' else 'ok'),
            'derived_text_sha256': None if derived is None else sha256(derived.encode('utf-8')).hexdigest(),
            'changed': derived != original,
        })
    result = {'schema': NORMALIZATION_SCHEMA, 'corpus_sha256': corpus.corpus_sha256,
              'config': asdict(config), 'config_sha256': _json_digest(asdict(config)),
              'records': entries}
    result['result_sha256'] = _json_digest(result)
    return result
