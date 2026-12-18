"""NLP-03G: explicit local persistence and reuse of fitted text models.

A persisted model is a JSON snapshot, never an executable pickle. Loading
validates both the envelope and the original model before transformation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .count_vectorization import MODEL_SCHEMA as COUNT_SCHEMA, _validate_model, transform_count_corpus
from .tfidf import MODEL_SCHEMA as TFIDF_SCHEMA, _validate as _validate_tfidf, transform_tfidf

BUNDLE_SCHEMA = 'nlp-lab.fitted-model-bundle@1'


def validate_fitted_model(model: dict) -> str:
    """Validate a fitted model, including its model-specific checksum."""
    if not isinstance(model, dict):
        raise ContractError('Fitted model must be an object')
    schema = model.get('schema')
    if schema == COUNT_SCHEMA:
        _validate_model(model)
        return 'count'
    if schema == TFIDF_SCHEMA:
        _validate_tfidf(model)
        return 'tfidf'
    raise ContractError('Unsupported fitted model schema')


def bundle_fitted_model(model: dict) -> dict:
    kind = validate_fitted_model(model)
    bundle = {'schema': BUNDLE_SCHEMA, 'model_kind': kind, 'model': model}
    bundle['bundle_sha256'] = _json_digest(bundle)
    return bundle


def unbundle_fitted_model(bundle: dict) -> dict:
    if not isinstance(bundle, dict) or set(bundle) != {'schema', 'model_kind', 'model', 'bundle_sha256'}:
        raise ContractError('Invalid fitted model bundle fields')
    if bundle['schema'] != BUNDLE_SCHEMA:
        raise ContractError('Unsupported fitted model bundle schema')
    if bundle['bundle_sha256'] != _json_digest({k: v for k, v in bundle.items() if k != 'bundle_sha256'}):
        raise ContractError('Fitted model bundle checksum mismatch')
    if validate_fitted_model(bundle['model']) != bundle['model_kind']:
        raise ContractError('Fitted model kind mismatch')
    return bundle['model']


def save_fitted_model(path: str | Path, model: dict, *, overwrite: bool = False) -> Path:
    """Explicit local-only atomic save. Never overwrites unless requested."""
    bundle = bundle_fitted_model(model)
    target = Path(path).expanduser()
    if not target.parent.is_dir():
        raise FileNotFoundError(f'Model directory does not exist: {target.parent}')
    if target.exists() and not overwrite:
        raise FileExistsError(f'Model already exists: {target}')
    content = json.dumps(bundle, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n'
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent, prefix='.nlp-model-', suffix='.tmp', delete=False) as f:
            temporary = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            # Exclusive hard link avoids racing another writer for the target.
            os.link(temporary, target)
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_fitted_model(path: str | Path) -> dict:
    """Load and verify a local JSON model; no executable deserialization."""
    with Path(path).expanduser().open('r', encoding='utf-8') as f:
        try:
            bundle = json.load(f, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'Nonfinite JSON number: {value}')))
        except (ValueError, TypeError) as exc:
            raise ContractError('Invalid fitted model JSON') from exc
    return unbundle_fitted_model(bundle)


def transform_with_fitted_model(corpus: TextCorpus, model: dict) -> dict:
    """Transform new records using the frozen training vocabulary and weights."""
    kind = validate_fitted_model(model)
    if not isinstance(corpus, TextCorpus):
        raise ContractError('Expected TextCorpus')
    return transform_count_corpus(corpus, model) if kind == 'count' else transform_tfidf(corpus, model)
