"""NLP-03J: explicit, revision-bound numerical feature export for ML_Lab.

The original ML_Lab export is decoded through PAH_Shared. Features are joined
by original matrix row ID, never by observation order or inferred text. The
result is a typed, complete Shared exchange payload that ML_Lab's existing
read-only decoder can consume. NLP_Lab neither registers nor activates a
foreign dataset; owner publication remains a separate, authorized operation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from math import isfinite
from pathlib import Path

from .contracts import ContractError, TextCellRef, _id, _ids, _json, _json_digest
from .corpus import TextCorpus
from .embeddings import RESULT_SCHEMA as EMBEDDING_SCHEMA
from .ingestion import _decode_matrix_payload
from .ml_transfer import MLMatrixTransfer
from .representation_inspection import _check_embedding
from .representations import validate_representation, DENSE_SCHEMA

FEATURE_SCHEMA = 'nlp-lab.ml-feature-transfer@1'


@dataclass(frozen=True)
class MLFeatureTransfer:
    """Detached, source-bound read-only transfer and its audit manifest."""
    _payload_json: str = field(repr=False)
    _manifest_json: str = field(repr=False)

    def payload(self) -> dict:
        return json.loads(self._payload_json)

    def manifest(self) -> dict:
        return json.loads(self._manifest_json)

    def verify(self) -> dict:
        """Recheck bundle and typed rows using PAH_Shared, without any writes."""
        transfer = self.manifest()
        if transfer.get('schema') != FEATURE_SCHEMA or transfer.get('result_sha256') != _json_digest(
                {k: v for k, v in transfer.items() if k != 'result_sha256'}):
            raise ContractError('Feature transfer provenance checksum mismatch')
        payload = self.payload()
        if payload.get('schema') != transfer.get('exchange_schema') or not isinstance(payload.get('manifest'), dict):
            raise ContractError('Feature transfer exchange schema mismatch')
        if _json_digest(payload['manifest']) != transfer.get('exchange_manifest_sha256'):
            raise ContractError('Feature exchange manifest changed')
        from hashlib import sha256
        if sha256(payload['text'].encode('utf-8')).hexdigest() != transfer.get('exchange_text_sha256'):
            raise ContractError('Feature export content changed')
        decoded = _decode_matrix_payload(payload)
        if [r['id'] for r in decoded['rows']] != transfer['source_row_ids']:
            raise ContractError('Feature export row identities changed')
        if [c['id'] for c in decoded['columns']] != transfer['export_column_ids']:
            raise ContractError('Feature export column identities changed')
        return decoded


def _numeric_features(value: dict):
    """Validate and iterate rows without ever densifying the source representation."""
    if not isinstance(value, dict):
        raise ContractError('Expected numerical or document embedding artifact')
    if value.get('schema') == EMBEDDING_SCHEMA:
        _check_embedding(value)
        if value['level'] != 'document':
            raise ContractError('Only one document embedding per text cell can form rectangular features')
        width = value['dimensions']
        def entries(row):
            units = row['units']
            if units is None:
                return None, 'missing'
            if len(units) != 1:
                raise ContractError('Document embedding requires one unit per observed record')
            vector = units[0]['vector']
            return (None, 'unavailable') if vector is None else (list(enumerate(vector)), 'observed')
    else:
        validate_representation(value)
        width = value['shape'][1]
        def entries(row):
            raw = row['entries']
            if raw is None:
                return None, 'missing'
            if value['schema'] == DENSE_SCHEMA:
                return list(enumerate(raw)), 'observed'
            return raw, 'observed'
    if width == 0:
        raise ContractError('Representation has no numerical features to export')
    return width, entries


def feature_labels_from_fitted_model(model: dict, representation: dict) -> list[str]:
    """Use verified fitted vocabulary terms as human-readable feature labels.

    Numeric column IDs remain opaque and revision-scoped even when labels are
    reused across models. Does not attempt to infer names for generic features.
    """
    if not isinstance(representation, dict) or not isinstance(model, dict):
        raise ContractError('Fitted model and matching numerical representation required')
    if representation.get('model_sha256') != model.get('model_sha256'):
        raise ContractError('Fitted model does not match representation model revision')
    from .count_vectorization import MODEL_SCHEMA as COUNT_MODEL, _validate_model
    from .tfidf import MODEL_SCHEMA as TFIDF_MODEL, _validate as validate_tfidf
    if model.get('schema') == COUNT_MODEL:
        _validate_model(model)
    elif model.get('schema') == TFIDF_MODEL:
        validate_tfidf(model)
    else:
        raise ContractError('Only fitted count and TF-IDF vocabularies have lexical feature labels')
    validate_representation(representation)
    labels = [entry['term'] for entry in model['terms']]
    if len(labels) != representation['shape'][1]:
        raise ContractError('Fitted model vocabulary width differs from representation')
    return labels


def build_ml_feature_transfer(source: MLMatrixTransfer, corpus: TextCorpus, representation: dict, *,
                              text_column_id: str, feature_prefix: str = 'nlp',
                              feature_labels=None, format: str = 'tsv',
                              max_materialized_cells: int | None = None) -> MLFeatureTransfer:
    """Export validated numeric representation features to a source-bound matrix."""
    return _build_ml_feature_transfer(source, corpus, representation, text_column_id=text_column_id,
        feature_prefix=feature_prefix, feature_labels=feature_labels, format=format,
        max_materialized_cells=max_materialized_cells)


def _build_ml_feature_transfer(source, corpus, representation, *, text_column_id,
                               feature_prefix, feature_labels, format, max_materialized_cells,
                               action_context=None) -> MLFeatureTransfer:
    """Rejoin derived features to the *original* ML_Lab matrix by stable row ID.

    One explicitly chosen text column contributes at most one feature row per
    original matrix row. Other source rows are preserved with absent derived
    cells, while null input and unavailable embedding vectors get explicit nulls.
    A representation of a different corpus revision or differing record set is
    refused, even if its shapes happen to agree.
    """
    if not isinstance(source, MLMatrixTransfer) or not isinstance(corpus, TextCorpus) or corpus.selection is None:
        raise ContractError('An original ML_Lab transfer and bound matrix text corpus are required')
    if source.binding != corpus.selection.binding:
        raise ContractError('ML_Lab source export revision or binding differs from corpus')
    text_column_id = _id(text_column_id, 'text_column_id')
    if text_column_id not in corpus.selection.column_ids:
        raise ContractError('Choose an explicitly selected source text column')
    if not isinstance(feature_prefix, str) or not feature_prefix.strip() or '\x00' in feature_prefix:
        raise ContractError('Feature prefix must be nonempty text without NUL')
    if format not in ('csv', 'tsv'):
        raise ContractError('Feature export format must be csv or tsv')
    if max_materialized_cells is not None and (type(max_materialized_cells) is not int or max_materialized_cells < 0):
        raise ContractError('Materialization budget must be nonnegative or null')
    if action_context is None:
        width, feature_entries = _numeric_features(representation)
        rows = representation['rows']
    else:
        from .action_matrix import validate_action_matrix
        procedural, config = action_context
        validate_action_matrix(representation, corpus, procedural, config)
        width = len(representation['features'])
        if not width:
            raise ContractError('Action feature export requires at least one feature')
        feature_labels = [f['label'] for f in representation['features']]
        rows = [{'record_id': r['record_id'], 'status': r['source_status'],
                 'text_sha256': r['source_text_sha256'], 'entries': r['entries'],
                 'feature_state': r['status']} for r in representation['rows']]
        def feature_entries(row):
            return row['entries'], row['feature_state']
    if (representation.get('corpus_id', corpus.corpus_id if action_context is not None else None) != corpus.corpus_id or
        representation.get('corpus_sha256') != corpus.corpus_sha256 or
        representation.get('selection_sha256') != corpus.selection.selection_sha256):
        raise ContractError('Representation is not pinned to this corpus and selected source revision')
    record_ids = [r.record_id for r in corpus.records]
    if len(rows) != len(record_ids) or {r['record_id'] for r in rows} != set(record_ids):
        raise ContractError('Representation record IDs do not exactly match corpus')
    by_record = {r['record_id']: r for r in rows}
    for record in corpus.records:
        item = by_record[record.record_id]
        if item.get('text_sha256') != record.text_sha256 or item.get('status') != record.status.value:
            raise ContractError('Representation text or missingness differs from original record')
    # Verify every selected original cell against the decoded, authenticated-by-binding
    # source envelope. This prevents forged corpus text or swapped row identities.
    expected = source.workspace.materialize(
        {'source': source.workspace.profile()['source'], 'column_ids': list(corpus.selection.column_ids)},
        corpus_id=corpus.corpus_id, row_ids=list(corpus.selection.row_ids))
    if expected.records != corpus.records:
        raise ContractError('Corpus records differ from original ML_Lab source values')
    payload = source.payload()
    original = _decode_matrix_payload(payload)
    original_columns = original['columns']
    original_ids = {c['id'] for c in original_columns}
    original_titles = {c['title'] for c in original_columns}
    if feature_labels is None:
        labels = [str(i) for i in range(width)]
    else:
        labels = list(_ids(feature_labels, 'feature_labels'))
        if len(labels) != width:
            raise ContractError('Feature label count does not match representation dimensions')
    if len(set(labels)) != width:
        raise ContractError('Feature labels must be unique')
    fingerprint = _json_digest({'schema': FEATURE_SCHEMA, 'input_binding': asdict(source.binding),
        'corpus_sha256': corpus.corpus_sha256, 'representation_sha256': representation['result_sha256'],
        'text_column_id': text_column_id, 'feature_prefix': feature_prefix,
        'feature_labels': labels})
    new_columns = []
    for i, label in enumerate(labels):
        cid = f'nlp:{fingerprint}:{i}'
        title = f'{feature_prefix}_{label}'
        if len(cid) > 256 or cid in original_ids or title in original_titles:
            raise ContractError('Feature column ID or title conflicts with the original source')
        new_columns.append({'id': cid, 'title': title, 'kind': 'number', 'visible': True,
                            'statistical_type': 'continuous'})
        original_titles.add(title)
    if max_materialized_cells is not None and len(original['rows']) * width > max_materialized_cells:
        raise ContractError('Feature export exceeds caller-selected materialization budget')
    selected = {}
    for record in corpus.records:
        ref = record.reference
        if not isinstance(ref, TextCellRef) or ref.column_id != text_column_id:
            continue
        if ref.row_id in selected:
            raise ContractError('Multiple text records would map to one feature row')
        selected[ref.row_id] = by_record[record.record_id]
    original_row_ids = [r['id'] for r in original['rows']]
    if not set(selected).issubset(original_row_ids):
        raise ContractError('Representation refers to row IDs absent from source')
    joined_rows, states = [], []
    for row in original['rows']:
        rid = row['id']
        values = dict(row['values'])
        item = selected.get(rid)
        state = 'not_selected'
        if item is not None:
            entries, state = feature_entries(item)
            if state in ('observed', 'partial'):
                # Materializing a final wide matrix is explicit. Sparse *absent*
                # entries represent zero, not null or missing data.
                dense = [0] * width
                for i, number in entries:
                    if type(i) is not int or not 0 <= i < width or type(number) not in (int, float) or not isfinite(number) or (type(number) is int and abs(number) > 2**53 - 1):
                        raise ContractError('Feature value cannot be represented by Shared numeric cells')
                    dense[i] = number
                values.update({c['id']: dense[i] for i, c in enumerate(new_columns)})
            else:
                # Explicitly selected missing source / no matched embedding.
                values.update({c['id']: None for c in new_columns})
        states.append({'row_id': rid, 'state': state, 'record_id': None if item is None else item['record_id']})
        joined_rows.append({'id': rid, 'values': values})
    try:
        from pah_shared import (validate_snapshot, preview_matrix_transformations,
                                matrix_workbench_export, MATRIX_NULL_ENCODING_SCHEMA,
                                TableContractError)
    except ImportError as exc:
        raise ContractError('Compatible PAH_Shared matrix exchange APIs are required') from exc
    snapshot = {'schema_version': '1.0', 'data_scope': 'complete',
                'source': {'owner': 'nlp_lab', 'artifact_id': f'nlp-feature:{fingerprint}',
                           'revision': f'sha256:{fingerprint}'},
                'columns': original_columns + new_columns, 'rows': joined_rows,
                'capabilities': {'edit': False, 'select': True, 'export': True, 'transform': True}}
    try:
        snapshot = validate_snapshot(snapshot)
        preview = preview_matrix_transformations(snapshot, [])
        exchange = matrix_workbench_export(snapshot, {
            'source': snapshot['source'], 'working_source': preview['snapshot']['source'],
            'operations': [], 'column_ids': [c['id'] for c in snapshot['columns']],
            'row_ids': None, 'format': format}, value_encoding=MATRIX_NULL_ENCODING_SCHEMA)
    except TableContractError as exc:
        raise ContractError(f'Shared matrix refused derived feature transfer: {exc}') from exc
    audit = {'schema': FEATURE_SCHEMA, 'input_binding': asdict(source.binding),
             'input_manifest_sha256': _json_digest(payload['manifest']),
             'input_text_sha256': source.binding.text_sha256,
             'corpus_id': corpus.corpus_id, 'corpus_sha256': corpus.corpus_sha256,
             'selection_sha256': corpus.selection.selection_sha256,
             'representation_schema': representation['schema'],
             'representation_sha256': representation['result_sha256'],
             'text_column_id': text_column_id, 'feature_prefix': feature_prefix,
             'feature_columns': [{**c, 'label': labels[i], 'index': i} for i, c in enumerate(new_columns)],
             'source_row_ids': original_row_ids,
             'source_column_ids': [c['id'] for c in original_columns],
             'export_column_ids': [c['id'] for c in snapshot['columns']],
             'feature_states': states,
             'exchange_schema': exchange['schema'],
             'exchange_manifest_sha256': _json_digest(exchange['manifest']),
             'exchange_text_sha256': exchange['manifest']['sha256'],
             'registered_with_ml_lab': False}
    if action_context is not None:
        audit['action_provenance'] = {
            'procedural_sha256': representation['upstream_sha256'],
            'matrix_settings_sha256': representation['settings_sha256'],
            'feature_ids': [f['feature_id'] for f in representation['features']]}
    audit['result_sha256'] = _json_digest(audit)
    result = MLFeatureTransfer(_json(exchange), _json(audit))
    result.verify()
    return result


def verify_ml_lab_feature_decode(transfer: MLFeatureTransfer) -> dict:
    """Optional *read-only* test using ML_Lab's existing typed exchange decoder.

    This does not register/activate a dataset or bypass the owner publication API.
    """
    if not isinstance(transfer, MLFeatureTransfer):
        raise ContractError('Expected MLFeatureTransfer')
    expected = transfer.verify()
    try:
        from ml_lab.data import decode_working_matrix_export
    except ImportError as exc:
        raise ContractError('Explicit local ML_Lab installation required for owner decode') from exc
    try:
        decoded = decode_working_matrix_export(transfer.payload())
    except (TypeError, ValueError, KeyError) as exc:
        raise ContractError(f'ML_Lab cannot decode the derived matrix: {exc}') from exc
    if decoded['columns'] != expected['columns'] or decoded['rows'] != expected['rows']:
        raise ContractError('ML_Lab decoded matrix differs from Shared feature transfer')
    return decoded


def write_ml_feature_transfer(transfer: MLFeatureTransfer, directory) -> Path:
    """Write caller-requested local exchange pair + audit in a new directory.

    Never overwrite or auto-register an ML_Lab source. The Shared sidecar MUST
    accompany the data; ordinary CSV/TSV ingestion loses typed null identities.
    """
    if not isinstance(transfer, MLFeatureTransfer):
        raise ContractError('Expected MLFeatureTransfer')
    transfer.verify()
    directory = Path(directory)
    if directory.exists() or directory.is_symlink() or directory.parent.is_symlink():
        raise ContractError('Feature export requires a new directory under a real local parent')
    if not directory.parent.is_dir():
        raise ContractError('Feature export parent directory must already exist')
    exchange = transfer.payload()
    fmt = exchange['manifest']['format']
    try:
        directory.mkdir()
        for name, data in ((f'matrix.{fmt}', exchange['text'].encode('utf-8')),
                           ('shared_manifest.json', (_json(exchange['manifest']) + '\n').encode('utf-8')),
                           ('nlp_feature_provenance.json', (transfer._manifest_json + '\n').encode('utf-8'))):
            with (directory / name).open('xb') as handle:
                handle.write(data)
    except OSError as exc:
        raise ContractError(f'Feature export incomplete; inspect directory {directory}: {exc}') from exc
    return directory


def open_ml_feature_transfer(directory) -> MLFeatureTransfer:
    """Reopen only the three explicitly named files and validate their checksums."""
    path = Path(directory)
    if path.is_symlink() or not path.is_dir():
        raise ContractError('Expected a caller-selected local feature export directory')
    try:
        audit_file = path / 'nlp_feature_provenance.json'
        if audit_file.is_symlink():
            raise ContractError('Feature export files may not be symlinks')
        audit = json.loads(audit_file.read_text(encoding='utf-8'))
        if audit.get('schema') != FEATURE_SCHEMA:
            raise ContractError('Not an NLP feature export')
        # Exchange format is pinned through the manifest, not guessed from
        # directory contents or neighboring files.
        manifest_path = path / 'shared_manifest.json'
        if manifest_path.is_symlink():
            raise ContractError('Feature export files may not be symlinks')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        fmt = manifest.get('format')
        if fmt not in ('csv', 'tsv'):
            raise ContractError('Invalid feature export format')
        text_path = path / f'matrix.{fmt}'
        if text_path.is_symlink():
            raise ContractError('Feature export files may not be symlinks')
        text = text_path.read_bytes().decode('utf-8')
        from pah_shared import MATRIX_EXPORT_SCHEMA
        transfer = MLFeatureTransfer(_json({'schema': MATRIX_EXPORT_SCHEMA,
                                             'text': text, 'manifest': manifest}), _json(audit))
        transfer.verify()
        return transfer
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
        raise ContractError(f'Cannot reopen verified feature export: {exc}') from exc
