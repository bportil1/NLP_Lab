"""NLP's text-only consumer of actual Shared matrix and column-profile APIs.

A workspace is one validated, immutable in-memory export revision. No owner
changes, generic matrix engine, file registry, automated text inference or
external communication. Profile proposals are not permission to access data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from types import MappingProxyType
from typing import Mapping

from .contracts import (ContractError, MatrixTextBinding, SharedContractUnavailable,
                        TextSelection, bind_matrix_text_selection, _id, _ids, _json)
from .corpus import TextCorpus
from .ingestion import (_matrix_payload, _matrix_file_payload,
                        _decode_matrix_payload, _matrix_corpus, _record)
from .metadata import MetadataField, CorpusMetadata, _metadata_from_mapping


@dataclass(frozen=True)
class MatrixTextWorkspace:
    """An opened export with an owner-validated, text-only selection profile.

    Use open_matrix_text_workspace or open_matrix_text_files to construct it.
    A profile is a projection, not an original owner matrix or new artifact.
    """
    available: TextSelection
    _profile_json: str = field(repr=False)
    _values: Mapping = field(repr=False, compare=False)
    _columns_json: str = field(repr=False)

    def profile(self) -> dict:
        """Independent copy of the actual Shared column inspector payload."""
        return json.loads(self._profile_json)

    def metadata_columns(self) -> list[dict]:
        """Actual visible exported column descriptors (including non-text kinds)."""
        return json.loads(self._columns_json)

    def associate_metadata(self, corpus: TextCorpus, *, column_ids) -> CorpusMetadata:
        """Project explicitly selected associated values by the bound source row IDs.

        Validate the corpus against the opened source, including exact original
        text/status, not just its claimed revision or order. No row-position join.
        """
        if not isinstance(corpus, TextCorpus) or corpus.selection is None:
            raise ContractError('A bound matrix corpus is required')
        selection = corpus.selection
        if (selection.binding != self.available.binding
                or not set(selection.row_ids) <= set(self.available.row_ids)
                or not set(selection.column_ids) <= set(self.available.column_ids)):
            raise ContractError('Corpus selection is not part of the opened matrix export')
        for record in corpus.records:
            ref = record.reference
            if record != _record(ref, self._values[ref.row_id], ref.column_id):
                raise ContractError('Corpus original text or input state differs from the opened matrix')
        ids = _ids(column_ids, 'associated column IDs')
        available = {c['id']: c for c in self.metadata_columns()}
        if not set(ids) <= set(available):
            raise ContractError('Unknown or unavailable associated matrix column')
        fields = tuple(MetadataField(cid, available[cid]['title'], available[cid]['kind'],
                                     _json(available[cid])) for cid in ids)
        # Preserve missing keys; never collapse the absent/null distinction.
        by_row = {rid: {cid: self._values[rid][cid] for cid in ids if cid in self._values[rid]}
                  for rid in selection.row_ids}
        return _metadata_from_mapping(corpus, fields, by_row)

    def materialize(self, layout: dict, *, corpus_id: str, row_ids=None) -> TextCorpus:
        """Apply an explicit ordered Shared proposal; row selection is independent.

        None means all exported rows (not the current display page). An explicit
        empty list returns an empty matrix corpus, still pinned to the selection.
        This operation neither changes the workspace nor commits an artifact.
        """
        _id(corpus_id, 'corpus_id')
        if (not isinstance(layout, dict) or set(layout) != {'source', 'column_ids'}
                or layout['source'] != self.profile()['source']):
            raise ContractError('Invalid or stale column layout; reopen the matrix profile')
        selection = TextSelection(self.available.binding, layout['column_ids'],
                                  self.available.row_ids if row_ids is None else row_ids)
        if not set(selection.column_ids).issubset(self.available.column_ids):
            raise ContractError('Select known visible text columns only')
        if not set(selection.row_ids).issubset(self.available.row_ids):
            raise ContractError('Unknown selected row identity')
        return _matrix_corpus(corpus_id, selection, self._values)


def open_matrix_text_workspace(payload: dict, *,
                               expected_binding: MatrixTextBinding | None = None) -> MatrixTextWorkspace:
    """Open a complete finalized Shared export and profile its visible text columns.

    Decode *all* exported data before profiling. The profile's derived source
    revision is the manifest pin (which includes the text checksum); the actual
    original owner/artifact/revision stays in available.binding and cell refs.
    Numeric/boolean storage is never cast into text.
    """
    try:
        from pah_shared import matrix_column_profile, TableContractError
    except ImportError as exc:
        raise SharedContractUnavailable('PAH_Shared column inspector contract is required') from exc

    payload = _matrix_payload(payload)
    manifest = payload['manifest']
    columns = manifest.get('columns') if isinstance(manifest, dict) else None
    if not isinstance(columns, list):
        raise ContractError('A finalized matrix export with column identities is required')
    ids = [c.get('id') for c in columns if isinstance(c, dict)
           and c.get('kind', 'text') == 'text' and c.get('visible', True) is True]
    if not ids:
        raise ContractError('The matrix export has no visible text columns')
    available = bind_matrix_text_selection(payload, column_ids=ids,
                                           expected_binding=expected_binding)
    decoded = _decode_matrix_payload(payload)
    allowed = set(available.column_ids)
    # Project only eligible original values. This is a temporary Shared table
    # snapshot for its inspector, never a re-registered source matrix.
    values = {r['id']: {cid: value for cid, value in r['values'].items() if cid in allowed}
              for r in decoded['rows']}
    snapshot = {'schema_version': '1.0', 'data_scope': 'complete',
                'source': {'owner': 'nlp_lab', 'artifact_id': 'matrix-text-profile',
                           'revision': available.binding.manifest_sha256},
                'columns': [c for c in decoded['columns'] if c['id'] in allowed],
                'rows': [{'id': rid, 'values': row} for rid, row in values.items()],
                'capabilities': {'select': True, 'export': False}}
    try:
        profile = matrix_column_profile(snapshot)
    except TableContractError as exc:
        raise ContractError(f'Invalid Shared column profile: {exc}') from exc
    # The text-only inspector stays unchanged. Retain all visible decoded
    # scalar values for later explicit metadata selection; no HTTP exposure.
    metadata_columns = [c for c in decoded['columns'] if c.get('visible', True)]
    metadata_ids = {c['id'] for c in metadata_columns}
    frozen = MappingProxyType({r['id']: MappingProxyType(
        {cid: value for cid, value in r['values'].items() if cid in metadata_ids})
        for r in decoded['rows']})
    return MatrixTextWorkspace(available, _json(profile), frozen, _json(metadata_columns))


def open_matrix_text_files(text_path, manifest_path, **options) -> MatrixTextWorkspace:
    """Explicit, local, read-only opening of a delimited export + its sidecar."""
    return open_matrix_text_workspace(_matrix_file_payload(text_path, manifest_path), **options)
