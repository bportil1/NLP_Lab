"""Explicit ML_Lab -> NLP_Lab transfer over the real Shared matrix envelope.

ML_Lab owns source resolution, recipe replay, optional publication and lineage.
NLP_Lab consumes a pinned final export and owns the text selection. The portable
pair needs only PAH_Shared; ML_Lab is imported lazily for live owner operations.
No GUI coupling, registry writes, network, discovery, or implicit publication.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from .contracts import ContractError, MatrixTextBinding, SharedContractUnavailable, _ids, _json
from .ingestion import _matrix_payload, _matrix_file_payload
from .matrix_selection import MatrixTextWorkspace, open_matrix_text_workspace


class MLLabUnavailable(ContractError):
    """The optional local ML_Lab owner contract cannot be called."""


class MLTransferPublicationError(ContractError):
    """Owner publication returned, but subsequent transfer validation failed."""

    def __init__(self, receipt, message):
        super().__init__(message)
        self.receipt = receipt


@dataclass(frozen=True)
class MLMatrixTransfer:
    """A captured, independently validated Shared export and its NLP workspace."""

    workspace: MatrixTextWorkspace
    _schema: str
    _text: str = field(repr=False)
    _manifest_json: str = field(repr=False)

    @property
    def binding(self) -> MatrixTextBinding:
        return self.workspace.available.binding

    def payload(self) -> dict:
        """Independent copy in the existing Shared envelope, not a new schema."""
        return {'schema': self._schema, 'text': self._text,
                'manifest': json.loads(self._manifest_json)}


@dataclass(frozen=True)
class PublishedMLTransfer:
    """Explicit owner publication receipt plus a validated portable transfer."""

    transfer: MLMatrixTransfer
    _receipt_json: str = field(repr=False)
    matrix_manifest_sha256: str
    provenance_sha256: str | None

    def receipt(self) -> dict:
        return json.loads(self._receipt_json)


def _owner_call(name, *args, **kwargs):
    try:
        from ml_lab import data
        fn = getattr(data, name, None)
        if not callable(fn):
            raise MLLabUnavailable(f'Local ML_Lab owner API unavailable: {name}')
        return fn(*args, **kwargs)
    except ImportError as exc:
        raise MLLabUnavailable('Install/select a compatible local ML_Lab source and dependencies explicitly') from exc
    except ContractError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ContractError(f'ML_Lab owner rejected {name}: {exc}') from exc


def _source_options(header_mode, collection_manifest):
    if header_mode not in ('present', 'absent', 'auto'):
        raise ContractError('Explicit ML_Lab header mode must be present, absent or auto')
    return {'header_mode': header_mode, 'collection_manifest': collection_manifest}


def _owner_request(request):
    request = json.loads(_json(request))
    if (not isinstance(request, dict) or set(request) !=
            {'source', 'working_source', 'operations', 'column_ids', 'row_ids', 'format'}
            or not isinstance(request['source'], dict) or request['source'].get('owner') != 'ml_lab'
            or not isinstance(request['working_source'], dict)
            or not isinstance(request['operations'], list) or request['row_ids'] is not None
            or request['format'] not in ('csv', 'tsv')):
        raise ContractError('ML_Lab finalization requires a source-bound explicit layout and all source rows')
    _ids(request['column_ids'], 'column_ids')
    return request


def open_ml_lab_transfer(payload: dict, *, expected_binding=None) -> MLMatrixTransfer:
    """Read an explicit ML_Lab-labelled finalized export without importing ML_Lab.

    Source label and checksums are consistency checks, not authentication. The
    owner-specific metadata/lineage is retained exactly; Shared owns scalar
    decoding. The independently supplied expected binding can reject replacement.
    """
    payload = _matrix_payload(payload)
    workspace = open_matrix_text_workspace(payload, expected_binding=expected_binding)
    if workspace.available.binding.owner != 'ml_lab':
        raise ContractError('Expected an export from the ML_Lab matrix owner')
    manifest = payload['manifest']
    if manifest['provenance']['plan']['row_ids'] is not None:
        raise ContractError('Audited ML_Lab finalization exports all source rows')
    return MLMatrixTransfer(workspace, payload['schema'], payload['text'], _json(manifest))


def open_ml_lab_transfer_files(text_path, manifest_path, **options) -> MLMatrixTransfer:
    """Reopen the explicit portable Shared table + manifest; no ML dependency."""
    return open_ml_lab_transfer(_matrix_file_payload(text_path, manifest_path), **options)


def preview_ml_lab_transfer(path, *, header_mode, collection_manifest=None, request=None) -> dict:
    """Ask the real owner to resolve/preview a source. This is not a full export."""
    return _owner_call('preview_owned_matrix', path, request,
                       **_source_options(header_mode, collection_manifest))


def ml_lab_transfer_request(preview: dict, *, column_ids, format='tsv') -> dict:
    """Build the owner's explicit finalization request from a pinned preview.

    Column IDs are stable within the preview revision. Never use its row page
    or implicitly adopt browser filtering/sorting as a final extraction.
    """
    ids = _ids(column_ids, 'column_ids')
    if not isinstance(preview, dict):
        raise ContractError('An ML_Lab owner preview is required')
    try:
        from pah_shared import MATRIX_WORKBENCH_PREVIEW_SCHEMA
    except ImportError as exc:
        raise SharedContractUnavailable('PAH_Shared matrix preview contract required') from exc
    if preview.get('schema') != MATRIX_WORKBENCH_PREVIEW_SCHEMA:
        raise ContractError('An ML_Lab owner preview is required')
    columns = preview.get('columns')
    if not isinstance(columns, list):
        raise ContractError('Owner preview is missing column identities')
    if any(not isinstance(c, dict) or not isinstance(c.get('id'), str) for c in columns):
        raise ContractError('Invalid owner preview column identities')
    available = set(_ids([c['id'] for c in columns], 'preview column_ids'))
    if not set(ids) <= available:
        raise ContractError('Unknown finalization column identity')
    return _owner_request({'source': preview.get('source'),
                           'working_source': preview.get('working_source'),
                           'operations': preview.get('operations'),
                           'column_ids': list(ids), 'row_ids': None, 'format': format})


def finalize_ml_lab_transfer(path, request, *, header_mode, collection_manifest=None,
                             expected_binding=None) -> MLMatrixTransfer:
    """Live owner replay and NLP import. Read-only; stale requests are rejected."""
    request = _owner_request(request)
    payload = _owner_call('finalize_owned_matrix', path, request,
                          **_source_options(header_mode, collection_manifest))
    transfer = open_ml_lab_transfer(payload, expected_binding=expected_binding)
    manifest = transfer.payload()['manifest']
    plan = manifest['provenance']['plan']
    if (manifest['format'] != request['format']
            or any(plan[key] != request[key] for key in ('source', 'operations', 'column_ids', 'row_ids'))):
        raise ContractError('ML_Lab finalized export differs from the explicit owner request')
    return transfer


def publish_ml_lab_transfer(path, request, *, project_root, header_mode,
                            collection_manifest=None, output_root='analysis/data/derived',
                            expected_binding=None) -> PublishedMLTransfer:
    """Explicitly publish with ML_Lab's own atomic registration/lineage API.

    First validate the intended transfer before any publication. The owner
    replays the exact request again and writes a new project-owned artifact.
    No NLP-created lineage, activation or foreign-feature merge takes place.
    If post-publication verification fails, retain the owner artifact and report
    its receipt; never delete a successfully published dataset as a rollback.
    """
    request = _owner_request(request)
    intended = finalize_ml_lab_transfer(path, request, header_mode=header_mode,
                                       collection_manifest=collection_manifest,
                                       expected_binding=expected_binding)
    receipt = _owner_call('register_owned_matrix', path, request, project_root=project_root,
                          output_root=output_root,
                          **_source_options(header_mode, collection_manifest))
    try:
        if not isinstance(receipt, dict) or receipt.get('schema') != 'ml-lab.matrix-registration@1':
            raise ContractError('Invalid ML_Lab registration receipt')
        path = Path(receipt['path'])
        manifest_path = Path(receipt['manifest_path'])
        from ml_lab.data.matrix_registration import matrix_manifest_path, read_registered_matrix_binding
        if matrix_manifest_path(path) != manifest_path:
            raise ContractError('Owner receipt has inconsistent manifest path')
        reopened = open_ml_lab_transfer_files(path, manifest_path, expected_binding=intended.binding)
        decoded, manifest, raw_manifest_sha, lineage_sha = read_registered_matrix_binding(path)
        if lineage_sha is None:
            raise ContractError('Owner publication is missing lineage')
        if (reopened.payload()['manifest'] != manifest
                or receipt['derived_sha256'] != reopened.binding.text_sha256
                or receipt['rows'] != len(decoded['rows'])
                or receipt['columns'] != [c['title'] for c in decoded['columns']]):
            raise ContractError('Published transfer differs from owner receipt or validated export')
        return PublishedMLTransfer(reopened, _json(receipt), raw_manifest_sha, lineage_sha)
    except (ContractError, ImportError, OSError, ValueError, KeyError, TypeError) as exc:
        raise MLTransferPublicationError(receipt, f'ML_Lab publication returned but transfer verification failed; '
                                         f'retain and inspect owner receipt: {exc}') from exc
