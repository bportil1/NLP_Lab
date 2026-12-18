"""Explicit NLP record exports, not generic matrix exports or ML features.

The selected original text, scalar metadata and grouping are deliberately
materialized only when the caller asks. No owner registry or implicit writes.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from .contracts import ContractError, TextCellRef, _json, _json_digest
from .corpus_workspace import CorpusView

EXPORT_SCHEMA = 'nlp-lab.corpus-extraction@1'
_RECORD_SCHEMA = 'nlp-lab.extracted-records@1'


@dataclass(frozen=True)
class CorpusExport:
    """Detached exact bytes and provenance sidecar for one corpus projection."""
    format: str
    data: bytes
    manifest_json: str

    @property
    def filename(self):
        return f'records.{self.format}'

    def manifest(self):
        return json.loads(self.manifest_json)

    def verify(self, view):
        """Verify all output content against the same original bound projection."""
        expected = build_corpus_export(view, format=self.format)
        if self != expected:
            raise ContractError('Corpus export differs from the bound projection')


def _record_rows(view):
    doc_ids = {rid: d.document_id for d in view.grouping.documents
               for rid in d.record_ids} if view.grouping else {}
    return [{'record_id': r.record_id,
             'source_kind': 'matrix' if isinstance(r.reference, TextCellRef) else 'native',
             'reference': asdict(r.reference), 'status': r.status.value,
             'original_text': r.original_text, 'text_sha256': r.text_sha256,
             'document_id': doc_ids.get(r.record_id)}
            for r in view.corpus.records]


def _metadata_payload(metadata):
    if metadata is None:
        return None
    return {'metadata_sha256': metadata.metadata_sha256,
            'unit_kind': metadata.unit_kind,
            'fields': [{'field_id': f.field_id, 'title': f.title, 'kind': f.kind,
                        'source_descriptor': f.source_descriptor()} for f in metadata.fields],
            'units': [{'unit_id': unit.unit_id, 'values': [
                {'status': value.status.value, 'value': value.value} for value in unit.values]}
                      for unit in metadata.units]}


def _grouping_payload(view):
    grouping = view.grouping
    if grouping is None:
        return None
    original_ids = {d.key_json: d.document_id for d in view.workspace.grouping.documents}
    return {'grouping_sha256': grouping.grouping_sha256,
            'mode': grouping.mode, 'settings': json.loads(grouping.settings_json),
            'documents': [{'document_id': doc.document_id,
                           'original_document_id': original_ids[doc.key_json],
                           'key': doc.key(), 'record_ids': list(doc.record_ids)}
                          for doc in grouping.documents]}


def build_corpus_export(view, *, format='json'):
    """Build a lossless ordered NLP long-record bundle in JSON, CSV or TSV.

    Delimited records are not Shared matrix data. Null/absent text uses an empty
    physical field, disambiguated by the explicit status column. Literal text
    is never interpreted as a null token. The mandatory manifest carries exact
    selection provenance, document groups and typed associated metadata.
    """
    if not isinstance(view, CorpusView):
        raise ContractError('Explicit corpus projection required')
    if format not in ('json', 'csv', 'tsv'):
        raise ContractError('Choose corpus export json, csv or tsv')
    records = _record_rows(view)
    if format == 'json':
        data = (_json({'schema': _RECORD_SCHEMA, 'records': records}) + '\n').encode('utf-8')
    else:
        buffer = StringIO(newline='')
        fields = ('record_id', 'source_kind', 'reference_json', 'status', 'original_text',
                  'text_sha256', 'document_id')
        writer = csv.DictWriter(buffer, fieldnames=fields,
                                delimiter=',' if format == 'csv' else '\t',
                                lineterminator='\r\n', quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for item in records:
            row = dict(item)
            row['reference_json'] = _json(row.pop('reference'))
            writer.writerow(row)
        data = buffer.getvalue().encode('utf-8')
    selection = view.corpus.selection
    manifest = {'schema': EXPORT_SCHEMA, 'format': format, 'encoding': 'utf-8',
                'data_filename': f'records.{format}', 'data_sha256': sha256(data).hexdigest(),
                'byte_count': len(data), 'record_count': len(records),
                'recipe': view.recipe(), 'recipe_sha256': view.recipe_sha256,
                'result': {'corpus_id': view.corpus.corpus_id,
                           'corpus_sha256': view.corpus.corpus_sha256,
                           'selection_sha256': selection.selection_sha256 if selection else None,
                           'matrix_binding': asdict(selection.binding) if selection else None},
                'text_encoding': ('json null plus explicit status' if format == 'json'
                                  else 'empty physical field for missing/empty; explicit status is authoritative'),
                'metadata': _metadata_payload(view.metadata),
                'grouping': _grouping_payload(view)}
    manifest['manifest_sha256'] = _json_digest(manifest)
    return CorpusExport(format, data, _json(manifest))


def write_corpus_export(view, directory, *, format='json'):
    """Write a new explicitly chosen local bundle directory; never overwrite.

    The data file is written first and manifest last. On write failure an
    incomplete directory may remain for diagnosis; it is never auto-adopted,
    overwritten or recursively removed. A complete bundle requires both files
    and successful checksum verification.
    """
    export = build_corpus_export(view, format=format)
    try:
        path = Path(directory)
        path.mkdir(parents=False, exist_ok=False)
    except (OSError, TypeError, ValueError) as exc:
        raise ContractError('Choose a new output directory under an existing parent') from exc
    try:
        with (path / export.filename).open('xb') as stream:
            stream.write(export.data)
        with (path / 'manifest.json').open('xb') as stream:
            stream.write((export.manifest_json + '\n').encode('utf-8'))
    except OSError as exc:
        raise ContractError(f'Corpus export failed; possible incomplete output at {path}') from exc
    return export


def verify_written_corpus_export(view, directory, *, format='json'):
    """Read only the two expected bundle files and verify against the bound view.

    This is source-relative integrity verification, not authentication, a
    portable importer, or verification of the underlying owner data itself.
    """
    expected = build_corpus_export(view, format=format)
    try:
        path = Path(directory)
        data = (path / expected.filename).read_bytes()
        manifest = (path / 'manifest.json').read_bytes()
    except (OSError, TypeError, ValueError) as exc:
        raise ContractError('Cannot read complete UTF-8 corpus export bundle') from exc
    if data != expected.data or manifest != (expected.manifest_json + '\n').encode('utf-8'):
        raise ContractError('Written corpus export differs from the bound projection')
    return expected
