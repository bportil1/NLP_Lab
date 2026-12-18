"""Revision-bound, non-destructive selection of original text records.

The workspace never edits text or creates a second matrix. A matrix projection
is always an explicit rectangular ordered subset of the original selection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json

from .contracts import ContractError, ResultStatus, TextSelection, _ids, _json, _json_digest
from .corpus import TextCorpus
from .documents import GroupedCorpus, DocumentGroup
from .metadata import CorpusMetadata, MetadataValue

RECIPE_SCHEMA = 'nlp-lab.corpus-projection@1'
_STATES = (ResultStatus.OK, ResultStatus.EMPTY, ResultStatus.NULL, ResultStatus.ABSENT)
_UNSET = object()


def _subset(values, allowed, name, *, allow_empty=True):
    values = _ids(values, name, allow_empty=allow_empty)
    if not set(values) <= set(allowed):
        raise ContractError(f'{name} is outside the current selection')
    return values


@dataclass(frozen=True)
class CorpusWorkspace:
    """Original immutable input and optional exact grouping/metadata sidecar."""
    corpus: TextCorpus
    grouping: GroupedCorpus | None = None
    metadata: CorpusMetadata | None = None

    def __post_init__(self):
        if not isinstance(self.corpus, TextCorpus):
            raise ContractError('An original corpus is required')
        if self.grouping is not None:
            if (not isinstance(self.grouping, GroupedCorpus)
                    or self.grouping.corpus != self.corpus):
                raise ContractError('Grouping does not match the original corpus')
            attached = self.grouping.metadata
            if attached is not None:
                if self.metadata is not None and self.metadata != attached:
                    raise ContractError('Explicit metadata conflicts with grouping')
                object.__setattr__(self, 'metadata', attached)
        if self.metadata is not None:
            if not isinstance(self.metadata, CorpusMetadata):
                raise ContractError('Invalid associated metadata')
            self.metadata.verify_corpus(self.corpus)

    def source_pins(self):
        return {'corpus_id': self.corpus.corpus_id,
                'corpus_sha256': self.corpus.corpus_sha256,
                'selection_sha256': self.corpus.selection.selection_sha256 if self.corpus.selection else None,
                'grouping_sha256': self.grouping.grouping_sha256 if self.grouping else None,
                'metadata_sha256': self.metadata.metadata_sha256 if self.metadata else None}

    def _view(self, selection):
        recipe = {'schema': RECIPE_SCHEMA, 'source': self.source_pins(), 'selection': selection}
        return self.replay(recipe)

    def full_view(self):
        """Restore every original unit and its original order."""
        selection = self.corpus.selection
        if selection is not None:
            return self._view({'kind': 'matrix', 'row_ids': list(selection.row_ids),
                               'column_ids': list(selection.column_ids)})
        return self._view({'kind': 'native', 'record_ids': [r.record_id for r in self.corpus.records]})

    def replay(self, recipe):
        """Replay an explicit final projection against the exact original pins."""
        return CorpusView(self, _json(recipe))


def open_corpus_workspace(source, *, metadata=None):
    if isinstance(source, GroupedCorpus):
        return CorpusWorkspace(source.corpus, source, metadata)
    return CorpusWorkspace(source, metadata=metadata)


@dataclass(frozen=True)
class CorpusView:
    """An immutable, replayable projection with derived canonical inputs.

    Recipe is the exact final selected IDs/order, not a log of UI clicks.
    The original corpus can always be restored through the workspace.
    """
    workspace: CorpusWorkspace
    recipe_json: str
    corpus: TextCorpus = field(init=False)
    metadata: CorpusMetadata | None = field(init=False)
    grouping: GroupedCorpus | None = field(init=False)
    recipe_sha256: str = field(init=False)

    def __post_init__(self):
        ws = self.workspace
        if not isinstance(ws, CorpusWorkspace) or not isinstance(self.recipe_json, str):
            raise ContractError('A workspace and canonical projection recipe are required')
        try:
            recipe = json.loads(self.recipe_json)
        except (ValueError, RecursionError) as exc:
            raise ContractError('Invalid projection recipe') from exc
        if (not isinstance(recipe, dict) or set(recipe) != {'schema', 'source', 'selection'}
                or recipe['schema'] != RECIPE_SCHEMA or recipe['source'] != ws.source_pins()
                or _json(recipe) != self.recipe_json or not isinstance(recipe['selection'], dict)):
            raise ContractError('Projection recipe does not match original workspace')
        original = ws.corpus
        spec = recipe['selection']
        source_selection = original.selection
        if source_selection is not None:
            if set(spec) != {'kind', 'row_ids', 'column_ids'} or spec['kind'] != 'matrix':
                raise ContractError('Matrix projection requires ordered source rows and columns')
            rows = _subset(spec['row_ids'], source_selection.row_ids, 'row IDs')
            columns = _subset(spec['column_ids'], source_selection.column_ids, 'column IDs', allow_empty=False)
            selection = TextSelection(source_selection.binding, columns, rows)
            by_cell = {(r.reference.row_id, r.reference.column_id): r for r in original.records}
            records = tuple(by_cell[row, col] for row in rows for col in columns)
            unit_ids = rows
        else:
            if set(spec) != {'kind', 'record_ids'} or spec['kind'] != 'native':
                raise ContractError('Native projection requires ordered original record IDs')
            by_id = {r.record_id: r for r in original.records}
            unit_ids = _subset(spec['record_ids'], by_id, 'record IDs')
            records = tuple(by_id[rid] for rid in unit_ids)
            selection = None
        # Same original corpus identity, distinct digest for changed selection.
        # Original TextRecord instances and references are reused verbatim.
        corpus = TextCorpus(original.corpus_id, records, selection)
        metadata = None
        if ws.metadata is not None:
            by_unit = {unit.unit_id: unit for unit in ws.metadata.units}
            metadata = CorpusMetadata(corpus.corpus_sha256, ws.metadata.unit_kind,
                                      ws.metadata.fields, tuple(by_unit[uid] for uid in unit_ids))
        grouping = None
        if ws.grouping is not None:
            kept = {r.record_id for r in records}
            documents = []
            for original_doc in ws.grouping.documents:
                members = tuple(rid for rid in original_doc.record_ids if rid in kept)
                if members:
                    documents.append(DocumentGroup(original_doc.mode, original_doc.key_json, members))
            # Keep the original relative document and member order (distinct
            # from the newly chosen corpus order). Empty groups disappear.
            grouping = GroupedCorpus(corpus, ws.grouping.mode, tuple(documents), metadata,
                                     ws.grouping.settings_json)
        object.__setattr__(self, 'corpus', corpus)
        object.__setattr__(self, 'metadata', metadata)
        object.__setattr__(self, 'grouping', grouping)
        object.__setattr__(self, 'recipe_sha256', _json_digest(recipe))

    def recipe(self):
        return json.loads(self.recipe_json)

    def select_records(self, record_ids):
        """Ordered native record subset. No duplicate observations."""
        if self.corpus.selection is not None:
            raise ContractError('Matrix records must be selected as source rows and columns')
        ids = _subset(record_ids, (r.record_id for r in self.corpus.records), 'record IDs')
        return self.workspace._view({'kind': 'native', 'record_ids': list(ids)})

    def select_matrix(self, *, row_ids=None, column_ids=None):
        """Ordered rectangular subset; omitted axes keep the current order."""
        current = self.corpus.selection
        if current is None:
            raise ContractError('Matrix projection requires a matrix corpus')
        rows = current.row_ids if row_ids is None else _subset(row_ids, current.row_ids, 'row IDs')
        cols = current.column_ids if column_ids is None else _subset(
            column_ids, current.column_ids, 'column IDs', allow_empty=False)
        return self.workspace._view({'kind': 'matrix', 'row_ids': list(rows), 'column_ids': list(cols)})

    def filter_records(self, *, statuses=None, contains=None, blank=None):
        """Keep matching native records in current order, using literal tests."""
        if self.corpus.selection is not None:
            raise ContractError('Filter matrix rows using an explicitly selected text column')
        matches = _predicate(statuses, contains, blank)
        return self.select_records([r.record_id for r in self.corpus.records if matches(r)])

    def filter_matrix_rows(self, column_id, *, statuses=None, contains=None, blank=None):
        """Keep whole rows matching one selected text column; no cell deletion."""
        selection = self.corpus.selection
        if selection is None or not isinstance(column_id, str) or column_id not in selection.column_ids:
            raise ContractError('Choose a currently selected matrix text column')
        matches = _predicate(statuses, contains, blank)
        return self.select_matrix(row_ids=[r.reference.row_id for r in self.corpus.records
                                         if r.reference.column_id == column_id and matches(r)])

    def filter_metadata(self, field_id, *, statuses=None, equals=_UNSET):
        """Select native records or whole matrix rows by exact typed metadata.

        Missingness uses original states. Equality is canonical typed JSON
        equality, so 1, 1.0 and True are never silently pooled.
        """
        if self.metadata is None:
            raise ContractError('Associated metadata is required')
        fields = {f.field_id: f for f in self.metadata.fields}
        if not isinstance(field_id, str) or field_id not in fields:
            raise ContractError('Unknown associated metadata field')
        statuses = _validate_states(statuses)
        if statuses is None and equals is _UNSET:
            raise ContractError('Choose an explicit metadata filter condition')
        encoded = None
        if equals is not _UNSET:
            if equals is None:
                raise ContractError('Use original null/absent states for missing metadata')
            value = MetadataValue(ResultStatus.EMPTY if type(equals) is str and equals == ''
                                  else ResultStatus.OK, equals)
            value.verify_kind(fields[field_id].kind)
            encoded = _json(equals)
        ids = []
        for unit in self.metadata.units:
            v = self.metadata.value(unit.unit_id, field_id)
            if statuses is not None and v.status not in statuses:
                continue
            if encoded is not None and (v.status in (ResultStatus.ABSENT, ResultStatus.NULL)
                                        or _json(v.value) != encoded):
                continue
            ids.append(unit.unit_id)
        return (self.select_matrix(row_ids=ids) if self.corpus.selection is not None
                else self.select_records(ids))

    def profile(self):
        from .profiling import profile_corpus
        return profile_corpus(self.grouping if self.grouping is not None else self.corpus,
                              metadata=self.metadata)

    def inspect(self, **options):
        from .profiling import inspect_records
        return inspect_records(self.grouping if self.grouping is not None else self.corpus,
                               metadata=self.metadata, **options)


def _validate_states(statuses):
    if statuses is not None:
        if (not isinstance(statuses, (tuple, list)) or not statuses
                or any(not isinstance(s, ResultStatus) or s not in _STATES for s in statuses)
                or len(set(statuses)) != len(statuses)):
            raise ContractError('Choose unique original input states')
        statuses = frozenset(statuses)
    return statuses


def _predicate(statuses, contains, blank):
    statuses = _validate_states(statuses)
    if contains is not None and (not isinstance(contains, str) or contains == ''):
        raise ContractError('Literal containment requires a nonempty string')
    if blank is not None and type(blank) is not bool:
        raise ContractError('Blank filter must be boolean')
    if statuses is None and contains is None and blank is None:
        raise ContractError('Choose at least one explicit filter condition')

    def matches(record):
        text = record.original_text
        if statuses is not None and record.status not in statuses:
            return False
        if contains is not None and (text is None or contains not in text):
            return False
        # Blank/nonblank applies only to observed strings, never missing input.
        if blank is not None and (text is None or (text == '' or text.isspace()) != blank):
            return False
        return True
    return matches
