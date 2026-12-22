"""Ordered, revision-bound processing of an already materialized text corpus.

Chunks bound working results, not the memory occupied by the source corpus.
The caller owns output storage and must commit each batch before its checkpoint.
No files, network calls, threads or subprocesses are created here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from time import monotonic
from typing import Callable, Iterator

from .contracts import ContractError, _id, _json, _json_digest
from .corpus import TextCorpus, TextRecord

PLAN_SCHEMA = 'nlp-lab.chunk-plan@1'
CHECKPOINT_SCHEMA = 'nlp-lab.chunk-checkpoint@1'


@dataclass(frozen=True)
class ChunkPlan:
    corpus: TextCorpus = field(repr=False)
    chunk_size: int
    operation_id: str
    config_json: str = '{}'
    plan_sha256: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.corpus, TextCorpus):
            raise ContractError('A materialized TextCorpus is required')
        if type(self.chunk_size) is not int or self.chunk_size <= 0:
            raise ContractError('chunk_size must be a positive integer')
        _id(self.operation_id, 'operation_id')
        try:
            config = json.loads(self.config_json)
            if not isinstance(config, dict) or _json(config) != self.config_json:
                raise ContractError('Configuration must be a canonical JSON object')
        except (TypeError, ValueError, RecursionError) as exc:
            raise ContractError('Invalid canonical operation configuration') from exc
        object.__setattr__(self, 'plan_sha256', _json_digest({
            'schema': PLAN_SCHEMA, 'corpus_sha256': self.corpus.corpus_sha256,
            'chunk_size': self.chunk_size, 'operation_id': self.operation_id,
            'config': config,
        }))

    @classmethod
    def create(cls, corpus, chunk_size, operation_id, config=None):
        return cls(corpus, chunk_size, operation_id, _json({} if config is None else config))

    def checkpoint(self, next_offset=0):
        self._validate_offset(next_offset)
        data = {'schema': CHECKPOINT_SCHEMA, 'plan_sha256': self.plan_sha256,
                'next_offset': next_offset}
        return {**data, 'checkpoint_sha256': _json_digest(data)}

    def _validate_offset(self, offset):
        count = len(self.corpus.records)
        if (type(offset) is not int or not 0 <= offset <= count
                or (offset != count and offset % self.chunk_size != 0)):
            raise ContractError('Checkpoint offset must be a valid chunk boundary')

    def resume_offset(self, checkpoint=None):
        if checkpoint is None:
            return 0
        if not isinstance(checkpoint, dict) or 'next_offset' not in checkpoint:
            raise ContractError('Invalid chunk checkpoint')
        expected = self.checkpoint(checkpoint['next_offset'])
        if checkpoint != expected:
            raise ContractError('Checkpoint does not match this plan')
        return checkpoint['next_offset']


@dataclass(frozen=True)
class ProcessedChunk:
    start: int
    stop: int
    record_ids: tuple[str, ...]
    values: tuple
    elapsed_seconds: float
    checkpoint: dict
    complete: bool


def process_chunks(plan: ChunkPlan, transform: Callable[[TextRecord], object], *,
                   checkpoint=None, cancelled: Callable[[], bool] | None = None
                   ) -> Iterator[ProcessedChunk]:
    """Yield complete ordered chunks; cancellation is checked before each chunk.

    The operation ID and configuration must identify the supplied transform.
    A failed or interrupted chunk is never yielded. Resume reprocesses that chunk.
    Checkpoints track position only and do not attest to output persistence.
    """
    if not isinstance(plan, ChunkPlan) or not callable(transform):
        raise ContractError('A chunk plan and transform are required')
    offset = plan.resume_offset(checkpoint)
    records = plan.corpus.records
    while offset < len(records):
        if cancelled is not None and cancelled():
            return
        stop = min(offset + plan.chunk_size, len(records))
        start_time = monotonic()
        ids, values = [], []
        for index in range(offset, stop):
            record = records[index]
            values.append(transform(record))
            ids.append(record.record_id)
        yield ProcessedChunk(offset, stop, tuple(ids), tuple(values),
                             monotonic() - start_time, plan.checkpoint(stop),
                             stop == len(records))
        offset = stop
