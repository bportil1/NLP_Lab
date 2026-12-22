import json
import unittest

from nlp_lab.chunk_processing import ChunkPlan, process_chunks
from nlp_lab.contracts import ContractError, NativeTextRef, ResultStatus
from nlp_lab.corpus import TextCorpus, TextRecord


def corpus(n):
    return TextCorpus('fixture', tuple(
        TextRecord.from_text(NativeTextRef('source', 'rev', str(i)), f'Action {i}; ⚡')
        for i in range(n)))


class ChunkTests(unittest.TestCase):
    def test_order_and_final_boundary(self):
        source = corpus(7)
        plan = ChunkPlan.create(source, 3, 'length@1')
        chunks = list(process_chunks(plan, lambda r: len(r.original_text)))
        self.assertEqual([(c.start, c.stop, c.complete) for c in chunks],
                         [(0, 3, False), (3, 6, False), (6, 7, True)])
        self.assertEqual(tuple(i for c in chunks for i in c.record_ids),
                         tuple(r.record_id for r in source.records))
        self.assertTrue(all(c.elapsed_seconds >= 0 for c in chunks))
        self.assertEqual(list(process_chunks(plan, str, checkpoint=chunks[-1].checkpoint)), [])

    def test_resume_cancel_and_json_roundtrip(self):
        plan = ChunkPlan.create(corpus(8), 3, 'ids@1', {'mode': 'original'})
        cancelled = []
        it = process_chunks(plan, lambda r: r.record_id, cancelled=lambda: bool(cancelled))
        first = next(it)
        cancelled.append(True)
        self.assertEqual(list(it), [])
        checkpoint = json.loads(json.dumps(first.checkpoint))
        rest = list(process_chunks(plan, lambda r: r.record_id, checkpoint=checkpoint))
        self.assertEqual([c.start for c in rest], [3, 6])
        self.assertEqual(len(first.values) + sum(len(c.values) for c in rest), 8)

    def test_reject_stale_tampered_and_nonboundary(self):
        source = corpus(5)
        plan = ChunkPlan.create(source, 2, 'a')
        checkpoint = plan.checkpoint(2)
        for other in (ChunkPlan.create(source, 3, 'a'),
                      ChunkPlan.create(source, 2, 'b'),
                      ChunkPlan.create(source, 2, 'a', {'x': 1}),
                      ChunkPlan.create(corpus(6), 2, 'a')):
            with self.assertRaises(ContractError):
                list(process_chunks(other, str, checkpoint=checkpoint))
        for bad in (1, -1, 6, True, 2.0):
            with self.assertRaises(ContractError):
                plan.checkpoint(bad)
        with self.assertRaises(ContractError):
            plan.resume_offset({**checkpoint, 'checkpoint_sha256': 'bad'})

    def test_failure_does_not_yield_partial_chunk(self):
        plan = ChunkPlan.create(corpus(5), 2, 'test')
        calls = []
        def transform(record):
            calls.append(record.record_id)
            if len(calls) == 4:
                raise RuntimeError('failure')
            return record.record_id
        it = process_chunks(plan, transform)
        first = next(it)
        with self.assertRaises(RuntimeError):
            next(it)
        rest = list(process_chunks(plan, lambda r: r.record_id, checkpoint=first.checkpoint))
        self.assertEqual(rest[0].start, 2)

    def test_empty_and_invalid(self):
        self.assertEqual(list(process_chunks(ChunkPlan.create(corpus(0), 1, 'a'), str)), [])
        for size in (0, -1, True, 1.5):
            with self.assertRaises(ContractError):
                ChunkPlan.create(corpus(1), size, 'a')
        with self.assertRaises(ContractError):
            ChunkPlan.create(corpus(1), 1, 'a', [])
        with self.assertRaises(ContractError):
            ChunkPlan.create(corpus(1), 1, 'a', {'x': float('nan')})
        with self.assertRaises(ContractError):
            list(process_chunks(ChunkPlan.create(corpus(1), 1, 'a'), None))

    def test_large_and_missing_inputs(self):
        records = list(corpus(10003).records)
        records.append(TextRecord(NativeTextRef('source', 'rev', 'missing'), ResultStatus.NULL))
        records.append(TextRecord.from_text(NativeTextRef('source', 'rev', 'long'), '⚡' * 100000))
        plan = ChunkPlan.create(TextCorpus('large', records), 127, 'length')
        count = total = 0
        for chunk in process_chunks(plan, lambda r: len(r.original_text or '')):
            self.assertLessEqual(len(chunk.values), 127)
            count += len(chunk.values)
            total += sum(chunk.values)
        self.assertEqual(count, 10005)
        self.assertGreater(total, 100000)
