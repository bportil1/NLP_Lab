import unittest
from dataclasses import FrozenInstanceError
from hashlib import sha256

from nlp_lab.contracts import (ContractError, MatrixTextBinding, NativeTextRef,
                               ResultStatus, TextSelection)
from nlp_lab.corpus import TextRecord, TextCorpus


def native(unit='u1', revision='1'):
    return NativeTextRef('source', revision, unit)


def selection(rows=('r2', 'r1'), cols=('procedure', 'notes')):
    digest = sha256(b'fixture').hexdigest()
    return TextSelection(MatrixTextBinding('ml_lab', 'a', 'r1', digest, digest), cols, rows)


class CorpusTests(unittest.TestCase):
    def test_original_text_and_states(self):
        text = '  Check pins 1, 2, 3\r\nreset ⚡; then retest\x00 '
        r = TextRecord.from_text(native(), text)
        self.assertEqual(r.original_text, text)
        self.assertEqual(r.status, ResultStatus.OK)
        self.assertEqual(r.text_sha256, sha256(text.encode()).hexdigest())
        self.assertEqual(TextRecord.from_text(native(), ' ').status, ResultStatus.OK)
        empty = TextRecord.from_text(native(), '')
        absent = TextRecord(native(), ResultStatus.ABSENT)
        null = TextRecord(native(), ResultStatus.NULL)
        self.assertEqual(empty.status, ResultStatus.EMPTY)
        self.assertEqual(len({TextCorpus('c', (x,)).corpus_sha256 for x in (empty, absent, null)}), 3)
        self.assertEqual(empty.record_id, absent.record_id)
        self.assertIsNone(null.text_sha256)
        for status, value in ((ResultStatus.OK, ''), (ResultStatus.EMPTY, ' '),
                              (ResultStatus.NULL, ''), (ResultStatus.ABSENT, 1),
                              (ResultStatus.FAILED, None), (ResultStatus.NO_TOKENS, ''),
                              ('ok', 'x'), (ResultStatus.OK, '\ud800')):
            with self.subTest(status=status), self.assertRaises(ContractError):
                TextRecord(native(), status, value)
        with self.assertRaises(ContractError):
            TextRecord.from_text(native(), None)

    def test_immutable_revision_identity_and_spans(self):
        r = TextRecord.from_text(native(), 'é⚡ reset')
        s = r.span(3, 8)
        self.assertEqual(r.extract(s), 'reset')
        self.assertEqual(r.record_id, TextRecord.from_text(native(), 'changed').record_id)
        self.assertNotEqual(r.record_id, TextRecord.from_text(native(revision='2'), r.original_text).record_id)
        for other in (TextRecord.from_text(native('u2'), r.original_text),
                      TextRecord.from_text(native(), 'changed')):
            with self.assertRaises(ContractError):
                other.extract(s)
        with self.assertRaises(ContractError):
            r.span(0, 100)
        with self.assertRaises(ContractError):
            TextRecord(native(), ResultStatus.NULL).span(0, 1)
        with self.assertRaises(FrozenInstanceError):
            r.original_text = 'modified'
        with self.assertRaises(ContractError):
            NativeTextRef('', '1', 'unit')

    def test_native_corpus_order_and_content(self):
        a, b = (TextRecord.from_text(native(u), 'same') for u in ('a', 'b'))
        original = [a, b]
        c = TextCorpus('c', original)
        original.clear()
        self.assertEqual(c.records, (a, b))
        self.assertNotEqual(a.record_id, b.record_id)
        self.assertEqual(c.corpus_sha256, TextCorpus.create('c', iter((a, b))).corpus_sha256)
        self.assertNotEqual(c.corpus_sha256, TextCorpus('c', (b, a)).corpus_sha256)
        self.assertNotEqual(c.corpus_sha256, TextCorpus('c', (TextRecord.from_text(native('a'), 'new'), b)).corpus_sha256)
        with self.assertRaises(ContractError):
            TextCorpus('c', (a, TextRecord.from_text(native('a'), 'changed')))
        with self.assertRaises(FrozenInstanceError):
            c.records = ()
        self.assertEqual(TextCorpus('empty', ()).records, ())

    def test_matrix_selection_complete_order_and_binding(self):
        s = selection()
        a = TextRecord.from_text(s.cell('r2', 'procedure'), 'Check, reset')
        b = TextRecord(s.cell('r2', 'notes'), ResultStatus.NULL)
        c = TextRecord(s.cell('r1', 'procedure'), ResultStatus.ABSENT)
        d = TextRecord.from_text(s.cell('r1', 'notes'), '')
        corpus = TextCorpus('matrix', [a, b, c, d], s)
        self.assertEqual(corpus.records, (a, b, c, d))
        self.assertEqual(a.extract(a.span(7, 12)), 'reset')
        self.assertNotEqual(a.record_id, b.record_id)
        for records, selected in (((a, b, c), s), ((b, a, c, d), s), ((a, b, c, d), None),
                                  ((a, b, c, TextRecord.from_text(native(), '')), s),
                                  ((a, b, c, d), selection(rows=('r1', 'r2')))):
            with self.assertRaises(ContractError):
                TextCorpus('matrix', records, selected)
        self.assertEqual(TextCorpus('empty', (), selection(rows=())).records, ())

    def test_no_arbitrary_record_or_text_ceiling(self):
        text = '⚡, check; reset\n' * 10000
        records = [TextRecord.from_text(native('long'), text)]
        records.extend(TextRecord.from_text(native(str(i)), 'x') for i in range(10001))
        corpus = TextCorpus('large', records)
        self.assertEqual(len(corpus.records), 10002)
        self.assertEqual(corpus.records[0].original_text, text)


# Reuse the existing source-contract test fixture, not a second export format.
import test_contracts as fixtures


@unittest.skipUnless(fixtures.SHARED, 'Compatible local PAH_Shared source required')
class SharedCorpusTests(unittest.TestCase):
    def test_corpus_from_actual_decoded_shared_cells(self):
        import csv
        from io import StringIO
        import pah_shared as shared
        from nlp_lab.contracts import bind_matrix_text_selection

        for fmt in ('csv', 'tsv'):
            with self.subTest(fmt=fmt):
                payload = fixtures.SharedBindingTests().export(fmt)
                s = bind_matrix_text_selection(payload, column_ids=['procedure', 'notes'],
                                               row_ids=['r3', 'r2', 'r1'])
                rows = shared.decode_matrix_delimited_records(
                    csv.reader(StringIO(payload['text'], newline=''), delimiter=',' if fmt == 'csv' else '\t'),
                    payload['manifest'])['rows']
                values = {r['id']: r['values'] for r in rows}
                # Test composition only: this is not a production ingestion adapter.
                records = []
                for row in s.row_ids:
                    for col in s.column_ids:
                        ref = s.cell(row, col)
                        if col not in values[row]:
                            records.append(TextRecord(ref, ResultStatus.ABSENT))
                        elif values[row][col] is None:
                            records.append(TextRecord(ref, ResultStatus.NULL))
                        else:
                            records.append(TextRecord.from_text(ref, values[row][col]))
                c = TextCorpus('shared', records, s)
                self.assertEqual([r.status for r in c.records], [
                    ResultStatus.ABSENT, ResultStatus.OK, ResultStatus.NULL,
                    ResultStatus.ABSENT, ResultStatus.OK, ResultStatus.EMPTY])
                self.assertEqual(c.records[1].original_text, r'\N')
                self.assertEqual(c.records[4].original_text, 'Checked pins 1, 2\nreset ⚡')
