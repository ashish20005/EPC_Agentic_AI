import sqlite3
import unittest
from unittest.mock import patch
from app.value_retrieval import index


class FullCoverageTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.db.execute('CREATE TABLE example (id INTEGER, value, note TEXT)')
        self.rows = [(1, None, ''), (2, 0, '東京'), (3, -1.25, '---'),
                     (4, '0', 'Repeat'), (5, b'\x00\xff', 'Repeat'), (6, '', ' ')]
        self.db.executemany('INSERT INTO example VALUES (?,?,?)', self.rows)
        self.db.commit()
        self.schema = [{'column_name': n} for n in ('id', 'value', 'note')]

    def test_every_cell_represented_and_inserted(self):
        # Keep the in-memory fixture open while the loader owns its connection.
        class Borrowed:
            def execute(_, *args): return self.db.execute(*args)
            def close(_): pass
        with patch.object(index, 'get_connection', return_value=Borrowed()), \
             patch.object(index, 'get_table_names', return_value=['example']), \
             patch.object(index, 'get_table_columns', return_value=self.schema):
            built = index.build_value_lsh_index()
        entries = list(built.values_by_id.values())
        self.assertEqual(sum(v.cell_count for v in entries), len(self.rows)*3)
        for col, name in enumerate(('id', 'value', 'note')):
            for row in self.rows:
                self.assertTrue(any(v.column_name == name and type(v.value) is type(row[col])
                                    and v.value == row[col] for v in entries))
        self.assertTrue(all(k in built.lsh for k in built.values_by_id))
        self.assertEqual(len(built.signatures_by_id), len(entries))
        self.assertTrue(any(v.value == '東京' for v in built.query('東京')))
        self.assertTrue(any(v.value == '---' for v in built.query('---')))
        self.assertTrue(any(v.value == -1.25 for v in built.query('-1.25')))
        self.assertEqual(next(v.cell_count for v in entries if v.value == 'Repeat'), 2)

    def tearDown(self):
        self.db.close()


if __name__ == '__main__': unittest.main()
