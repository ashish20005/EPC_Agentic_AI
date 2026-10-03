"""Read-only coverage audit and human-readable export of the RAM LSH index."""
import argparse
from collections import Counter
import json
from pathlib import Path
from app.database.connection import get_connection
from app.database.schema_reader import get_table_names, get_table_columns, quote_identifier
from app.value_retrieval.retriever import get_value_index


def export(destination):
    destination=Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    index=get_value_index()
    coverage=[]
    connection=get_connection()
    try:
        for table in get_table_names():
            rows=connection.execute(f'SELECT COUNT(*) FROM {quote_identifier(table)}').fetchone()[0]
            columns=get_table_columns(table)
            entries=[v for v in index.values_by_id.values() if v.table_name==table]
            counts=Counter()
            for v in entries: counts[v.column_name]+=v.cell_count
            for c in columns:
                assert counts[c['column_name']]==rows, (table,c,counts)
            output=[]
            for v in entries:
                assert v.value_id in index.lsh and v.value_id in index.signatures_by_id
                output.append(dict(value_id=v.value_id,column=v.column_name,value=v.value,
                    storage_type=v.storage_type,occurrences=v.cell_count,normalized_value=v.normalized_value,
                    bucket_keys=[key.hex() for key in index.lsh.keys.get(v.value_id)]))
            (destination/f'{table}.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,
                default=lambda x: {'hex':x.hex()} if isinstance(x,bytes) else str(x)),encoding='utf-8')
            coverage.append(dict(table=table,rows=rows,columns=len(columns),database_cells=rows*len(columns),
                indexed_cells=sum(counts.values()),distinct_entries=len(entries),all_entries_in_lsh=True))
    finally:
        connection.close()
    summary=dict(tables=coverage,database_cells=sum(t['database_cells'] for t in coverage),
                 indexed_cells=sum(t['indexed_cells'] for t in coverage),distinct_entries=len(index.values_by_id),
                 note='Read-only export. Runtime index remains in RAM; repeated values share an entry. NULL and blanks are represented but are not spelling targets.')
    (destination/'coverage.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='artifacts/value_index_view')
    export(parser.parse_args().output)
