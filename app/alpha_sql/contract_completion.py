"""Complete multi-clause obligations before structural validation."""
import re
from functools import lru_cache
from rapidfuzz.distance import Levenshtein
from app.alpha_sql.table_contract import contract_schema
from app.alpha_sql.semantic_contract import FilterPredicate
from app.database.connection import get_connection
from app.database.schema_reader import quote_identifier


@lru_cache(maxsize=1)
def categorical_values():
    connection=get_connection()
    try:
        return tuple((table,c['column_name'],str(row[0]))
            for table,info in contract_schema()['tables'].items()
            for c in info['columns'] if c['column_name'].endswith(('_status','_category'))
            for row in connection.execute(f"SELECT DISTINCT {quote_identifier(c['column_name'])} FROM {quote_identifier(table)} WHERE {quote_identifier(c['column_name'])} IS NOT NULL"))
    finally:connection.close()


def noun_pattern(prefix):
    words=prefix.replace('_',' ').split()
    last=words[-1]
    plural=last[:-1]+'ies' if last.endswith('y') else last+'s'
    return re.escape(' '.join(words[:-1]))+(r'\s+' if len(words)>1 else '')+rf'(?:{re.escape(last)}|{re.escape(plural)})'


def complete_predicates(intent):
    question=intent.question
    found={}
    for table,column,value in categorical_values():
        prefix=column.rsplit('_',1)[0]
        noun=noun_pattern(prefix)
        if column.endswith('_status'):
            patterns=[rf'\b(?P<value>[\w-]+)\s+(?:construction\s+|project\s+)?{noun}\b',
                      rf'\b{noun}\s+(?:\w+\s+)?(?:marked\s+as|status\s+(?:is|=)|is|are)\s+(?P<value>[\w-]+)\b']
        else:
            patterns=[rf'\b(?P<value>[\w-]+(?:\s+and\s+[\w-]+)?)\s+{noun}\b']
        for pattern in patterns:
            for match in re.finditer(pattern,question,re.I):
                raw=match['value']
                for part in re.split(r'\s+and\s+',raw,flags=re.I):
                    if Levenshtein.normalized_similarity(part.casefold(),value.casefold())>=.78:
                        found.setdefault(f'{table}.{column}',set()).add(value)
    intent.categorical_predicates=tuple(FilterPredicate(column,'=' if len(values)==1 else 'IN',next(iter(values)) if len(values)==1 else tuple(sorted(values))) for column,values in sorted(found.items()))
    return intent
