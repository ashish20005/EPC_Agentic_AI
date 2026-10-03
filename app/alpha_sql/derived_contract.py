"""Resolve requested aggregate expressions against the live schema."""
import re
from app.alpha_sql.semantic_contract import DerivedOutput, AggregateSpec, GroupSpec
from app.alpha_sql.table_contract import contract_schema

def singular(text):
    return ' '.join(word[:-1] if word.endswith('s') else word for word in text.replace('_',' ').lower().split())

def populate_derived_outputs(intent, schema=None):
    from app.alpha_sql.question_intent import _direct_output_scopes
    tables=(schema or contract_schema())['tables']
    outputs=[]
    scopes=_direct_output_scopes(intent.question)
    for scope in scopes:
        for match in re.finditer(r"\b(total|sum of|average|mean|count of|number of|minimum|maximum)\s+(?:the\s+)?([^,;.]+?)(?=,|;|\.|\band\b|\bwhere\b|$)",scope,re.I):
            operation={'total':'SUM','sum of':'SUM','average':'AVG','mean':'AVG','count of':'COUNT','number of':'COUNT','minimum':'MIN','maximum':'MAX'}[match[1].lower()]
            label=singular(match[2].strip())
            choices=[]
            for table,info in tables.items():
                for column in info['columns']:
                    name=column['column_name']
                    if name.endswith('_id') or not any(t in column['data_type'].upper() for t in ('INT','REAL','NUM','DEC','FLOAT','DOUBLE')):
                        continue
                    column_label=singular(name)
                    table_label=singular(table)
                    if label==column_label or label==table_label or table_label.endswith(' '+label) or label==table_label+' '+column_label:
                        choices.append((table,name))
            if len(choices)!=1:
                continue
            table,column=choices[0]
            # A detail aggregate belongs to its declared parent key. Multiple
            # parents require explicit disambiguation instead of a guessed grain.
            fks=tables[table].get('foreign_keys',[])
            grain=tuple(f"{table}.{fk['from_column']}" for fk in fks) if len(fks)==1 else ()
            alias=re.sub(r'[^a-z0-9]+','_',match[0].lower()).strip('_')
            source=f'{table}.{column}'
            outputs.append(DerivedOutput(alias,f'{operation}({source})',grain,(source,)))
    # Existing semantic calculations retain their public aliases; their source
    # expressions now also participate in the canonical contract.
    if intent.require_sum_expenses and 'total_expenses' in intent.required_output_columns:
        if not any(o.expression=='SUM(project_expenses.amount)' for o in outputs):
            outputs.append(DerivedOutput('total_expenses','SUM(project_expenses.amount)',('project_expenses.project_id',),('project_expenses.amount',)))
    for output in outputs:
        if output.expression=='SUM(project_expenses.amount)' and output.alias!='total_expenses':
            intent.required_output_columns.discard('total_expenses')
        intent.required_output_columns.add(output.alias)
    intent.derived_outputs=tuple(outputs)
    intent.aggregates=tuple(AggregateSpec(o.expression.split('(')[0],o.source_columns[0],o.grain) for o in outputs)
    intent.grouping=tuple(GroupSpec(o.grain) for o in outputs if o.grain)
    return intent
