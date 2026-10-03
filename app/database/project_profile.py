"""Wrench workbook vocabulary and documented logical relationships.

Excel imports do not declare SQLite foreign keys. These relationships are
explicit metadata, checked against the loaded schema; never inferred from
similar column names. Document-to-WBS task keys were verified against the current workbook database.
"""
import re

TABLE_ALIASES = {
    'projectdetails': ('project details', 'projects', 'project'),
    'documenttaskdetails': ('document tasks', 'document task', 'documents', 'document', 'workflow'),
    'wbstaskdetails': ('wbs tasks', 'wbs task', 'wbs', 'tasks', 'task', 'activities', 'activity', 'milestones', 'milestone'),
    'projectresources': ('project resources', 'resources', 'resource', 'users', 'staff'),
}
RELATIONSHIPS = (
    ('documenttaskdetails', 'taskkey', 'wbstaskdetails', 'key'),
    ('documenttaskdetails', 'projectkey', 'projectdetails', 'projectkey'),
    ('wbstaskdetails', 'projectkey', 'projectdetails', 'projectkey'),
    ('projectresources', 'project_key', 'projectdetails', 'projectkey'),
)
COLUMN_ALIASES = {
    'projectdescription': ('project name', 'project description'),
    'projectid': ('project id',), 'projectkey': ('project key',),
    'projectmanager': ('project manager',), 'client': ('client name',),
    'name': ('task name', 'wbs name'), 'key': ('wbs key', 'task key'),
    'number': ('document number',), 'description': ('document description',),
    'username': ('user name', 'resource name'), 'loginname': ('login name',),
    'actualpercentage': ('actual percentage', 'actual progress'),
    'planpercentage': ('planned percentage', 'planned progress'),
    'forecastpercentage': ('forecast percentage', 'forecast progress'),
    'planstartdate': ('planned start date',), 'planfinishdate': ('planned finish date',),
    'actualcost': ('actual cost',), 'ismilestone': ('is milestone',),
}
# Used only to separate packed workbook headers into natural-language labels.
WORDS = sorted(set(('project document task details internal revision current workflow event '
    'next issue purpose description run status stage activated actual plan planned forecast '
    'start finish end date percentage completion contractual submitted approved invoice '
    'company currency total safe safety man hours count observation checklist incident '
    'quality open engg rescheduled activity wise budget quantity scheduled contribution '
    'towards parent path genealogy string dashboard items epc category level discipline '
    'code login user name manager key id location group origin resource aging days cost '
    'amount client number summary milestone subcontractors vendors assets staffs workmen '
    'outstanding estimate weightage work package uom scope rce pms jcr as on').split()), key=len, reverse=True)

def column_label(name):
    parts = []
    for chunk in name.split('_'):
        while chunk:
            word = next((w for w in WORDS if chunk.startswith(w)), None)
            if word is None:
                parts.append(chunk)
                break
            parts.append(word)
            chunk = chunk[len(word):]
    return ' '.join(parts)

def is_wrench_schema(schema=None):
    if schema is None:
        from app.alpha_sql.table_contract import contract_schema
        schema = contract_schema()
    return set(TABLE_ALIASES) <= set(schema['tables'])

def mentioned_tables(question):
    q = question.casefold().replace('_', ' ')
    found = set()
    # Long phrases consume their spans before the generic word "project".
    aliases = sorted(((a, t) for t, aa in TABLE_ALIASES.items() for a in (t, *aa)), key=lambda x: len(x[0]), reverse=True)
    for alias, table in aliases:
        pattern = r'\b' + re.escape(alias) + r'\b'
        if re.search(pattern, q):
            found.add(table)
            q = re.sub(pattern, ' ', q)
    # Misspelled ("wbtaskdetails") or glued ("insideprojectdetails") names.
    from app.alpha_sql.schema_resolution import find_table_tokens
    found.update(table for _start, _end, table, _replacement in find_table_tokens(q))
    return found

def projection_registry(schema):
    columns = {c['column_name'] for t in schema['tables'].values() for c in t['columns']}
    return tuple((tuple(dict.fromkeys((c, column_label(c), *COLUMN_ALIASES.get(c, ())))), c) for c in sorted(columns))

GUIDANCE = '''This is the Wrench LNT workbook database.
projectdetails contains project totals, project dates and completion metrics.
documenttaskdetails contains document numbers, workflow stages and approval status.
wbstaskdetails contains WBS tasks, dates, progress, quantities and activity budgets.
projectresources contains people, logins, designations and disciplines.
projectdetails.vendors and subcontractors are counts, not separate entity tables.
Use only the supplied live schema. Do not invent purchase orders, expense rows,
vendor names, contractor names, approved_budget or project_status.
Use only the declared project-key relationships. A shared project does not prove
a resource is assigned to a particular task. Do not invent resource-to-task assignments.
Document tasks reference WBS tasks through documenttaskdetails.taskkey = wbstaskdetails.key.
For a document-specific task request, use that task link, not shared project membership.
Preaggregate sibling detail tables before combining counts or totals.
Percentage units are not confirmed by the source workbook. Return stored values
unchanged unless explicit column unit metadata establishes a conversion.
Use SQLite date functions on the timestamp text. Choose the date and progress
field requested by the user; contractual, planned, forecast and actual differ.
Treat document status and workflowrunstatus as different fields. Ground status
and name literals in retrieved values; never substitute old example values.'''
