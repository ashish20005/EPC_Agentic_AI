"""Action formats used by the existing Alpha-SQL parsers, with current schema rules."""
from app.alpha_sql.actions import ActionType

ACTION_PROMPTS = {
    ActionType.QUESTION_REPHRASING: '''Rewrite the question without changing its meaning.
Preserve every clause and literal. Do not invent filters or schema fields.
Return REPHRASED_QUESTION: followed by the question, then CONDITIONS:
with one filter per dash-prefixed line, or - None. Sorting is not a filter.''',
    ActionType.SCHEMA_SELECTION: '''Choose the minimum live tables and columns.
Use only relationships explicitly listed in DATABASE SCHEMA.
Return TABLES:, COLUMNS:, RELATIONSHIPS: with dash-prefixed entries.
Columns must be table.column and relationships table.column = table.column.
Return - None for no relationships. Do not generate SQL or literal filters.''',
    ActionType.COLUMN_VALUE_IDENTIFICATION: '''Identify only filters asked for by the user.
Use exact literals from RETRIEVED DATABASE VALUES, preserving their column owner.
Table/topic names are not filter values. Do not invent statuses or entity names.
Return FILTERS: with dash-prefixed table.column operator value entries
or - None. Quote text values; do not quote numeric values. No SQL query.''',
    ActionType.COLUMN_FUNCTION_IDENTIFICATION: '''Identify the SQL operations required
by the question: aggregate functions, grouping, order, limits, date expressions.
Use live schema fields. Preserve aggregate grain and avoid sibling join inflation.
Do not add ordering or limits the user did not request.
Return FUNCTIONS: with dash-prefixed operations or - None.''',
    ActionType.SQL_GENERATION: '''Generate exactly one read-only SQLite SELECT or WITH
query using the live schema, grounded filters and requested operations.
Return only SQL. Select only requested output fields; use qualified table.* for
all-details requests. Do not invent joins, filters, ordering, limits or values.''',
    ActionType.SQL_REVISION: '''Repair the current SQL using execution feedback.
Preserve the complete original request and grounded filters. Use only live
schema fields and declared relationships. Return only one SELECT or WITH query.''',
    ActionType.TERMINATION: '''Return only the latest SQL, unchanged. No explanation.''',
}
