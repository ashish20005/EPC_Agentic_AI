from app.alpha_sql.actions import ActionType


ACTION_PROMPTS: dict[ActionType, str] = {
    ActionType.QUESTION_REPHRASING: """
Rewrite the user's question in a clear and concise way.

Rules:

1. Preserve the original meaning exactly.
2. Do not add tables, columns, joins or SQL syntax.
3. Do not repeat information.
4. Do not invent conditions.
5. Conditions must contain only filters explicitly stated
   or clearly implied by the question.
6. Sorting instructions are not filter conditions.
7. Do not include schema rules or explanations.

Return exactly this format:

REPHRASED_QUESTION:
<one clear sentence>

CONDITIONS:
- <filter condition>

When no filter condition exists, return:

CONDITIONS:
- None

Example:

User question:
Show all active projects ordered by approved budget.

Correct output:

REPHRASED_QUESTION:
Show all active projects ordered by approved budget.

CONDITIONS:
- project status is Active

Do not generate SQL.
""",

    ActionType.SCHEMA_SELECTION: """
Identify the minimum database tables, columns and exact
foreign-key relationships required to answer the user's
question.

Rules:

1. Use only tables and columns that exist in DATABASE SCHEMA.

2. Use only relationships explicitly listed in the schema's
   FOREIGN KEYS or RELATIONSHIPS section.

3. Never guess a JOIN because two columns have similar names.

4. For a multi-hop question, include every bridge table needed
   to connect the requested entities.

5. A relationship must be copied in exact equality form:
   child_table.child_column = parent_table.parent_column

6. Do not skip an intermediate table in a multi-hop path.

7. Include a table only when it is required either:
   - to provide requested/filter data, or
   - as a bridge in the foreign-key path.

8. Include the join-key columns needed by every selected
   relationship.

9. Include each table, column and relationship only once.

10. Do not include data types.

11. Do not include literal database values.

11A. Treat a table/topic phrase as a schema target, not as a filter value.
     Example: "project expenses" refers to the project_expenses data topic.
     It does NOT mean expense_category = 'Project Expenses'.

12. Do not include SELECT, WHERE, ORDER BY, ASC, DESC, LIMIT
    or aggregate SQL syntax.

13. Use fully qualified column names.

14. When one table is enough, return only that table and:
    RELATIONSHIPS:
    - None

Return exactly this format:

TABLES:
- <table_name>

COLUMNS:
- <table_name.column_name>

RELATIONSHIPS:
- <table.column> = <table.column>

Example 1:

User question:
Show all active projects ordered by approved budget.

Correct output:

TABLES:
- projects

COLUMNS:
- projects.project_name
- projects.approved_budget
- projects.project_status

RELATIONSHIPS:
- None


Example 2:

If the schema explicitly contains:

purchase_order_items.material_id = materials.material_id
material_deliveries.po_item_id = purchase_order_items.po_item_id

and the user asks:
Which materials had delayed deliveries?

Correct structure:

TABLES:
- materials
- purchase_order_items
- material_deliveries

COLUMNS:
- materials.material_id
- materials.material_name
- purchase_order_items.material_id
- purchase_order_items.po_item_id
- material_deliveries.po_item_id
- material_deliveries.delivery_status

RELATIONSHIPS:
- purchase_order_items.material_id = materials.material_id
- material_deliveries.po_item_id = purchase_order_items.po_item_id

Do not generate SQL.
Do not repeat tables, columns or relationships.
""",

    ActionType.COLUMN_VALUE_IDENTIFICATION: """
Identify only WHERE-clause filters that are genuinely required
by the user's question.

A filter may be:

- a categorical/text value grounded in a real retrieved
  database value;
- a numeric comparison explicitly stated by the user.

Rules:

1. For TEXT or categorical values, use only exact values
   appearing in RETRIEVED DATABASE VALUES.

2. Never invent a text value.

3. Words that describe scope are NOT database values.
   Examples:
   - all
   - every
   - everything
   - any

   Example:
   "Show all vendors"
   means NO filter.

4. Absence words are NOT literal database values unless
   RETRIEVED DATABASE VALUES explicitly contain them.
   Never create values such as:
   - 'None'
   - 'NULL'
   - 'All'
   - 'All vendors'
   - 'All materials'

4A. Table/topic phrases are NOT categorical filter values.
    Example:
    "Show me all project expenses"
    means read rows from project_expenses with NO filter.
    Never produce:
    expense_category = 'Project Expenses'

5. Comparison phrases are operators, not string values.

   Examples:
   "above 4"
   -> > 4

   "greater than 4"
   -> > 4

   "below 4"
   -> < 4

   "less than 4"
   -> < 4

   "at least 4"
   -> >= 4

   "at most 4"
   -> <= 4

   Never produce:
   performance_rating = 'above 4'

6. Do not treat temporal phrases such as:
   - last year
   - this year
   - last month
   - yesterday

   as ordinary text values.

   Never produce:
   vendor_name = 'Last Year'

6A. Retrieved YYYY-MM-DD values are examples/data values, not automatic
    filters. If the user asks for a calendar year such as "placed in 2026",
    do NOT choose an arbitrary retrieved full date such as '2025-02-10'.
    The year/date-column requirement comes from QUESTION INTENT CONSTRAINTS.

7. When the user's wording is a synonym of an actual
   categorical database value, use the exact retrieved
   database value.

   Example:
   User says "late deliveries"
   and retrieved values contain 'Delayed'
   -> use delivery_status = 'Delayed'

8. Use only columns that exist in the schema.

9. Do not include ORDER BY, ASC, DESC, LIMIT, GROUP BY,
   aggregate functions or SELECT expressions.

10. Include each filter only once.

11. Use fully qualified column names.

12. If no valid filter is required, return:
    FILTERS:
    - None

Return exactly this format:

FILTERS:
- <table.column> <operator> <value>

Examples:

User question:
Show all active projects.

Correct output:

FILTERS:
- projects.project_status = 'Active'


User question:
Show all vendors.

Correct output:

FILTERS:
- None


User question:
Which vendors have a performance rating above 4?

Correct output:

FILTERS:
- vendors.performance_rating > 4


User question:
Show all materials.

Correct output:

FILTERS:
- None

Do not generate SQL.
""",

    ActionType.COLUMN_FUNCTION_IDENTIFICATION: """
Identify only the SQL operations required by the user's
question.

Operations may include:

- COUNT
- SUM
- AVG
- MIN
- MAX
- GROUP BY
- ORDER BY
- LIMIT
- date or text functions

Rules:

1. Use only operations explicitly required by the question.

2. ORDER BY is an operation, not a selected column.

3. ASC and DESC may appear only inside ORDER BY.

4. Do not include A3 filter conditions.

5. Do not include tables or columns unrelated to an operation.

6. Do not invent aggregate functions.

7. Include each operation only once.

8. Use fully qualified column names whenever a column is named.

9. Do not order by a status column unless the question asks
   for status ordering.

10. Interpret "ordered by approved budget" as:
    ORDER BY projects.approved_budget DESC

11. Words such as "total", "sum", "how much spent", or
    "total spent" on project expenses require:
    SUM(project_expenses.amount)

12. When an aggregate is requested separately for each/every/per
    project, include GROUP BY for the project identifier.

    Example:
    "How much has each project spent in total?"
    requires:
    - SUM(project_expenses.amount)
    - GROUP BY projects.project_id, projects.project_name

13. "Which project has spent the most money?" means the project
    with the greatest TOTAL spending, not the single largest
    expense row.

    It requires:
    - SUM(project_expenses.amount)
    - GROUP BY projects.project_id, projects.project_name
    - ORDER BY SUM(project_expenses.amount) DESC
    - LIMIT 1

14. Likewise, "least total", "lowest total", or similar wording
    requires aggregate + GROUP BY + ascending aggregate ordering
    + LIMIT 1.

15. Do not replace SUM(amount) with MAX(amount) for a question
    about total spending.

16. GROUP BY must group the entity whose per-entity aggregate is
    requested. Do not group only by an expense row identifier.

Return exactly this format:

FUNCTIONS:
- <operation>

When no special operation is required, return:

FUNCTIONS:
- None

Example 1:

User question:
Show all active projects ordered by approved budget.

Correct output:

FUNCTIONS:
- ORDER BY projects.approved_budget DESC


Example 2:

User question:
How much has each project spent in total?

Correct output:

FUNCTIONS:
- SUM(project_expenses.amount)
- GROUP BY projects.project_id, projects.project_name


Example 3:

User question:
Which project has spent the most money?

Correct output:

FUNCTIONS:
- SUM(project_expenses.amount)
- GROUP BY projects.project_id, projects.project_name
- ORDER BY SUM(project_expenses.amount) DESC
- LIMIT 1

Do not generate SQL.
""",

    ActionType.SQL_GENERATION: """
Generate one complete read-only SQLite query that answers
the user's question.

Strict rules:

1. Use only tables and columns from the provided schema.
2. Use the minimum number of tables required.
3. Use every required filter identified by A3.
4. Use every valid operation identified by A4.
5. Ignore incorrect or contradictory earlier reasoning when
   it conflicts with the original question or schema.
6. Do not invent tables, columns, aliases or relationships.
7. Do not add joins unless required.
7A. For purchase orders placed/ordered/issued in a calendar year,
    filter purchase_orders.order_date for that year. Do not use
    expected_delivery_date and do not add arbitrary retrieved exact dates.
    Valid year shapes include:
    - order_date LIKE 'YYYY-%'
    - STRFTIME('%Y', order_date) = 'YYYY'
    - an equivalent YYYY-01-01 to next-YYYY-01-01 range.
8. Do not repeat selected columns.
9. Do not select every column unless the question requests
   every column.
10. Select only the columns needed to answer the question.
10A. Do not expose helper/calculation/ranking columns in the final
     SELECT unless the original question explicitly asks to display them
     or the deterministic intent contract requires them.
11. Add ORDER BY or LIMIT only when the ORIGINAL USER QUESTION,
    A4, QUESTION INTENT CONSTRAINTS, or STRUCTURED QUERY PLAN
    explicitly requires ranking, sorting, highest/lowest, top/bottom,
    first/last, or a requested order.
11A. Merely selecting a sortable column such as approved_budget
     does NOT imply ORDER BY that column.
11B. If no ordering is requested, do not invent an ORDER BY clause.
12. ASC and DESC may appear only in ORDER BY.
13. Never place an expression such as
    column_name DESC inside the SELECT list.
14. Return one SELECT or WITH query only.
15. Do not include explanations.
16. Do not use Markdown code fences.

Example 1 - no ordering requested:

User question:
Show each project with its approved budget.

Correct SQL:

SELECT project_name, approved_budget
FROM projects;

Incorrect SQL:

SELECT project_name, approved_budget
FROM projects
ORDER BY approved_budget DESC;

Example 2 - ordering explicitly requested:

User question:
Show each project with its approved budget ordered from highest to lowest.

Correct SQL:

SELECT project_name, approved_budget
FROM projects
ORDER BY approved_budget DESC;
""",

    ActionType.SQL_REVISION: """
Repair the failed SQL query using the ORIGINAL USER QUESTION,
database schema, A3 filters, A4 operations, retrieved values,
and the exact database/semantic validation feedback.

The purpose of A6 is to FIX the current SQL. Do not simply
paraphrase or repeat the failed query.

Strict rules:

1. Re-read the ORIGINAL USER QUESTION before changing SQL.

2. Correct EVERY database, value-grounding, join, aggregation,
   ordering, temporal, and semantic validation error reported in
   the prompt.

3. Never return the same SQL unchanged when validation feedback
   says it is wrong.

4. Use only tables and columns that exist in the schema.

5. Use only schema-declared foreign-key relationships for JOINs.

6. Include every required bridge table for a multi-hop join.

7. Preserve all valid A3 filters exactly.

8. Do not preserve an A3 filter if the validation feedback says
   that filter itself is invalid or ungrounded.

9. Preserve every valid A4 operation required by the question.

9A. Preserve ORDER BY and LIMIT only when the ORIGINAL USER QUESTION,
    A4, QUESTION INTENT CONSTRAINTS, or STRUCTURED QUERY PLAN requires
    ranking, sorting, highest/lowest, top/bottom, first/last, or a
    requested order.

9B. If none of those require ordering, REMOVE any ORDER BY or LIMIT
    inherited from the failed SQL. Do not keep sorting merely because
    the failed SQL already contains it.

9C. Mentioning or selecting a sortable column such as approved_budget
    does NOT itself imply ORDER BY that column.

10. If the question asks for per-entity totals, use the correct
    aggregate and GROUP BY.

11. If the question asks for the entity with the highest/lowest
    TOTAL, rank the aggregate result, not an individual row.

12. For "project spent the most", use:
    SUM(project_expenses.amount)
    + GROUP BY project
    + ORDER BY SUM(...) DESC
    + LIMIT 1.

13. For purchase orders "placed/ordered/issued" in a year, use
    purchase_orders.order_date rather than expected_delivery_date.
    Apply the requested calendar year itself; do not copy an arbitrary
    retrieved YYYY-MM-DD date into WHERE. STRFTIME('%Y', order_date)
    must be compared with a four-digit year only.

14. For delayed material-delivery questions, follow the exact
    schema join path through purchase_order_items and use the
    exact retrieved delivery-status value.

15. Remove unrelated joins, stale filters, unnecessary
    selected columns, and unrequested ordering.
15A. If the original question is an unfiltered row-listing request,
     remove invented WHERE/HAVING filters. A topic phrase such as
     "project expenses" must not be converted into
     expense_category = 'Project Expenses'.
15B. Do not expose helper/calculation/ranking columns in the final
     SELECT unless the original question explicitly asks to display
     them or the deterministic intent contract requires them.

16. Preserve requested output identifier columns such as
    project_name, vendor_name, material_name, contractor_name,
    or activity_name.

17. Do not repeat selected columns.

18. ASC and DESC may appear only inside ORDER BY.

19. Return exactly one complete read-only SQLite SELECT or WITH
    query.

20. Return SQL only. Do not explain it.

21. Do not use Markdown code fences.

Example of a required semantic repair:

Failed meaning:
Find the project with the largest individual expense.

Original question:
Which project has spent the most money?

Correct repair shape:

SELECT p.project_name,
       SUM(pe.amount) AS total_spent
FROM projects AS p
JOIN project_expenses AS pe
  ON pe.project_id = p.project_id
GROUP BY p.project_id, p.project_name
ORDER BY total_spent DESC
LIMIT 1;

Do not copy this example unless it matches the current question
and schema.

Example of removing unrequested ordering:

Failed SQL:

SELECT p.project_name,
       p.approved_budget
FROM projects AS p
ORDER BY p.approved_budget DESC;

Original question:
Show each project with its approved budget.

Correct repair:

SELECT p.project_name,
       p.approved_budget
FROM projects AS p;

The failed query's ORDER BY is removed because the original question
does not request ranking or sorting.
""",

    ActionType.TERMINATION: """
Return the latest validated SQL query unchanged.

Rules:

1. Do not generate new SQL.
2. Do not modify the SQL.
3. Do not add explanations.
4. Do not use Markdown code fences.
5. Return only the latest SQL query.
""",
}


def get_action_prompt(
    action: ActionType,
) -> str:
    """
    Return the prompt instructions for one
    Alpha-SQL reasoning action.
    """

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        from app.alpha_sql.wrench_prompts import ACTION_PROMPTS as current_prompts
        return current_prompts[action].strip()
    return ACTION_PROMPTS[action].strip()
