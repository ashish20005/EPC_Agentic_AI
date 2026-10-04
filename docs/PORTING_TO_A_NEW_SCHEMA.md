# Porting to a New Schema

How to point EPC Agentic AI at the organisation's real database instead of the stand-in schema in `app/database/schema.sql`. Written after refactoring Phase 3 (domain isolation).

## The short version

1. Replace `app/database/schema.sql` with the real schema, or point the `Database` adapter at the real database (see *Connecting the database*).
2. Run the contract test: `python -m pytest tests/unit/test_domain_contract.py -q`.
3. Edit `app/domain/` until the contract test passes.
4. Update the inline names listed in *What is still outside `app/domain`*.
5. Re-record the golden snapshots **on purpose**, in a change titled as a snapshot update, with the lead's approval: `python -m pytest --update-golden`. Review every changed snapshot.
6. At the organisation, record real LLM responses for replay (`FakeLLMClient(mode="record")`). Keep recordings made from real prompts or data in a git-ignored folder such as `tests/fixtures/private/`, and never commit them.

## Where the schema knowledge lives

| File | What it holds | Typical edits when porting |
|---|---|---|
| `app/domain/catalog.py` | `TABLE_COLUMNS` / `TABLES`; `JoinEdge` and the 9 `JOIN_EDGES` (must equal the foreign keys); `COLUMN_OWNER_TABLES`; entity name, identifier and lookup columns | Rename tables/columns; add or remove join edges; update which table owns each column |
| `app/domain/vocabulary.py` | How users' words map to schema names: `PROJECTION_ALIASES` (with common typos), `COLUMN_ALIASES`, `TABLE_PHRASE_ALIASES`, `SCHEMA_SYNONYMS`, `CLAUSE_OUTPUT_PATTERNS`, `DATABASE_KEYWORDS`; answer labels `COLUMN_LABELS`, `ANSWER_IDENTITY_COLUMNS`, `PREFERRED_DETAIL_COLUMNS` | Add the real business vocabulary; update targets to the new column names; update labels shown in answers |
| `app/domain/business_rules.py` | `STATUS_VALUES` (copied from the schema's CHECK constraints), `BUDGET_UTILISATION_PERCENT`, `DERIVED_OUTPUT_NAMES` | Real status values; metric definitions; names of computed outputs |

**Order matters** in the tuples in `vocabulary.py` (`PROJECTION_ALIASES`, `CLAUSE_OUTPUT_PATTERNS`, `ENTITY_IDENTIFIER_COLUMNS`): earlier entries win. Keep the order unless a golden test proves a reorder changes nothing.

## What the contract test checks

`tests/unit/test_domain_contract.py` loads `schema.sql` into an in-memory SQLite database and checks that:

- `TABLE_COLUMNS` equals the live tables and columns, in order;
- `JOIN_EDGES` equals the live foreign keys, exactly;
- every column in `COLUMN_OWNER_TABLES` exists in its owner table;
- every entity, alias, label and projection target is a real column or a declared `DERIVED_OUTPUT_NAMES` entry;
- `STATUS_VALUES` equals the CHECK constraints, and covers every `*_status` column.

Each failure names one entry that still describes the old schema.

## What is still outside `app/domain`

Phase 3 moved every module-level table of schema knowledge (24 constants) into `app/domain`. Table and column names that are written **inline inside function logic** (detector rules, validator rules, deterministic SQL, prompt text) were left where they are; Phase 4 splits those functions into small files and is the planned point to make them reference `app/domain`. Until then, port them by searching for the old names.

Counts measured after Phase 3 ("exact" = a string that is exactly a table/column name; "embedded" = a longer string such as SQL, a regex or prompt text that contains one):

| Module | Exact | Embedded |
|---|---|---|
| `app/alpha_sql/question_intent.py` | 325 | 69 |
| `app/alpha_sql/semantic_validator.py` | 76 | 150 |
| `app/alpha_sql/query_planner.py` | 105 | 74 |
| `app/alpha_sql/action_executor.py` | 18 | 39 |
| `app/alpha_sql/final_answer.py` | 27 | 7 |
| `app/services/intent_router.py` | 0 | 9 |
| `app/alpha_sql/prompts.py` | 0 | 6 |
| `app/value_retrieval/retriever.py` | 0 | 5 |
| others (each ≤ 4) | 0 | 15 |

**Prompt text** (in `prompts.py` and the A5/A6 rules in `action_executor.py`) contains EPC examples. Prompts are a frozen contract: change them only in a deliberate, approved change, then re-record the golden snapshots and the LLM recordings.

Status literals such as `'Active'` and `'Delayed'` are also still inline; search for each value in `STATUS_VALUES`.

## Connecting the database

The app reads the database only through the `Database` port (`app/ports/database.py`). The default adapter is `SqliteDatabase(app.config.DATABASE_PATH)`, built in `app/container.py`.

- **Another SQLite file:** change `DATABASE_PATH` in `app/config.py`.
- **Another engine:** write an adapter with `connect()`, `schema()`, `foreign_keys()` and `execute_read_only()` and return it from `_build_default()` in `app/container.py`. `schema()` must return the same shape as `read_database_schema_uncached()`. Keep `execute_read_only()` behind `app/database/sql_validator.py`: the app must stay read-only.

## After porting

Run the full gate: `python -m scripts.check --gate`. The golden snapshots will differ (that is expected and is the point of step 5 above); everything else must pass.
