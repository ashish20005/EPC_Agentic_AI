# EPC Agentic AI — Process Flow

This document follows one user message through the system: **what** happens, **where** it happens (file and function), and **how** it works. It describes the code as it currently behaves, including places where that differs from what comments or settings suggest; those spots are marked **⚠**.

File references are relative to the repository root. Line numbers are given only where they help and may drift as the code changes; function names are the stable anchor.

---

## Contents

0. [The big picture](#0-the-big-picture)
1. [Backend startup](#1-backend-startup)
2. [Frontend: submitting a message](#2-frontend-submitting-a-message)
3. [`POST /chat`: context resolution and intent routing](#3-post-chat-context-resolution-and-intent-routing)
4. [`POST /alpha-sql/search`: search orchestration](#4-post-alpha-sqlsearch-search-orchestration)
5. [The MCTS controller: parallel rounds](#5-the-mcts-controller-parallel-rounds)
6. [Inside one rollout](#6-inside-one-rollout)
7. [The seven reasoning actions (A1–A7)](#7-the-seven-reasoning-actions-a1a7)
8. [Supporting subsystems](#8-supporting-subsystems)
9. [Recovery mode](#9-recovery-mode)
10. [Scoring and ranking candidates](#10-scoring-and-ranking-candidates)
11. [`POST /alpha-sql/select`: human approval and the final answer](#11-post-alpha-sqlselect-human-approval-and-the-final-answer)
12. [Other request paths](#12-other-request-paths)
13. [Budgets and timings at a glance](#13-budgets-and-timings-at-a-glance)
14. [Configuration reference](#14-configuration-reference)
15. [Review notes: known issues and inconsistencies](#15-review-notes-known-issues-and-inconsistencies)

---

## 0. The big picture

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as React UI (App.jsx)
    participant CH as POST /chat (chat.py)
    participant AS as POST /alpha-sql/search (alpha_sql_service.py)
    participant MC as MCTS controller (controller.py)
    participant LLM as Remote LLM (client.py)
    participant DB as SQLite (query_executor.py)
    participant SEL as POST /alpha-sql/select

    U->>FE: types a message
    FE->>CH: message + last 12 turns
    CH->>LLM: rewrite follow-up as standalone question
    CH-->>FE: intent, reply, should_run_mcts, resolved_message
    alt general chat / classification
        FE-->>U: show reply
    else database query
        FE->>AS: resolved question
        AS->>LLM: classify SIMPLE / COMPLEX
        AS->>MC: run_mcts_search
        loop up to 4 rounds of 3 parallel rollouts (+ up to 3 recovery attempts)
            MC->>LLM: plan / generate / repair SQL
            MC->>DB: execute candidate SQL (read-only)
            MC->>MC: validate, score, backpropagate
        end
        MC-->>AS: ranked candidates
        AS-->>FE: search_id + top 3 candidates
        FE-->>U: candidate cards (SQL, result preview)
        U->>FE: Approve #n or Reject all
        FE->>SEL: search_id, candidate_rank
        SEL-->>FE: final answer + SQL + result rows
        FE-->>U: answer and result table
    end
```

There are three layers:

| Layer | Responsibility | Main files |
|---|---|---|
| UI | Chat state, history, candidate review, approval | `frontend/src/App.jsx`, `frontend/src/api.js` |
| Routing | Follow-up rewriting, intent detection, small talk | `app/api/chat.py`, `app/services/intent_router.py`, `app/services/general_chat.py` |
| Alpha-SQL | MCTS search, grounding, validation, ranking, answer | `app/api/alpha_sql_*.py`, `app/alpha_sql/*`, `app/value_retrieval/*`, `app/database/*` |

---

## 1. Backend startup

**Where:** `app/main.py`, plus import-time code in several modules.

**What happens, in order:**

1. **Settings are loaded.** `app/config.py` loads `.env` from the repository root and defines the database path and early-stop thresholds.
2. **Import-time side effects run.**
   - Many modules print `[AlphaSQL patch] … loaded` banners. They record which incremental fix versions are active.
   - `app/alpha_sql/action_trace.py` creates `logs/alpha_sql/` and the trace files `latest_query.log` and `all_queries.log`.
   - `app/llm/client.py` creates one shared `httpx.Client` connection pool, which is closed on exit.
3. **The lifespan warm-up runs** (`lifespan` → `_warm_value_retrieval`) before the API accepts requests:
   - `get_value_index()` builds the **MinHash/LSH value index** from the live database (see [8.3](#83-value-retrieval)).
   - `get_embedding_model()` loads `sentence-transformers/all-MiniLM-L6-v2` and encodes one dummy string, so the first real request doesn't pay the model start-up cost.
   - The log line is `[AlphaSQL startup] value retrieval ready | lsh_index=… | embedding_model=…`.
4. **Routers and CORS are registered.** `/chat` and `/alpha-sql/*` are added, and CORS allows `localhost:5173` and `127.0.0.1:5173`.

> The value index reflects the database **at startup**. If the data changes, restart the backend (or call `rebuild_value_index`, but see [§15](#15-review-notes-known-issues-and-inconsistencies) on stale caches).

---

## 2. Frontend: submitting a message

**Where:** `frontend/src/App.jsx` (`handleSubmit`, `runAlphaSQLSearch`, `handleCandidateSelection`) and `frontend/src/api.js`.

| Step | Function | Detail |
|---|---|---|
| Health polling | `checkBackendHealth` | `GET /health` every 30 s, 5 s timeout, drives the status badge |
| Submit | `handleSubmit` | Adds the user message and a loading bubble. Takes a snapshot of the **last 12 `contextHistory` turns**: only user messages and final assistant replies, never SQL, candidates or status text. |
| Route | `routeChatMessage` | `POST /chat` with `{message, history}`, **120 s** timeout |
| Small talk | — | If `should_run_mcts` is false, shows `reply` and adds it to the history |
| Search | `runAlphaSQLSearch` → `searchAlphaSQL` | `POST /alpha-sql/search` with the backend's `resolved_message`, **300 s** timeout. Stores `search_id`, the candidates and the elapsed time on the chat. |
| Review | `CandidateCard` | Shows SQL, reward, reasoning path, result table and an answer preview, each with an **Approve** button. A separate **Reject all** button is also shown. |
| Approve/reject | `handleCandidateSelection` → `selectCandidate` | `POST /alpha-sql/select`. On approval, shows the final answer, the approved SQL and a result table, and adds the answer to the history. |

Each chat keeps its own messages, candidates and `searchId`, so switching chats doesn't mix up searches.

---

## 3. `POST /chat`: context resolution and intent routing

**Where:** `app/api/chat.py` → `process_chat_message`.

```mermaid
flowchart TD
    A["message + history"] --> B{"history non-empty?"}
    B -- no --> D["resolved = message"]
    B -- yes --> C["_resolve_message_with_history<br/>LLM rewrites follow-up as a standalone question"]
    C -->|"error / empty / too long"| D
    C --> D2["resolved = rewritten message"]
    D --> E{"looks_like_epc_database_query?<br/>EPC entity word AND request verb"}
    D2 --> E
    E -- yes --> DBQ["DATABASE_QUERY"]
    E -- no --> F["classify_message (intent_router.py)"]
    F -->|"classify / category / risk level…"| CL["CLASSIFICATION"]
    F -->|"DB keyword + action, 'database', 'which project…'"| DBQ
    F -->|"anything else"| GC["GENERAL_CHAT"]
    GC --> G["generate_general_reply → reply"]
    DBQ --> H["should_run_mcts = true<br/>(no SQL generated here)"]
    CL --> I["placeholder reply<br/>should_run_classification = true"]
```

### 3.1 Follow-up resolution: `_resolve_message_with_history`

- **Input:** at most 12 history items, each cut to 1,800 characters and formatted as `USER:` / `ASSISTANT:` lines.
- **LLM call:** a "conversation-context resolver" prompt, `max_tokens=180`, 25 s timeout, no retries. It is told to resolve pronouns ("it", "those", "what about…"), not to answer, not to write SQL, and not to invent values.
- **Clean-up:** `_clean_context_resolution` strips backticks and prefixes like `Standalone question:`, and collapses whitespace. If the result is empty or longer than 2,400 characters, the original message is used.
- **Fallback:** any LLM error returns the original message with `context_used=False`. A failure here never blocks routing.

### 3.2 Routing

1. **Database guard** (`looks_like_epc_database_query`). The message must contain both:
   - an EPC entity word: project, vendor, PO, delivery, contractor, activity, expense, milestone, budget, …
   - a request word: show, list, count, total, highest, delayed, status, …
2. **Fallback classifier** (`classify_message` in `app/services/intent_router.py`). It is purely keyword-based and checks, in order:
   1. **Classification phrases** (classify, category, risk level…) → `CLASSIFICATION`.
   2. **Database questions** → `DATABASE_QUERY`. Any one of these qualifies:
      - an explicit "database" reference;
      - a DB keyword plus a DB action;
      - a question starting like "which project…" or "how many vendors…".
   3. **Everything else** → `GENERAL_CHAT`.

### 3.3 The three outcomes

| Intent | What `/chat` does | What the UI does next |
|---|---|---|
| `GENERAL_CHAT` | `generate_general_reply(resolved_message)`, see [12.1](#121-general-chat) | Shows the reply |
| `DATABASE_QUERY` | Returns `should_run_mcts=true` and `resolved_message` | Calls `/alpha-sql/search` |
| `CLASSIFICATION` | Returns the placeholder text "should be processed by the classification workflow" | Shows the placeholder ⚠ no classification workflow is implemented |

---

## 4. `POST /alpha-sql/search`: search orchestration

**Where:** `app/api/alpha_sql_routes.py` → `app/api/alpha_sql_service.py` (`run_alpha_sql_search`, `_run_alpha_sql_search_unlocked`).

```mermaid
flowchart TD
    A["question"] --> L{"acquire global lock<br/>(non-blocking)"}
    L -- busy --> E400["HTTP 400: another search is running"]
    L -- ok --> T["deadline = now + ALPHA_SQL_BACKEND_TIMEOUT_SECONDS (290 s)<br/>set_search_deadline (thread-local)"]
    T --> C["clear reward cache + intermediate action cache"]
    C --> S["format_schema_for_llm()<br/>(live sqlite_master + PRAGMAs)"]
    S --> Q["classify_query_complexity → SIMPLE / COMPLEX"]
    Q --> R["ReasoningState(question, schema)"]
    R --> M["run_mcts_search (§5)"]
    M --> ST["save_search(uuid4) in in-memory store"]
    ST --> OUT["top 3 candidates + deterministic answer_preview"]
    M -- "deadline hit" --> TO["AlphaSQLSearchTimeoutError → HTTP 400"]
    OUT --> F["finally: clear deadline, release lock"]
    TO --> F
```

### 4.1 Concurrency and deadline

- **One search at a time.** `_ALPHA_SQL_SEARCH_LOCK` is acquired without waiting. The reason: a browser timeout does not stop the Python work, and two searches competing for the LLM slow both down badly.
- **Deadline.** It is `perf_counter() + 290 s` by default, which keeps it under the UI's 300 s Axios timeout. It is stored in thread-local storage by `set_search_deadline`.
  - Every LLM call caps its own timeout at the time remaining.
  - The controller checks the deadline between phases.
  - Running past it raises `MCTSSearchDeadlineExceeded` or `LLMDeadlineExceeded`, which reaches the user as an HTTP 400 timeout message.

### 4.2 Schema text

**Where:** `app/database/schema_reader.py` → `format_schema_for_llm`.

It reads `sqlite_master`, `PRAGMA table_info` and `PRAGMA foreign_key_list` from the live database. It prints each table's columns (with `PRIMARY KEY` / `NOT NULL`), its foreign keys, and a final `RELATIONSHIPS:` block ("Use ONLY these foreign-key relationships"). The same text is exported to `data/schema_description.txt` by `scripts/export_schema.py`.

### 4.3 Complexity classification

**Where:** `app/alpha_sql/query_complexity.py` → `classify_query_complexity`.

- **LLM call:** the schema and question, with a prompt that judges *reasoning difficulty*. A JOIN or GROUP BY alone is not "complex", and the model should choose COMPLEX when unsure. It must reply in three lines: `COMPLEXITY / CONFIDENCE / REASON`.
- **Parsing** (`parse_complexity_response`):
  1. Try JSON.
  2. Otherwise use a regex.
  3. Otherwise accept a bare keyword, but only if exactly one of SIMPLE/COMPLEX appears.
  4. If nothing parses, or the call fails, the result is COMPLEX with confidence 0.
- **Safety guard** (`_apply_complexity_safety_guard`). It can only *upgrade* SIMPLE to COMPLEX, in two cases:
  - the question has a known hard shape:
    - a ratio or percentage combined with ranking;
    - compare + total + difference;
    - ordered / delivered / remaining quantity;
  - the model's own reason says the query is complex.

> ⚠ **Effect today:** SIMPLE sets an "initial checkpoint" of 6 rollouts and COMPLEX sets 12, but the service always passes `number_of_rollouts = 12`. The checkpoint only produces a log line. Every query runs up to 12 rollouts, and only the confidence-based early stop ([5.3](#53-early-stop)) can end it sooner. `choose_rollout_count` is used only by test scripts.

---

## 5. The MCTS controller: parallel rounds

**Where:** `app/alpha_sql/controller.py` → `run_mcts_search`.

### 5.1 Before the first round

1. **SQL-generation fan-out.** `get_runtime_expansion_samples` lowers the number of A5 samples per expansion from 3 to `MCTS_RUNTIME_EXPANSION_SAMPLES` (default **1**).
2. **Shared A1–A4 plan.** `prepare_shared_support_plan(initial_state)` (`action_executor.py`) runs **once, before any threads start**, so every worker gets the same intent, schema and value evidence:
   - **Deterministic path.** For complex or compound query plans, and for the project/expense/vendor projection pattern, A1–A4 are built from the question-intent contract and query planner with **no LLM call**.
   - **LLM path.** Otherwise there is **one** "PLAN" LLM call (`temperature 0`, 420 tokens). It returns `<A1>…</A1>` through `<A4>…</A4>` sections, and the planner's hard constraints are appended to A2 and A4.
   - **Failure.** If the plan can't be parsed, the key is marked as failed and each action falls back to its own LLM call.

### 5.2 Rounds and workers

```mermaid
flowchart LR
    P["shared A1–A4 plan"] --> R1
    subgraph R1["Round 1 (T=0.25)"]
      W1["R1"]; W2["R2"]; W3["R3"]
    end
    R1 --> M1["merge deltas<br/>early-stop check skipped (fewer than 6)"]
    M1 --> R2
    subgraph R2["Round 2 (T=0.25)"]
      W4["R4"]; W5["R5"]; W6["R6"]
    end
    R2 --> M2["merge + early-stop check"]
    M2 -->|not confident| R3
    subgraph R3["Round 3 (T=0.55)"]
      W7["R7"]; W8["R8"]; W9["R9"]
    end
    R3 --> M3["merge + early-stop check"]
    M3 -->|not confident| R4
    subgraph R4["Round 4 (T=0.55)"]
      W10["R10"]; W11["R11"]; W12["R12"]
    end
    R4 --> M4["merge + early-stop check"]
    M4 -->|not confident| REC["Recovery (§9)"]
    M2 -->|confident| RANK["Ranking (§10)"]
    M3 -->|confident| RANK
    M4 -->|confident| RANK
    REC --> RANK
```

For each round:

1. **Freeze a snapshot.** `round_root_snapshot = deepcopy(root)`, and the terminal nodes found so far are copied. All workers in the round see only evidence from *previous* rounds.
2. **Run the workers.** `ThreadPoolExecutor` with up to `MCTS_PARALLEL_WORKERS` (3) threads. Each worker (`_run_parallel_rollout_worker`):
   - deep-copies the snapshot again;
   - uses its own seeded random generator (`seed_base + rollout_number × 1009`);
   - installs the search deadline in its own thread;
   - runs **one** `run_single_rollout` ([§6](#6-inside-one-rollout)).
3. **Choose the temperature** (`get_rollout_generation_temperatures`): rollouts 1–6 use **0.25** and rollouts 7–12 use **0.55**.
   > ⚠ These only reach the model if `WRENCH_CHAT_SEND_OPTIONAL_PARAMS=true`. Otherwise the API runs at its own default, and the controller logs a warning.
4. **Merge** (`_merge_worker_tree_delta`), in rollout order:
   - Each worker's children are matched to the global tree by `(action, state fingerprint)`.
   - For matched children, only the **visit and reward deltas** beyond the snapshot are added, so earlier rounds aren't counted twice.
   - Children the global tree doesn't have yet are cloned in.
5. **Check** the deadline and early stop.

### 5.3 Early stop

**Where:** `should_stop_complex_search_early`. The search stops after the current round only if **all** of these hold:

| Condition | Default | Source |
|---|---|---|
| Early stop enabled | true | `MCTS_COMPLEX_EARLY_STOP_ENABLED` |
| Completed rollouts | ≥ 6 (so checks happen after 6, 9 and 12) | `max(MIN_ROLLOUTS=5, 6)` |
| Best agreement group size | ≥ 3 high-quality nodes | `MIN_MATCHING` |
| Group size / completed rollouts | ≥ 0.60 | `MIN_MATCH_RATIO` |
| Diversity | ≥ 2 distinct SQL strings **or** ≥ 4 matches | hard-coded |

- **High quality** means the node passes `is_valid_terminal_node` and its semantic quality is ≥ 0.95 (`MIN_SEMANTIC_QUALITY`).
- **Agreement** means the execution results have the same fingerprint ([10.1](#101-result-fingerprint)). Results that include a `result_scope` column use a scope-aware comparison instead (`_build_confidence_evidence_groups`).
- The ratio's denominator is *all* completed rollouts, including invalid ones.

---

## 6. Inside one rollout

**Where:** `app/alpha_sql/rollout.py` → `run_single_rollout`, using `selection.py`, `expansion.py`, `simulation.py`, `node.py` and `reward.py`.

```mermaid
flowchart TD
    S["1 SELECT<br/>select_node_for_expansion"] --> T{"terminal?"}
    T -- yes --> RW
    T -- no --> E["2 EXPAND<br/>expand_node: run each untried valid action once<br/>(A5: N samples, default 1)"]
    E --> C["choose_expanded_child<br/>new A5 child > random new child > best child"]
    C --> SIM["3 SIMULATE<br/>simulate_from_node until A7"]
    SIM --> RW["4 REWARD<br/>calculate_provisional_rollout_reward"]
    RW --> BP["5 BACKPROPAGATE<br/>visits += 1, total_reward += r up to root"]
```

### 6.1 Select: UCT (`selection.py`)

Start at the root and walk down. Stop at the first node that is terminal, has a valid action still needing samples, or has no children. Otherwise move to the child with the highest UCT score:

```
UCT(child) = child.total_reward / child.visits
           + √2 · √( ln(parent.visits) / child.visits )
```

Unvisited children score ∞. Ties are broken at random.

### 6.2 Expand (`expansion.py`)

- `node.get_valid_actions` applies the transition table ([7.1](#71-allowed-transitions)) plus execution-aware rules:
  - A5 that **failed** may only go to A6.
  - A5 that succeeded may go to A6 or A7.
  - A6 must go to A7.
- For every valid action below its sample target (A5 = N, others = 1), `expand_action` calls `execute_action` ([§7](#7-the-seven-reasoning-actions-a1a7)) on a **deep copy** of the state.
- **De-duplication.** A new child whose fingerprint (last output, current SQL, terminal flag, error) matches a sibling from the same action is dropped.
- **Errors.** `LLMDeadlineExceeded` aborts the rollout. Other action errors are logged and that attempt is skipped.

### 6.3 Simulate (`simulation.py`)

Play forward from the chosen child until a node is terminal (at most 10 steps; the longest real path is 7). The next action is chosen like this:

| Current state | Next action |
|---|---|
| After A5 with valid SQL (executed, semantically valid, no errors) | A7 |
| After A5 with invalid SQL | A6 |
| After A6 | A7 |
| Otherwise | **uniformly random** among valid actions (worker-seeded RNG) |

### 6.4 Provisional reward (`reward.py` → `calculate_provisional_rollout_reward`)

This is cheap (no LLM calls) and is used only to guide the tree:

```
r = 0                                    if no SQL, execution error, invalid result, or semantic score ≤ 0
r = 0.7 · s                              if the result can't be fingerprinted
r = s · (0.75 + 0.20 · c + 0.05 · 1.0)   otherwise
```

- `s` is the semantic quality score from the validator ([8.4](#84-semantic-validator)).
- `c` is the share of comparable terminal nodes *already known to this worker* whose result fingerprint matches.

### 6.5 Backpropagate

`terminal_node.backpropagate(r)` adds one visit and `r` reward to every ancestor up to the root.

---

## 7. The seven reasoning actions (A1–A7)

**Where:** `app/alpha_sql/actions.py` (definitions) and `app/alpha_sql/action_executor.py` → `execute_action` / `_execute_action_impl`. Prompt text lives in `app/alpha_sql/prompts.py` and the `build_*_prompt` functions in `action_executor.py`.

Every action deep-copies the `ReasoningState`, fills in one field, and appends a `ReasoningStep` to `reasoning_history`. Each action can be used only once per path. Every call is traced to `logs/alpha_sql/` by `action_trace.py`.

### 7.1 Allowed transitions

```mermaid
stateDiagram-v2
    [*] --> A1
    [*] --> A2
    [*] --> A3
    [*] --> A4
    [*] --> A5
    A1 --> A2
    A1 --> A3
    A1 --> A4
    A1 --> A5
    A2 --> A3
    A2 --> A4
    A2 --> A5
    A3 --> A2
    A3 --> A4
    A3 --> A5
    A4 --> A2
    A4 --> A3
    A4 --> A5
    A5 --> A6
    A5 --> A7
    A6 --> A7
    A7 --> [*]
```

### 7.2 What each action does

| Action | Output field | How it is produced | Post-processing |
|---|---|---|---|
| **A1 Question Rephrasing** | `rephrased_question` | Shared-plan section, cached response, or its own LLM call (T=0) | Sorting phrases removed from CONDITIONS |
| **A2 Schema Selection** | `selected_schema` | Same as A1; prompt includes the decomposition, intent contract, query plan and full schema | Planner hard constraints appended |
| **A3 Column Value Identification** | `identified_values` | Same as A1; prompt includes **retrieved database values** ([8.3](#83-value-retrieval)) | `sanitize_a3_output` (see below) |
| **A4 Column Function Identification** | `identified_functions` | Same as A1 | `sanitize_a4_output` (see below) |
| **A5 SQL Generation** | `generated_sql` + execution result | Deterministic bypass **or** LLM (T ≤ 0.55, 200–320+ tokens) | Extraction, shape repair, execute and validate ([7.3](#73-a5-sql-generation-in-detail)) |
| **A6 SQL Revision** | `revised_sql` + execution result | Guards, then deterministic repair, then up to 2 LLM repairs (T=0) | Same execution pipeline ([7.4](#74-a6-sql-revision-ladder)) |
| **A7 Termination** | `is_terminal = True` | Deterministic, no LLM | Keeps the current SQL, or records "no SQL generated" |

**A3 sanitizer** (`sanitize_a3_output`):
- keeps only `column op literal` lines;
- quoted values must match a retrieved database value, and are rewritten to its exact spelling;
- dates and numbers must appear in the question;
- the intent contract's required filters are then added deterministically.

**A4 sanitizer** (`sanitize_a4_output`):
- keeps only whitelisted operation lines;
- adds the operations the intent contract requires (SUM of expenses, GROUP BY project, ratio HAVING, percentage, ORDER/LIMIT, year via `STRFTIME`, …).

**Caching:** A1–A4 results are cached for the duration of one search (`_generate_or_reuse_action_response`). With a shared plan in place, the tree's A1–A4 nodes cost no further LLM calls. A5 and A6 always call the LLM, unless a deterministic bypass applies.

### 7.3 A5 SQL generation in detail

```mermaid
flowchart TD
    A["A5 starts"] --> B{"deterministic bypass applies?<br/>project/expense/vendor projection<br/>or schema-wide column lookup"}
    B -- yes --> X["build SQL from the intent contract"]
    B -- no --> P["build A5 prompt"]
    P --> L["LLM call"]
    L --> EX["safely_extract_sql (response_parser.py)"]
    EX -- "no SQL" --> FAIL["record failed generation"]
    EX --> N["normalize_generated_aggregate_filter_shape<br/>force_full_row_wildcard_projection"]
    N --> X2["generated_sql"]
    X --> RUN
    X2 --> RUN["execute_sql_and_update_state"]
```

The A5 prompt contains, in order:
- the question decomposition and intent contract;
- the structured query plan;
- the result-grain and relationship-scope contracts;
- the full schema and the A2 selection;
- the retrieved values, A3 filters and A4 functions;
- about 40 SQL rules.

**SQL extraction** (`app/llm/response_parser.py` → `extract_sql_from_response`):
1. If the response contains a complete fenced block with SQL, use that block; otherwise strip a leading or trailing code fence.
2. Cut everything before the first `SELECT`, or the first `WITH` that starts a CTE (`WITH name AS (`), so prose like "with a join" is ignored.
3. Keep only the first statement (up to a `;` outside quotes).
4. Drop trailing explanation lines ("This query…", "Note:", …) and anything after a stray closing fence.
5. Require the result to start with `SELECT` or `WITH`.

**`execute_sql_and_update_state`** is the gate every candidate passes through, for both A5 and A6:

```mermaid
flowchart TD
    S["candidate SQL"] --> O["column-ownership preflight<br/>alias.column must exist on that table"]
    O --> G["value grounding<br/>validate_sql_value_grounding +<br/>validate_required_retrieved_entity_filter"]
    G --> E["execute_safe_query (row_limit=100)"]
    E --> V["validate_sql_semantics"]
    V --> W["write to state:<br/>execution_result {success, columns, rows, row_count,<br/>semantic_success, semantic_errors, semantic_warnings,<br/>semantic_quality_score, value_grounding_*}<br/>execution_error (if any check failed)"]
```

**Value grounding rejects:**
- `LIKE` unless the user asked for fuzzy matching;
- invented dates, or the wrong date column for a year question;
- placeholder literals;
- text literals that are not real database values (unless the intent requires them);
- a missing filter for an entity the user explicitly named.

### 7.4 A6 SQL revision ladder

A6 tries the cheapest fix first:

1. **Ungroundable entity.** If the error says an explicit entity could not be grounded, the SQL and error are copied through unchanged. Rewriting cannot invent a missing value.
2. **Already valid.** If the current SQL passes cleanly, it is copied through unchanged, with no LLM call. Soft warnings alone don't trigger a repair.
3. **Wrong column owner.** For `no such column: q.col` where exactly one referenced table owns `col`, the alias is fixed, re-executed, and returned if clean.
4. **Deterministic bypass.** The same bypasses A5 uses (see 7.3).
5. **First LLM repair.** Uses `SQL_REVISION_SYSTEM_PROMPT` and `build_sql_revision_prompt`. The prompt includes the failed SQL, the error or semantic warnings, and a column-ownership hint. The result is normalised and executed. If it is identical to the failed SQL, it is flagged as "repeated the same invalid SQL".
6. **Second LLM repair** ("A6-retry"). Only for concrete errors such as no such column, syntax, grounding or HAVING misuse. It is skipped for planning-level problems such as relationship scope or a missing output.

---

## 8. Supporting subsystems

### 8.1 Question intent contract

**Where:** `app/alpha_sql/question_intent.py` → `build_question_intent(question) → QuestionIntent`.

This is a rule-based reading of what the question *requires*. It makes no LLM call and is about 4,000 lines of regex and rules tuned to the EPC schema.

- **Required and allowed tables:** derived from topic words (project, vendor, PO, delivery…), with special cases (e.g. "expected delivery date" belongs to `purchase_orders`).
- **Required output columns**, with an *exact projection* mode when the user lists columns explicitly. Column roles (OUTPUT / FILTER / ORDER / GROUP / NEGATED_OUTPUT) are tracked too.
- **Required filters** (`FilterRequirement`, e.g. `project_status = 'Active'` for "active projects", `activity_status = 'Delayed'` for "behind schedule"), plus numeric and text filters found against the schema.
- **Aggregation and ranking:** SUM of expenses per project, generic "top N by SUM/COUNT", order and limit, budget-utilisation percentage and its direction, top expense categories, PO-vs-expense difference, delivery balance, lowest-rated vendor on active projects.
- **Date scope**, including year filters on the correct date column.
- **Relational scope:** "its contractor", peer comparisons, full-row (`SELECT *`) requests.
- **Typo tolerance**, deliberately conservative:
  - Request verbs and "details"-style nouns are corrected only for a single edit or adjacent swap with a unique match.
  - Schema labels of 3 characters or fewer are never fuzzed.

`to_prompt()` renders the contract as bullet points for the A1–A6 prompts. The same contract is enforced afterwards by the semantic validator.

### 8.2 Query planner

**Where:** `app/alpha_sql/query_planner.py` → `build_query_plan(question) → QueryPlan`.

- **Join graph.** Nine EPC foreign-key edges are hard-coded (projects↔purchase_orders, purchase_orders↔vendors, …, purchase_order_items↔material_deliveries).
- **Plan kinds** are checked in order, and the first match wins:

  | Kind | Complexity |
  |---|---|
  | `highest_budget_percentage_with_top_categories` | compound |
  | `lowest_vendor_active_projects_with_po_materials` | compound |
  | `project_po_vs_expense_difference` | complex |
  | `material_delivery_balance` | complex |
  | `project_budget_utilisation_report` | medium |
  | `purchase_orders_vendor_project_details` | medium |
  | `highest_total_expenses_with_budget_percentage` | medium |
  | `budget_utilisation_threshold` | medium |
  | `expenses_for_each_project` | medium |
  | `intent_contract` (fallback) | simple |

- **Contents of a plan:** stages, required join edges, result grain, and **column bindings** that pin logical names to exact sources (e.g. `ordered_quantity` comes from `purchase_order_items`, never `purchase_orders`).
- **How it is used.** It is injected into the shared plan, A2/A4 (as hard constraints), A5 and A6. Complex and compound plans also switch on the deterministic A1–A4 plan and a larger A5/A6 token budget.

### 8.3 Value retrieval

**Where:** `app/value_retrieval/index.py` (index) and `app/value_retrieval/retriever.py` → `retrieve_relevant_values`.

**Index build** (at startup):
- **Columns:** every TEXT, CHAR or DATE column whose name doesn't end in `_id`, up to 500 distinct non-empty values per column.
- **Normalisation:** values are lower-cased with punctuation turned into spaces.
- **Features:** character trigrams, plus token, stem and weighted prefix features for multi-word values.
- **Index:** MinHash with 128 permutations in an LSH index with threshold 0.20.

**Retrieval** (per question):

```mermaid
flowchart TD
    Q["question"] --> PH["extract 1–4 word phrases<br/>(stop words removed, longest first)"]
    PH --> POOL["candidate pool:<br/>exact value mentions<br/>+ table-scoped fuzzy rescue on entity names<br/>+ LSH query per phrase"]
    POOL --> TF["keep values from tables the question refers to<br/>(exact mentions always kept)"]
    TF --> CAP["cap at 100 by lexical strength"]
    CAP --> SC["score each candidate:<br/>edit similarity (Levenshtein / prefix)<br/>embedding cosine (MiniLM)<br/>schema-context score"]
    SC --> ADM["admit if: exact mention OR edit distance ≤ 0.30 OR cosine ≥ 0.60"]
    ADM --> RRF["Reciprocal Rank Fusion<br/>0.30·edit + 0.30·embedding + 0.40·schema (k=60)"]
    RRF --> TOP["sort: explicit > strong entity match > phrase length > fused score<br/>return top 15"]
```

**Prompt format.** The values reach the A3 and A5 prompts as lines like:

```
- vendors.vendor_name = 'Solar Components Ltd' [edit_rank=1, embedding_rank=2, schema_rank=1, combined_score=0.98]
```

The lines come with instructions to copy the spelling exactly and never invent values.

### 8.4 Semantic validator

**Where:** `app/alpha_sql/semantic_validator.py` → `validate_sql_semantics(sql, question, identified_values, identified_functions)`.

It runs **after** execution and answers: *does this SQL answer the question that was asked?*

- **Hard errors** (the candidate becomes invalid, quality 0):
  - **Intent-contract checks** (21 sub-validators): required tables, filters and exact projection; year column; expense aggregation; ranking stage; budget percentage direction; top categories; remaining budget; delivery balance; PO/expense pre-aggregation; lowest vendor stage; and so on.
  - **Structural checks:** SELECT clause, grounded filters, ordering, required outputs, topic/table alignment.
  - **Join checks:** joins must follow real foreign-key pairs (CTE and derived aliases are traced back to base tables), JOIN ON coverage, no self-comparison tautologies.
  - **Scope checks:** relationship-scope integrity, peer coverage, target/peer separation, no unrequested "Active" filter.
- **Soft warnings** lower the quality score, which starts at 1.0 and is clamped to 0–1:

| Issue | Penalty |
|---|---|
| `SELECT *` when not requested | −0.20 |
| Extra raw output columns | −0.12 each (max −0.36) |
| Extra derived output columns | −0.12 each (max −0.36) |
| Unrequested ORDER BY | −0.12 (another −0.05 if ordering by a filtered column) |
| Ungrouped non-aggregate columns | −0.05 each (max −0.15) |
| Duplicate GROUP BY expressions | −0.02 each (max −0.06) |

For two deterministic patterns (schema-wide lookup, and the project/expense/vendor projection) the SQL is compared directly against deterministically built SQL and scores exactly 0 or 1.

### 8.5 SQL safety and execution

**Where:** `app/database/sql_validator.py`, `app/database/query_executor.py`, `app/database/connection.py`.

1. **`validate_sql`:**
   - strips comments;
   - rejects multiple statements;
   - requires the query to start with `SELECT` or `WITH`;
   - rejects these keywords anywhere: `INSERT UPDATE DELETE DROP ALTER CREATE REPLACE TRUNCATE ATTACH DETACH VACUUM PRAGMA REINDEX ANALYZE`.
2. **`execute_safe_query`:** opens a connection with foreign keys on, sets **`PRAGMA query_only = ON`**, executes, and returns at most `row_limit` (100) rows via `fetchmany`.
3. **Result shape:** `{success, message, sql, columns, rows: [ {col: value} ], row_count}`. `row_count` is the number of rows *returned*, not the total.

---

## 9. Recovery mode

**Where:** `controller.py` → `run_recovery_until_confident`, `build_recovery_terminal_node`.

**When it runs:** all 12 normal rollouts finished without confidence, **and** a backend deadline is set. It always is through the API; direct controller calls without a deadline skip recovery.

**What it does:**
1. Collect up to 3 distinct valid SQL strings found so far.
2. Start **3 attempts in parallel** (`MCTS_RECOVERY_PARALLEL_WORKERS`). Each attempt:
   - starts from a deep copy of the **initial** state, not from the tree;
   - adds a "RECOVERY MODE" guidance step with a different strategy per attempt, plus the previous SQL. This guidance appears in the A5 prompt under `A5 CANDIDATE GUIDANCE`;
   - runs A5 at T=0.55, then A6 (T=0) only if execution failed, then A7.
3. Add every attempt to the candidate pool, including invalid ones, which are tagged `hitl_fallback_eligible`. Recovery nodes are **not** attached to the tree and nothing is backpropagated.
4. Run one confidence check (`should_stop_recovery_search_early`). It uses the same group-size, ratio and diversity rules as [5.3](#53-early-stop), but the ratio is computed over *high-quality nodes only*.

---

## 10. Scoring and ranking candidates

### 10.1 Result fingerprint

**Where:** `reward.py` → `normalize_execution_result`.

Two candidates "agree" when their results normalise to the same fingerprint:
- only row **values** are kept; column labels are dropped;
- when column names are unique, columns are reordered alphabetically, so the order in `SELECT` doesn't matter;
- floats are rounded to 8 decimal places;
- rows are sorted, **unless** the question is order-sensitive. That is the case when the intent has an `order_by`, or the question says order, sort, highest, lowest, top N, most, least, ….

### 10.2 Terminal reward (final score)

**Where:** `reward.py` → `calculate_terminal_reward`. The reward is recomputed against *all* terminal nodes:

```
reward = s · (0.75 + 0.20 · c + 0.05 · q)
```

- `s` is the semantic quality score; an invalid candidate scores 0.
- `c` is the share of comparable candidates (valid, fingerprintable, s > 0) whose **result fingerprint** matches.
- `q` is the share of comparable candidates whose **normalised SQL text** matches. It is a small tie-breaker between valid SQL forms.

> The Alpha-SQL paper's self-consistency reward (re-sample the same action N=5 times at T=1.0 and count matching results) is implemented as `calculate_paper_reward`, but it is **not called at runtime**. The production reward reuses agreement across rollouts instead, which costs no extra LLM calls.

### 10.3 Ranking paths

```mermaid
flowchart TD
    A{"did recovery run?<br/>(12 rollouts + 3 recovery attempts)"}
    A -- no --> B["rank_valid_distinct_candidates:<br/>valid nodes only<br/>group by normalised SQL<br/>representative = highest reward<br/>sort by (reward, occurrence count)"]
    B --> C["fill_with_independent_valid_rollouts<br/>→ up to 3 candidates (may be fewer)"]
    A -- yes --> D["rank_full_budget_hitl_candidates (V19 fail-open):<br/>any SELECT/WITH attempt, validity NOT required<br/>sort by reward, then (executed OK, quality, row count), then earliest<br/>distinct SQL first, then fill to 3"]
    C --> OUT["ranked_candidates"]
    D --> OUT
```

- **Normal path:** if early stop or full-budget convergence happened without recovery, only validated candidates are shown.
- **Fail-open path:** after the full 15-attempt budget, the reviewer still gets three real attempts to judge, even if the validators rejected them. Each candidate carries `hitl_fallback_*` tags.
  > ⚠ Because recovery always reports 3 attempts, this path is taken whenever recovery ran, **even if recovery reached confidence**.

### 10.4 What the UI receives

The service converts the top 3 into `CandidateResponse` objects with these fields:
- `rank`, `sql`, `reward`, `occurrence_count`;
- `reasoning_path`: the action names on the path;
- `execution_result`, `execution_error`;
- `answer_preview`: a deterministic "This candidate returned …" sentence from `final_answer.generate_candidate_preview`.

`rollouts_completed` counts normal rollouts only, not recovery attempts.

The whole `MCTSResult`, including the tree, is kept in the in-memory store (`alpha_sql_store.py`) under a `uuid4` search ID until the reviewer decides.

---

## 11. `POST /alpha-sql/select`: human approval and the final answer

**Where:** `alpha_sql_service.py` → `select_alpha_sql_candidate`, and `app/alpha_sql/final_answer.py` → `generate_final_answer`.

```mermaid
flowchart TD
    A["search_id, candidate_rank"] --> B{"search in store?"}
    B -- no --> E404["HTTP 404"]
    B -- yes --> C{"rank == 0?"}
    C -- yes --> R["delete search<br/>approved=false, 'rejected all candidates'"]
    C -- no --> D{"rank in top 3?"}
    D -- no --> E400["HTTP 400"]
    D -- yes --> F["generate_final_answer(original question,<br/>approved SQL, stored result)<br/>— SQL is NOT re-executed"]
    F --> G["delete search<br/>approved=true, final_sql, execution_result, message = answer"]
```

**How the final answer is written** (`generate_final_answer`):

| Case | Output |
|---|---|
| Execution error / unsuccessful result | An explanatory sentence with the error |
| 0 rows | "No {entity} matched the requested condition." (with a special wording for budget thresholds) |
| 1 row | "The matching {entity} is X. Label: value; …" (up to 6 details) |
| Many rows | "I found N matching {entities}: …" listing up to 8 rows, plus "The complete result table contains M additional row(s)." |
| Many rows, `FINAL_ANSWER_USE_LLM=true`, > 6 rows or > 4 columns | A 2–4 sentence LLM summary of the first 20 rows (T=0, 220 tokens), with the deterministic answer as fallback |

**Value formatting:** `None` becomes "not recorded", numbers get thousands separators, and percentage columns get `%`. Column labels come from a fixed EPC label map (`COLUMN_LABELS`).

If writing the answer fails for any reason, approval still succeeds with a generic "Candidate N was approved" message.

---

## 12. Other request paths

### 12.1 General chat

**Where:** `app/services/general_chat.py` → `generate_general_reply`.

1. **Instant replies.** Exact matches (after normalisation) get fixed answers: greetings, "what's your name", "who made you", "what can you do", ….
2. **LLM reply.** Otherwise one call (T=0, `max_tokens=48`) with the "EPC Database Assistant" system prompt: brief, no SQL, and never claim to have queried the database.
3. **Clean-up.** Control characters, `<think>` blocks and code fences are removed.
4. **Corruption check.** The reply is rejected if it contains known garbage fragments, too little readable ASCII (< 78%), or too many symbols (> 10%).
5. **Fallbacks.** "Model unavailable" on connection errors, and "could not generate a reliable response" for corrupted output.

### 12.2 Classification

`/chat` returns a placeholder reply and `should_run_classification=true`. Neither the frontend nor the backend implements a classification workflow yet.

### 12.3 `POST /baseline-query`

**Where:** `app/llm/text_to_sql.py` → `generate_baseline_sql`.

This is single-shot Text-to-SQL, kept for comparison. It makes one LLM call (schema + question, T=0, 800 tokens), then extracts the SQL, then runs `execute_safe_query` with 100 rows. There is no value retrieval, intent contract, validation or repair.

### 12.4 `POST /execute-sql`

Runs caller-supplied SQL through `execute_safe_query` (the read-only validator and `query_only`), returning up to 100 rows.

### 12.5 Health

- `GET /health` returns a **static** dictionary. It does not test the database or the LLM.
- `GET /health/llm` sends a 5-token "Reply: ok" prompt with a 5 s timeout and reports `ok` or the error.

---

## 13. Budgets and timings at a glance

| Item | Value | Where |
|---|---|---|
| UI timeouts | health 5 s · chat 120 s · search/select 300 s | `frontend/src/api.js` |
| Backend search deadline | 290 s | `ALPHA_SQL_BACKEND_TIMEOUT_SECONDS` |
| Per-LLM-request timeout | min(120 s, time left before the deadline) | `client.py` |
| Concurrent searches | 1 (global lock) | `alpha_sql_service.py` |
| Normal rollouts | up to 12, in rounds of 3 parallel workers | `controller.py` |
| Early-stop checkpoints | after 6, 9, 12 rollouts | `should_stop_complex_search_early` |
| Recovery | 3 parallel attempts, once | `run_recovery_until_confident` |
| Maximum SQL attempts per search | 15 (12 + 3) | — |
| A5 samples per expansion | 1 (runtime default) | `MCTS_RUNTIME_EXPANSION_SAMPLES` |
| A5 temperature | 0.25 (R1–R6) · 0.55 (R7–R12, recovery) | `get_rollout_generation_temperatures` |
| A1–A4, A6 temperature | 0.0 | `get_action_generation_settings` |
| UCT exploration constant | √2 | `selection.py` |
| Rows returned per query | 100 | `execute_safe_query` |
| Retrieved values in a prompt | 15 | `retriever.MAX_RESULTS` |
| Candidates shown to the reviewer | 3 | `REQUIRED_HITL_CANDIDATES` |
| Conversation history | last 12 turns, 1,800 chars each | `chat.py`, `api.js` |

**LLM calls per search, roughly:**
- 1 complexity classification;
- 0–1 shared plan;
- about 1 A5 call per rollout;
- 0–2 A6 calls per failed rollout;
- up to 3 recovery A5 calls plus their repairs.

A1–A4 add calls only when the shared plan fails.

---

## 14. Configuration reference

All variables are optional and are read from `.env` (loaded in `config.py`) or the environment.

| Variable | Default | Used in | Effect |
|---|---|---|---|
| `WRENCH_CHAT_URL` | project endpoint | `llm/client.py` | Chat endpoint (POSTed to as-is) |
| `WRENCH_CHAT_MODEL` | `gpt-5.2-chat` | `llm/client.py` | Model name in the payload |
| `WRENCH_CHAT_API_KEY` | empty | `llm/client.py` | Optional Bearer token |
| `WRENCH_CHAT_SEND_OPTIONAL_PARAMS` | `false` | `llm/client.py`, `controller.py` | Send `temperature` / `max_tokens` |
| `LLM_TIMEOUT_SECONDS` | `120` | `config.py` → `client.py` | Per-request timeout cap |
| `ALPHA_SQL_BACKEND_TIMEOUT_SECONDS` | `290` | `alpha_sql_service.py` | Whole-search deadline |
| `MCTS_PARALLEL_WORKERS` | `3` (1–3) | `controller.py` | Parallel rollouts per round |
| `MCTS_RECOVERY_PARALLEL_WORKERS` | `3` (1–3) | `controller.py` | Parallel recovery attempts |
| `MCTS_RUNTIME_EXPANSION_SAMPLES` | `1` | `config.py` | A5 samples per expansion |
| `MCTS_EXPANSION_SAMPLES` | `3` | `alpha_sql_service.py` | Configured A5 samples (capped by the line above) |
| `MCTS_MAX_SIMULATION_STEPS` | `10` | `alpha_sql_service.py` | Simulation step limit |
| `MCTS_SIMPLE_ROLLOUTS` / `MCTS_COMPLEX_ROLLOUTS` | `6` / `12` | `alpha_sql_service.py` | Checkpoint only (see [4.3](#43-complexity-classification)) |
| `MCTS_EXPANSION_TEMPERATURE` / `MCTS_SIMULATION_TEMPERATURE` | `0.85` | `alpha_sql_service.py` | ⚠ Read but overridden by the fixed 0.25/0.55 schedule |
| `MCTS_COMPLEX_EARLY_STOP_ENABLED` | `true` | `config.py` | Enable early stop |
| `MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS` | `5` | `config.py` | Minimum rollouts (effectively 6) |
| `MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING` | `3` | `config.py` | Minimum agreement group size |
| `MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO` | `0.60` | `config.py` | Agreement ratio |
| `MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY` | `0.95` | `config.py` | "High quality" threshold |
| `FINAL_ANSWER_USE_LLM` | `false` | `final_answer.py` | LLM summary for large results |
| `ALPHASQL_ACTION_TRACE` | `true` | `action_trace.py` | Per-action trace logging |
| `ALPHASQL_ACTION_TRACE_DIR` | `logs/alpha_sql` | `action_trace.py` | Trace directory |
| `ALPHASQL_ACTION_TRACE_MAX_CHARS` | `8000` | `action_trace.py` | Truncation per trace entry |
| `ALPHASQL_ACTION_TRACE_SESSION_RESET` | `false` | `action_trace.py` | Clear `all_queries.log` on start |
| `VITE_API_BASE_URL` | `http://<host>:8000` | `frontend/src/api.js` | Backend URL for the UI |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | local Qwen values | `config.py` | ⚠ Unused (left from the llama.cpp setup) |

---

## 15. Review notes: known issues and inconsistencies

These were found while tracing the flow for this document. The seven **likely bugs** below have been **fixed**; the other items are listed for follow-up and have not been changed.

### Likely bugs (all fixed)

| # | Where | Issue | Fix |
|---|---|---|---|
| 1 | `alpha_sql_service.py` → `run_alpha_sql_search` | The search lock is acquired *before* the `try/finally`, and the timeout env var is parsed between the two. A non-numeric `ALPHA_SQL_BACKEND_TIMEOUT_SECONDS` raises before `finally`, so the lock is never released and every later search reports "another search is running". | The timeout is now validated before the lock is taken. |
| 2 | `controller.py` → `remove_sql_comments` | The block-comment regex is `r"/\\*.*?\\*/"`, which matches `/…/` rather than `/* … */`. SQL containing two divisions can be mangled by `normalize_sql`, so different queries may be treated as the same candidate. | Pattern corrected to `r"/\*.*?\*/"`. |
| 3 | `action_executor.py` → `normalize_generated_aggregate_filter_shape` | In one branch (a top-level GROUP BY already present), the repair can produce `… HAVING … GROUP BY …`, which SQLite rejects. | `HAVING` is now inserted after the existing `GROUP BY` clause. |
| 4 | `action_executor.py` (schema-wide lookup comparison) | `re.sub(r"\\s+", …)` in a raw string matches a literal backslash, so the intended whitespace normalisation doesn't happen. | Pattern corrected to `r"\s+"`. |
| 5 | `app/llm/response_parser.py` | Prose such as "Here is the query **with** a join: SELECT …" is cut at the word "with", and a closing fence followed by text can leave ```` ``` ```` in the SQL. | A complete fenced block is preferred; `WITH` only counts when it starts a CTE; a stray fence ends the SQL. |
| 6 | `expansion.py` → `build_a5_diversity_state` | The "be different from previous SQL" guidance is written into `reasoning_history`, which no prompt reads, so it has no effect. The recovery guidance (§9) had the same problem. | The A5 prompt now includes an `A5 CANDIDATE GUIDANCE` section when such steps exist; otherwise the prompt is unchanged. |
| 7 | `scripts/test_failopen_hitl_v19.py` | Loads `question_intent.py` / `controller.py` from `scripts/` instead of `app/alpha_sql/`, so it fails as written. | Path now points at `app/alpha_sql/`. (`test_intent_filter_v15.py`, `test_intent_owner_v17.py` and `test_parallel_mcts_v14.py` have the same path problem and are not yet fixed.) |

### Behaviour differs from settings or comments

- **Rollout count.** SIMPLE/COMPLEX classification doesn't change the rollout budget ([4.3](#43-complexity-classification)).
- **Temperatures.** MCTS temperatures and `max_tokens` aren't sent to the LLM unless `WRENCH_CHAT_SEND_OPTIONAL_PARAMS=true`. `MCTS_EXPANSION_TEMPERATURE` / `MCTS_SIMULATION_TEMPERATURE` are overridden.
- **Fail-open ranking.** It runs whenever recovery ran, even after recovery reached confidence ([10.3](#103-ranking-paths)).
- **Unequal confidence rules.** The normal-round early stop counts invalid rollouts in its ratio; the recovery check doesn't, so recovery declares confidence more easily.
- **Stale comments and docstrings.** Many still describe a local Qwen / llama.cpp model; the active client is the remote chat API.
- **Lost expansion counters.** Selection and expansion use slightly different "needs more samples" rules. Expansion attempt counters are dynamic attributes that aren't carried through the per-round copy and merge, so a round may re-attempt actions on nodes that already have children.
- **Different SQL normalisers.** The reward uses case and whitespace only; the controller also strips table qualifiers. Floats are rounded to 8 places in the reward and 12 in the scope comparison.
- **Unused value.** `rephrased_question` (A1) is stored but not read by later prompts.

### Dead or unused code

- **Reward functions:** `calculate_paper_reward`, `generate_valid_reward_samples` and `combine_paper_and_semantic_reward` are not called at runtime. The reward cache is written but effectively never read.
- **Rollout count:** `choose_rollout_count` is used by test scripts only.
- **Controller fallback builders:** `build_projection_fallback_sql`, `build_fallback_candidate` and `execution_payload_matches` are never called.
- **Planner:** `build_canonical_sql_candidates` (~750 lines) is used by scripts only.
- **Prompts:** the A6 and A7 entries in `prompts.py` are unused; A6 builds its own prompt, and A7 is deterministic.
- **Config:** `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `MCTS_ROLLOUTS`, `MCTS_REWARD_SAMPLES` and `MCTS_EXPLORATION_CONSTANT` in `config.py` are unused.
- **Human selection:** `human_selection.py` is the CLI version of HITL and is used by a script only.

### Operational

- **Search store.** It has no expiry, so abandoned searches (each holding a full MCTS tree) stay in memory until restart.
- **Health check.** `/health` always reports healthy.
- **Read-only check is broad.** The forbidden-keyword list blocks `SQLite REPLACE()` and any statement containing the word `ANALYZE`. The `;` split also rejects semicolons inside string literals.
- **Index sampling.** Only the first 500 distinct values per column, in sort order, are indexed.
- **Stale value cache.** `rebuild_value_index` doesn't clear the action executor's own value-retrieval cache.
- **Uncached rule passes.** `build_question_intent` (a large regex pass) runs many times per validation and isn't cached. `read_database_schema` opens new connections on each call.
- **`requirements.txt` encoding.** The file is UTF-16 encoded and leaves `datasketch`, `rapidfuzz` and `sentence-transformers` unpinned.
