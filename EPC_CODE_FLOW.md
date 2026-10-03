# EPC Agentic AI — How a Question Flows Through the Code

This document follows one user question from the browser to the final answer,
naming every folder, file and function it passes through. It describes the code
as it is on 2026-09-29, including everything changed in the code-review session
(summarised at the end).

Example question used throughout: **"Show all active projects ordered by approved budget."**

---

## 0. The big picture

```
Browser (React)                     FastAPI backend (Python)
─────────────────                   ────────────────────────────────────────────────
frontend/src/App.jsx
  handleSubmit ──► api.js ──POST /chat──► app/api/chat.py
                                            process_chat_message
                                              ├─ general chat  → LLM reply   (done)
                                              └─ database query → should_run_mcts=True
  (if should_run_mcts)
  ──► api.js ──POST /alpha-sql/search──► app/api/alpha_sql_routes.py
                                            → app/api/alpha_sql_service.py
                                               → app/alpha_sql/controller.py  run_mcts_search
                                                   12 rollouts (4 rounds × 3 parallel)
                                                   each rollout = A1..A7 actions
                                                     → action_executor.py → LLM (Wrench API)
                                                     → value_retrieval/ (LSH, edit, ChromaDB, RRF)
                                                     → validators + SQLite execution
                                                     → reward.py
                                                   early stop / 3 recovery attempts
                                                   rank → top 3 candidates
  ◄──────────── top 3 SQL cards (HITL) ─────┘
  handleCandidateSelection
  ──► api.js ──POST /alpha-sql/select──► select_alpha_sql_candidate
                                            → final_answer.py generate_final_answer
  ◄──────────── final answer (no SQL re-run) ─┘
```

---

## 1. Folder map

| Folder | What lives there |
|---|---|
| `frontend/src/` | React UI: `App.jsx` (screens, cards), `api.js` (HTTP calls), `App.css` |
| `app/main.py` | FastAPI app, startup warm-up, health endpoints |
| `app/api/` | HTTP layer: `/chat` (`chat.py`), `/alpha-sql/*` (`alpha_sql_routes.py`, `alpha_sql_service.py`, `alpha_sql_schemas.py`, `alpha_sql_store.py`) |
| `app/services/` | Message routing (`intent_router.py`) and general chat (`general_chat.py`) |
| `app/alpha_sql/` | The Alpha-SQL MCTS engine: controller, rollout, selection, expansion, simulation, node, actions, action executor, prompts, question intent + contracts, validators, reward, final answer, trace logging |
| `app/value_retrieval/` | Database-value retrieval: LSH index (`index.py`), retriever (`retriever.py`), ChromaDB vector store (`vector_store.py`), data classes (`models.py`) |
| `app/database/` | SQLite access: `connection.py`, `schema_reader.py`, `sql_validator.py`, `query_executor.py` |
| `app/llm/` | LLM client for the remote Wrench chat API (`client.py`) and SQL extraction (`response_parser.py`) |
| `app/config.py` | Paths and settings (`DATABASE_PATH`, `CHROMA_PATH`, MCTS settings) |
| `data/` | `epc_database.db` (SQLite) and `chroma/` (stored value vectors) |
| `logs/alpha_sql/` | `latest_query.log` (last question) and `all_queries.log` (history) |
| `scripts/` | Test scripts (not used at runtime) |

---

## 2. Backend start-up (before any question)

When uvicorn starts `app/main.py`:

1. **`lifespan()`** calls **`_warm_value_retrieval()`**, which:
   - **`get_value_index()`** → `app/value_retrieval/index.py` **`build_value_lsh_index()`**: reads every distinct value
     (up to 500 per column) from SQLite and builds a **MinHash LSH** index (128 permutations, threshold 0.20,
     character 3-grams + word stems/prefixes).
   - **`get_embedding_model()`**: loads `sentence-transformers/all-MiniLM-L6-v2` and runs one tiny encode.
   - **`sync_value_embeddings()`** → `vector_store.py` **`sync_value_vectors()`**: makes sure every database value
     has a stored vector in **ChromaDB** (`data/chroma/`, collection `epc_value_embeddings`). Only new values are
     embedded; values that no longer exist are deleted. Prints e.g.
     `chroma_vectors=239 (added=0, removed=0, 0.11s)`.
2. Importing `app/alpha_sql/action_trace.py` creates `logs/alpha_sql/` if missing.
3. Routers are registered: `app.include_router(chat_router)` and `app.include_router(alpha_sql_router)`.

---

## 3. Step 1 — The user types a question (frontend)

**File:** `frontend/src/App.jsx`

1. **`handleSubmit(event)`** runs when the user presses send.
2. It calls **`routeChatMessage(...)`** in `frontend/src/api.js`, which sends
   **`POST /chat`** with the message and the recent chat history (timeout 120 s).

---

## 4. Step 2 — Routing the message (`POST /chat`)

**File:** `app/api/chat.py` → **`process_chat_message(request)`**

1. **`_resolve_message_with_history()`** — if there is chat history and the message is a follow-up
   ("now show its contractor id"), one **LLM call** rewrites it into a standalone question. With no history it
   returns the message unchanged (no LLM call).
2. Decide the intent:
   - **`looks_like_epc_database_query()`** (regex guard in `chat.py`) → database query, or otherwise
   - **`classify_message()`** in `app/services/intent_router.py` (keyword/pattern rules, **no LLM**) →
     `CLASSIFICATION`, `DATABASE_QUERY` or `GENERAL_CHAT`.
3. Result:
   - **General chat** → `app/services/general_chat.py` **`generate_general_reply()`** (LLM call) → reply returned,
     done.
   - **Database query** → returns `should_run_mcts=True` (no answer yet).
   - **Classification** → returns `should_run_classification=True`.

---

## 5. Step 3 — Starting the search (`POST /alpha-sql/search`)

**Frontend:** `App.jsx` sees `should_run_mcts` and calls **`searchAlphaSQL()`** in `api.js` →
**`POST /alpha-sql/search`** (timeout 300 s).

**Route:** `app/api/alpha_sql_routes.py` **`start_alpha_sql_search()`** →
`app/api/alpha_sql_service.py` **`run_alpha_sql_search(question)`**:

1. Takes a **lock** so only one search runs at a time (a second request gets an error message).
2. Sets a **290-second deadline** (`ALPHA_SQL_BACKEND_TIMEOUT_SECONDS`) and installs it for all LLM calls with
   **`set_search_deadline()`** (`app/llm/client.py`).
3. Calls **`_run_alpha_sql_search_unlocked()`**, which:
   - **`clear_reward_cache()`** (`reward.py`),
   - reads settings (`MCTS_EXPANSION_SAMPLES`, temperatures, `MCTS_MAX_SIMULATION_STEPS`),
   - builds the schema text with **`format_schema_for_llm()`** (`app/database/schema_reader.py`),
   - creates a **`ReasoningState`** (`app/alpha_sql/state.py`) holding the question and schema,
   - calls **`run_mcts_search(...)`** with `number_of_rollouts = MCTS_MAX_ROLLOUTS` (12).
4. If the deadline hits before any SQL exists, it raises **`AlphaSQLSearchTimeoutError`** (HTTP 400). If SQL exists,
   the controller already returns the top 3 instead (see §6.4).

---

## 6. Step 4 — The MCTS controller

**File:** `app/alpha_sql/controller.py` → **`run_mcts_search()`**

### 6.1 Setup
- **`get_runtime_expansion_samples()`** → caps A5 to **1 SQL per expansion** (`MCTS_RUNTIME_EXPANSION_SAMPLES=1`).
- **`begin_query_trace(question)`** (`action_trace.py`) → starts `latest_query.log` and appends a header to
  `all_queries.log`.
- Creates the root **`MCTSNode`** (`app/alpha_sql/node.py`).

### 6.2 The round loop — 12 rollouts as 4 rounds of 3
For each round:
1. **Deadline check** (`_search_deadline_passed`).
2. **`round_root_snapshot = deepcopy(root)`** — all three workers start from the same frozen tree.
3. **`get_rollout_generation_temperatures()`** → **0.25 for R1–R6, 0.55 for R7–R12**.
4. **`plan_parallel_round()`** — **virtual loss**: gives each of the 3 workers a *different* branch
   (at an unexpanded node each worker reserves a different action, A5 first; when descending, other workers'
   planned visits count as losses in UCT). Logged as
   `branch assignments: R1: ROOT -> expand A5 | R2: ROOT -> expand A2 | ...`.
5. **`ThreadPoolExecutor`** runs 3 × **`_run_parallel_rollout_worker()`**, each on its own copy of the tree,
   calling **`run_single_rollout(..., forced_path, forced_action)`** (§7).
6. **`_merge_worker_tree_delta()`** merges each worker's new visits/rewards/children back into the real tree.
7. Stop checks:
   - hard deadline → stop and rank what exists;
   - **`should_stop_complex_search_early()`** — from rollout 6: ≥3 matching high-quality answers, ≥60% agreement;
   - **`should_stop_for_time_budget()`** — soft stop when little time is left and a good candidate exists.

### 6.3 Recovery (only if all 12 rollouts finish without confidence)
**`run_recovery_until_confident()`** → 3 × **`_run_parallel_recovery_worker()`** in parallel →
**`build_recovery_terminal_node()`**: a direct A5 (temperature **0.55**, with a per-attempt "strategy" hint and the
previous valid SQL) → A6 if needed → A7. Finished attempts are kept even if another one hits the deadline.

### 6.4 Ranking the final candidates
- Normal case: **`rank_distinct_candidates()`** + **`fill_with_independent_valid_rollouts()`** → top valid SQL.
- After all 15 attempts, or when the deadline hits: **`rank_full_budget_hitl_candidates()`** → top 3 by final
  reward (**`calculate_terminal_reward()`**), valid ones always first; failed ones may fill empty slots and are
  marked for the UI.

---

## 7. One rollout

**File:** `app/alpha_sql/rollout.py` → **`run_single_rollout()`**

1. **Selection** — follow the worker's assigned `forced_path`; without one, **`select_node_for_expansion()`**
   (`selection.py`) walks the tree by **UCT** (`calculate_uct_score`, c = √2).
2. **Expansion** — **`expand_action()`** (`expansion.py`) runs the worker's assigned action once
   (falls back to **`expand_node()`** if nothing new could be created). Duplicate states are skipped
   (`create_state_fingerprint`).
3. **`choose_expanded_child()`** — continue from the new child.
4. **Simulation** — **`simulate_from_node()`** (`simulation.py`) keeps choosing actions with
   **`choose_simulation_action()`** until A7: valid A5 → A7; failed A5 → A6; A6 → A7; otherwise a random valid action.
5. **Reward** — **`calculate_provisional_rollout_reward()`** (`reward.py`):
   `semantic × (0.75 + 0.20·consistency + 0.05·support)`, where consistency compares with *other* rollouts
   (0.5 when there are none yet).
6. **Backpropagation** — **`terminal_node.backpropagate(reward)`** (`node.py`) updates visits and total reward up
   the path.
7. **`trace_rollout_summary()`** (`action_trace.py`) writes the rollout block to both logs.

Allowed action orders come from `app/alpha_sql/actions.py` (`VALID_TRANSITIONS`, each action once per path).

---

## 8. One action (A1–A7)

**File:** `app/alpha_sql/action_executor.py`

**`execute_action(state, action, temperature)`**
→ sets the active question contract (`_active_contract`)
→ **`_execute_action_with_trace()`** (calls `trace_action_start` / `trace_action_result`)
→ **`_execute_action_impl()`**:

| Action | What happens | LLM call? |
|---|---|---|
| **A1** Question rephrasing | prompt → LLM → cleaned (`remove_sorting_from_conditions`) → `state.rephrased_question` | yes |
| **A2** Schema selection | prompt → LLM → planner hard contract appended → `state.selected_schema` | yes |
| **A3** Value identification | prompt (includes retrieved values) → LLM → **`sanitize_a3_output()`** drops ungrounded filters → `state.identified_values` | yes |
| **A4** Function identification | prompt → LLM → **`sanitize_a4_output()`** + hard contract → `state.identified_functions` | yes |
| **A5** SQL generation | prompt → LLM → **`safely_extract_sql()`** → normalisation → **`execute_sql_and_update_state()`** | yes |
| **A6** SQL revision | skipped if SQL is already valid or an entity can't be grounded; deterministic column-owner repair first; otherwise up to 2 LLM repairs | sometimes |
| **A7** Termination | marks the state terminal | no |

How an LLM action is built:
1. **`get_action_generation_settings()`** — A1–A5 use the rollout temperature (≤ 0.55); A6 uses 0.0.
2. Prompt: **`build_standard_action_prompt()`** (A1–A5) or **`build_sql_revision_prompt()`** (A6), with the action
   instructions from `prompts.py` **`get_action_prompt()`**. A2–A4 prompts include the earlier steps on the same
   path (`build_reasoning_history`).
3. **`_generate_action_response()`** → **`_generate_chat_completion_text()`** →
   `app/llm/client.py` **`generate_chat_completion()`** → HTTPS POST to the Wrench chat API
   (`gpt-5.2-chat`, with temperature because `WRENCH_CHAT_SEND_OPTIONAL_PARAMS=true`).

What goes into the A5 prompt (and why it stays grounded):
- the question, **`get_state_semantic_contract()`** (intent + entity rules), **`build_structured_query_plan()`**
  (`query_planner.py`), result-grain and relationship-scope rules, the full schema, A2/A3/A4 outputs, and
- **`get_value_retrieval_context()`** — the retrieved database value (§9).

---

## 9. Value retrieval (finding real database values)

**Entry points (both in `action_executor.py`):**
- **`get_value_retrieval_context(state)`** — the value shown to A3/A5/A6
  → `get_cached_value_retrieval_context()` → `retriever.py` **`format_retrieved_values_for_prompt()`**.
- **`get_state_semantic_contract(state)`** — for named entities: `question_intent.py`
  **`build_question_intent()`** → `entity_contract.py` **`extract_entity_filters()`** → one
  **`retrieve_relevant_values(expected_column=..., raw_phrase=...)`** per entity →
  **`ground_entity_filters()`** → becomes a mandatory "CANONICAL ENTITY FILTER".

**`retrieve_relevant_values()`** (`app/value_retrieval/retriever.py`):

1. **Pre-check** — **`retrieve_exact_values()`** / **`find_words_needing_change()`**: if every word is an exact
   database value, a schema word, an ordinary query word or a number, the exact values go straight to MCTS
   (LSH skipped).
2. **LSH** — **`retrieve_lsh_scoring_pool()`**:
   - **`retrieve_lsh_candidates()`** queries the MinHash index with every 1–4-word phrase (+ exact mentions);
   - **`filter_candidates_by_table_context()`** keeps values from tables the question names
     (or only the expected column for entity lookups);
   - **`limit_lsh_candidates_for_scoring()`** caps at 100.
3. **Embeddings** — **`calculate_embedding_similarities()`**: question phrases are embedded with
   sentence-transformers (**`encode_texts()`**); the candidates' vectors are **read from ChromaDB**
   (`vector_store.py` **`get_value_vectors()`**); cosine similarity, best phrase per candidate.
4. **Edit distance** — **`calculate_edit_metrics()`** (Levenshtein + multi-word prefix/abbreviation matching).
5. **Thresholds** — a candidate is kept if edit distance ≤ 0.30 **or** cosine ≥ 0.60 **or** it is written exactly in
   the question.
6. **Schema score** — **`calculate_schema_context_score()`**: 0.70 if its table is named in the question (0 if other
   tables are named), plus up to 0.30 for word overlap with table/column/value names.
7. **Ranking** — **`rank_by_rrf()`**: **`assign_ranks()`** ranks edit, embedding and schema separately;
   **`calculate_rank_fusion()`**:
   `RRF = 0.30/(60 + edit rank) + 0.30/(60 + embedding rank) + 0.40/(60 + schema rank)`, normalised to 1.0.
8. **Only the #1 candidate** is returned (`MAX_RESULTS = 1`).
9. The full step-by-step report (**`_format_retrieval_report()`**) is written to both logs by
   `action_trace.py` **`trace_value_retrieval()`**.

---

## 10. Validating and executing the SQL

**`execute_sql_and_update_state(state, sql)`** (`action_executor.py`), in order:

1. **`_qualified_column_ownership_errors()`** — every `table.column` must belong to that table.
2. **`validate_sql_value_grounding()`** — every text literal must be a retrieved/grounded value; `LIKE '%…%'` only if
   the user asked for partial matching.
3. **`execute_safe_query()`** (`app/database/query_executor.py`) → **`validate_sql()`** (`sql_validator.py`: one
   read-only SELECT/WITH, no comments tricks) → **`get_connection()`** (`connection.py`, read-only) → up to 100 rows.
4. **`validate_sql_semantics()`** (`semantic_validator.py`) — does the SQL answer the question (outputs, filters,
   grouping, ordering, special contracts such as the schema-wide lookup and the project/expense/vendor bundle)?
   It also runs **`validate_structure()`** (`structural_validator.py`, sqlglot): join keys, required filters proven
   through joins / `EXISTS` / `IN (subquery)`, projection and aggregate grain.
5. The outcome (`success`, `semantic_success`, `value_grounding_success`, errors, quality score) is stored on the
   state; a failure makes the simulation go to A6.

---

## 11. Step 5 — Sending the top 3 to the human (HITL)

Back in `alpha_sql_service.py`:
1. **`save_search()`** (`alpha_sql_store.py`) keeps the result in memory under a `search_id`.
2. **`convert_candidate_to_response()`** for the top 3:
   - **`generate_candidate_preview()`** (`final_answer.py`) — a short deterministic preview of the result,
   - **`validation_passed`** = `is_valid_terminal_node()`.
3. Returns **`AlphaSQLSearchResponse`** (`alpha_sql_schemas.py`).

**Frontend:** `App.jsx` renders each candidate with **`CandidateCard`** (SQL, score, reasoning path, preview,
result table via **`ResultTable`**). Failed candidates show **"FAILED VALIDATION · CANNOT BE APPROVED"** and a
disabled button.

---

## 12. Step 6 — The human approves one candidate (`POST /alpha-sql/select`)

1. `App.jsx` **`handleCandidateSelection()`** → `api.js` **`selectCandidate()`** → **`POST /alpha-sql/select`**.
2. `alpha_sql_routes.py` **`approve_alpha_sql_candidate()`** → `alpha_sql_service.py`
   **`select_alpha_sql_candidate()`**:
   - rank 0 = "reject all" → the search is deleted;
   - an invalid candidate is **refused** (HTTP 400);
   - otherwise **`generate_final_answer()`** (`final_answer.py`) writes the answer text from the **already executed**
     result (deterministic; an LLM is used only if `FINAL_ANSWER_USE_LLM` is on and the result is wide);
   - **`delete_search()`** clears it from memory.
3. The frontend shows the final answer and result table. **No SQL is executed again.**

---

## 13. Where the LLM is called (one question)

| Place | When |
|---|---|
| `chat.py` `_resolve_message_with_history` | only for follow-up messages with history |
| `general_chat.py` `generate_general_reply` | only for general chat |
| A1, A2, A3, A4 | each time that action runs in a rollout |
| A5 | every rollout that reaches SQL generation |
| A6 | only when the SQL has a hard error (max 2 attempts) |
| Recovery | A5 (and possibly A6) per recovery attempt |
| `final_answer.py` | only if `FINAL_ANSWER_USE_LLM` is enabled |

Not LLM-based: routing (`intent_router.py`), value retrieval, validation, reward, ranking, early stopping.

---

## 14. What the logs contain

`logs/alpha_sql/latest_query.log` (rewritten per question) and `all_queries.log` (append-only), written by
`app/alpha_sql/action_trace.py`:
- a header with the question;
- **VALUE RETRIEVAL** blocks: pre-check, LSH candidates, threshold rejects, edit / cosine / schema rankings,
  RRF working, selected #1;
- one block per rollout: exact path, each action's output, SQL, validation result, reward.

Per-call LLM times and round times are printed to the **backend console** (`[LLM:A5] 4.8s`,
`round=1 complete | wall_clock=…`, `search_total=…`), not to the log files.

---

## 15. What was changed in the 2026-09-28/29 code-review session

| Area | Change | Files |
|---|---|---|
| A1–A4 | Real per-node LLM calls at the rollout temperature (was one shared plan at 0.0); A2–A4 see their path history | `action_executor.py`, `controller.py`, `alpha_sql_service.py` |
| Value retrieval | LSH is the only candidate gate (removed the top-30 whole-database scans) | `retriever.py` |
| Value retrieval | Pre-check: correct wording skips LSH / edit / embedding | `retriever.py` |
| Value retrieval | DB-value vectors stored in ChromaDB (`data/chroma/`), telemetry off | `vector_store.py` (new), `retriever.py`, `main.py`, `config.py`, `requirements.txt`, `.gitignore` |
| Value retrieval | RRF = 0.30 edit + 0.30 embedding + 0.40 schema on separate ranks; only #1 returned | `retriever.py`, `models.py`, `action_executor.py` |
| Logging | VALUE RETRIEVAL blocks in both logs | `retriever.py`, `action_trace.py`, `action_executor.py` |
| Reward | A rollout no longer agrees with itself (round 1 no longer gets consistency 1.0) | `reward.py` |
| Templates | Removed hand-written SQL for the project/expense/vendor and schema-wide questions and `build_canonical_sql_candidates`; validators check rules instead of exact text | `action_executor.py`, `semantic_validator.py`, `question_intent.py`, `query_planner.py` |
| Entity parsing | Fixed quote/punctuation stripping, "contractor id" ≠ contractor_name, "for project_id 2" not a name | `question_intent.py`, `entity_contract.py` |
| Structural validator | Filters proven through join equalities and `IN (subquery)` | `structural_validator.py` |
| Classifier | Removed the complexity classifier (an LLM call that changed nothing) | `alpha_sql_service.py`, `controller.py`, deleted `query_complexity.py` |
| Deadline | Finished recovery attempts are kept when the deadline hits | `controller.py` |
| HITL | Failed candidates are labelled and cannot be approved (UI + backend) | `alpha_sql_schemas.py`, `alpha_sql_service.py`, `App.jsx`, `App.css` |
| Parallel MCTS | Virtual-loss planning so the 3 workers in a round take different branches | `controller.py`, `rollout.py` |

Unchanged by design: 12 rollouts in rounds of 3, 3 recovery attempts, temperatures 0.25 (R1–R6) / 0.55
(R7–R12 and recovery).

### Known drawbacks (documented, not fixed)
- A single-word shortened name with a typo (e.g. "ElectroK" for "ElectroTech Systems") is not matched.
- The table filter drops values from related tables ("purchase orders from electrotek").
- LSH can miss a one-word query against a multi-word value ("Aquapur").
- With only #1 returned, a one-word exact match can beat the intended value ("vendr solar comp" → "Solar").
- If retrieval misses a name, A6 can drop that filter and the unfiltered SQL can still score high.
- The SQL extractor accepts text that merely starts with `with:`.
- More LLM calls per rollout (A1–A4 + varied paths) make simple questions slower (~40 s observed).
