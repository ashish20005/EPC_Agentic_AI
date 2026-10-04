# EPC Agentic AI — Refactoring Plan

**Goal:** make the codebase cleaner, better structured and easier for an entry-level engineer to understand, **without changing what it does**.

**Read with:** [PROCESS_FLOW.md](PROCESS_FLOW.md) (how the system works today) and the [README](../README.md).

> **Representative plan: expect to adapt it.** This plan was written on a system with **no access** to the organisation's LLM endpoints, databases or embedding model, using a sanitised stand-in schema. The constraints below (especially C2 "no LLM" and C3 "no embeddings") and all measured numbers describe that system. The refactoring itself will be done in the real environment, where those resources exist, so some steps will need tweaking. The rules for adapting it, and the requirement to record every deviation, are in [CLAUDE.md](../CLAUDE.md). Record deviations in the **Plan adjustments log** at the end of this document.

---

## Contents

1. [Summary: how much can be refactored](#1-summary-how-much-can-be-refactored)
2. [Constraints and what "must not change"](#2-constraints-and-what-must-not-change)
3. [Current state: the evidence](#3-current-state-the-evidence)
4. [Target architecture](#4-target-architecture)
5. [Design patterns to adopt (with examples)](#5-design-patterns-to-adopt-with-examples)
6. [The phased plan](#6-the-phased-plan)
7. [Pull-request sequence and verification gates](#7-pull-request-sequence-and-verification-gates)
8. [What must NOT be refactored yet](#8-what-must-not-be-refactored-yet)
9. [Risks and how to handle them](#9-risks-and-how-to-handle-them)
10. [Coding standards for the team](#10-coding-standards-for-the-team)
11. [Effort estimate](#11-effort-estimate)
12. [Glossary for new engineers](#12-glossary-for-new-engineers)

---

## 1. Summary: how much can be refactored

**Short answer: almost all of the structure can change, and almost none of the behaviour should.**

| Category | Share of code | Can it be refactored now? |
|---|---|---|
| File layout, module boundaries, function size, naming | ~90% of the 36k lines | **Yes.** These are pure moves and splits, verified by snapshot tests. |
| Logging, config, dead code, duplicated helpers, import-time side effects | spread across all modules | **Yes.** Low risk. |
| Interfaces around the LLM, the embedding model and the database | `llm/`, `value_retrieval/`, `database/` | **Yes.** This is what makes the code testable without the LLM or the model. |
| EPC domain knowledge scattered across 8 modules | ~800 hard-coded table/column references | **Yes.** It can be gathered into one module with *identical values*, which is the biggest win for porting to the real schema. |
| Prompt text, rule logic and order, thresholds, reward formulas, ranking | the "brain" of the system | **No.** These can't be judged without a live LLM and real data. Move them, but keep them byte-identical. |
| Known behaviour quirks (PROCESS_FLOW §15) | — | **No.** Each needs a product decision plus a live evaluation (see [§8](#8-what-must-not-be-refactored-yet)). |

**The guiding rule for every PR:**

> A refactoring PR may change **where** code lives and **how** it is organised. It may not change **what** the system sends to the LLM, **what** SQL it produces deterministically, **what** it validates, or **what** the API returns. That is proven by snapshot ("golden") tests that must stay byte-identical.

### ⚠ Fix before sharing this copy any further

This copy is meant to be sanitised, but **`app/llm/client.py` still contains the organisation's real LLM endpoint URL**: once as the default value of `WRENCH_CHAT_URL` (line ~24) and once in a docstring (line ~445). This is the first task in Phase 1 (step 1.1). Both should become a neutral placeholder, with the real value supplied only via `.env`.

---

## 2. Constraints and what "must not change"

### 2.1 The constraints

| # | Constraint | Consequence for refactoring |
|---|---|---|
| C1 | **The database contract is fixed.** This copy has a sanitised stand-in schema (10 tables in `app/database/schema.sql`); the real organisation has its own. | No table or column may be renamed, added or removed, and every hard-coded table/column reference must keep the same value. |
| C2 | **No LLM connection.** | No change can be validated by "run it and see if answers are still good". Everything must be proven equivalent offline. |
| C3 | **No embedding model downloaded.** | Code paths that encode text can't run. Tests need a deterministic stand-in embedder. |
| C4 | **The intern will port this to the real schema later.** | Domain knowledge must end up in *one* clearly named place. |

### 2.2 The "frozen contracts"

These are the things a refactor must preserve exactly, and what proves each one:

| Contract | Example | How it is proven unchanged |
|---|---|---|
| Database schema | `schema.sql` | File untouched; contract test (step 3.4) |
| Prompts sent to the LLM | A5 prompt for a given state | Golden snapshot, byte-for-byte |
| Deterministic SQL | schema-wide lookup, project/expense/vendor bypass, aggregate repair | Golden snapshot |
| Intent / plan / validation outcomes | `build_question_intent(q).to_prompt()`, `validate_sql_semantics(...)` | Golden snapshot over a question and SQL corpus |
| Scoring and ranking | terminal reward, fingerprints, ranked candidates | Golden snapshot plus an end-to-end replay run |
| HTTP API | `/chat`, `/alpha-sql/search`, `/alpha-sql/select` request/response JSON | Pydantic schema snapshot plus API tests using a fake LLM |
| Environment variable names | `WRENCH_CHAT_URL`, `MCTS_*`, … | Settings test listing every name |

> **Why prompts are a contract.** The LLM is a black box we can't call right now. If the prompt text is identical, the LLM sees exactly what it saw before, so its behaviour can't have been changed by the refactor. A one-character change to a prompt can't be proven safe offline.

---

## 3. Current state: the evidence

These numbers were measured on the current code.

### 3.1 Size and complexity

| Metric | Value |
|---|---|
| Python in `app/` | ~29k lines, 589 functions |
| Functions longer than 50 lines | 172 |
| Functions longer than 100 lines | 63 |
| Largest functions | `build_question_intent` **1,156** lines · `build_canonical_sql_candidates` 746 · `_execute_action_impl` **679** · `build_query_plan` 540 · `QuestionIntent.to_prompt` 408 · `calculate_semantic_quality` 389 · `run_mcts_search` 370 |
| Largest modules | `semantic_validator.py` **7,352** · `action_executor.py` 4,841 · `question_intent.py` 4,152 · `controller.py` 3,145 · `query_planner.py` 2,178 |
| Frontend | `App.jsx` 1,440 lines (one file, 6 components) |

### 3.2 Structural problems

| Problem | Evidence | Why it hurts a new engineer |
|---|---|---|
| **God modules** | 5 modules over 2,000 lines. `action_executor.py` mixes prompts, caching, LLM calls, SQL repair, grounding, execution and validation. | There's no way to "read one file and understand one thing". |
| **Domain knowledge scattered** | Table names hard-coded **180×** in `question_intent.py`, 99× in `query_planner.py`, 26× in `semantic_validator.py`, 22× in `retriever.py`. Column names 220× in the planner and 108× in the validator. Separate copies of column owners, join edges, aliases and labels live in 5 modules. | Porting to the real schema means hunting through 8 files, and missing one gives silent wrong answers. |
| **Debug output via `print`** | 132 `print()` calls, 51 of them `[AlphaSQL patch] … loaded` banners. No use of the `logging` module. | No log levels, no way to silence output, and noisy tests. |
| **Import-time side effects** | `action_trace.py` creates `logs/` and files on import. `main.py` loads the model at startup. `client.py` opens a connection pool on import. | Importing a module "does things", which is surprising and breaks tests. |
| **Hidden global state** | Module-level caches (`_REWARD_CACHE`, `_SHARED_SUPPORT_PLAN_CACHE`, …), two `lru_cache` layers, a thread-local search deadline, a global lock. | Behaviour depends on what ran earlier, which makes it hard to reason about and to test. |
| **No interfaces at the edges** | Modules call `generate_chat_completion` and `SentenceTransformer` directly. Tests fake them by monkeypatching module attributes (e.g. `controller.run_single_rollout = …`, 6+ scripts). | Can't swap in a fake LLM cleanly; tests break whenever a function moves. |
| **Configuration in 6 places** | 28 environment variables read across `config.py`, `client.py`, `controller.py`, `action_trace.py`, `final_answer.py` and `alpha_sql_service.py`. Several are unused or overridden. | "Where is this setting, and does it do anything?" has no single answer. |
| **Duplicated helpers with the same name** | `normalize_text` ×3, `remove_sql_comments` ×2, `_normalize` ×2, `normalize_message` ×2, `quote_identifier` ×2. *These are not all the same function.* | Easy to call the wrong one; looks like copy-paste. |
| **Dead code** | `calculate_paper_reward`, `build_canonical_sql_candidates` (~750 lines), controller fallback builders, `choose_rollout_count`, unused config values, unused A6/A7 prompts (see PROCESS_FLOW §15). | Readers waste time on code that never runs. |
| **Untyped dict contracts** | `execution_result` is a dict whose keys (`success`, `semantic_success`, `value_grounding_errors`, `hitl_fallback_*`, …) are added in different modules. | The shape of the most important data structure is undocumented. |
| **Tests are scripts, not a suite** | 72 `scripts/test_*.py`, no pytest. 28 currently fail: stale imports, wrong paths, or they need the LLM or model. 4 assert on *source text*. | Nobody can run "the tests" and trust the result. |

### 3.3 What is already good (keep it)

- **Clear pipeline concept.** The A1–A7 actions, the MCTS phases and the HITL gate are well separated *conceptually*. The refactor only needs to make the code match that concept.
- **Safety-first defaults.** Read-only SQL, `query_only`, single-search lock, deadline propagation, fail-safe fallbacks everywhere.
- **Good comments.** Most functions explain *why* they exist. Keep that habit.
- **Small, clean modules worth copying as style examples:** `actions.py`, `state.py`, `node.py`, `selection.py`, `sql_validator.py`, `models.py`.
- **Dependency direction is mostly sound.** `question_intent` imports nothing from `app`, and there are no inline (inside-function) imports.

---

## 4. Target architecture

### 4.1 Layers

```mermaid
flowchart TB
    subgraph API["api/ — HTTP only"]
        R1["routes: chat, alpha_sql, health"]
        SCH["request/response schemas"]
    end
    subgraph SVC["services/ — use cases"]
        CS["ChatService"]
        AS["AlphaSqlService (facade)"]
        ST["SearchStore"]
    end
    subgraph CORE["alpha_sql/ — the engine (pure Python, no HTTP, no env vars)"]
        SE["search/ — MCTS engine"]
        AC["actions/ — A1–A7 handlers"]
        IN["intent/ · planning/ · validation/"]
        SC["scoring/ · answer/ · prompts/"]
    end
    subgraph DOM["domain/ — EPC knowledge (single source of truth)"]
        CAT["catalog: tables, columns, FK edges"]
        VOC["vocabulary: aliases, synonyms, labels"]
    end
    subgraph PORTS["ports/ — interfaces"]
        PL["LLMClient"]
        PE["Embedder"]
        PD["Database"]
    end
    subgraph AD["adapters/ — real and fake implementations"]
        A1["WrenchChatClient · FakeLLMClient"]
        A2["SentenceTransformerEmbedder · HashingEmbedder"]
        A3["SqliteDatabase"]
    end
    API --> SVC --> CORE
    CORE --> DOM
    CORE --> PORTS
    AD -. implements .-> PORTS
    CFG["settings.py + container.py<br/>(read env once, wire adapters)"] --> API
    CFG --> AD
```

**The dependency rule:** arrows point *inward*.
- `alpha_sql/` never imports `fastapi`, never reads environment variables, and never talks to the network directly. It only uses the `ports/` interfaces.
- `domain/` imports nothing from the rest of the app.

### 4.2 Target folder layout

```
app/
  main.py                    # create FastAPI app, include routers (no logic)
  settings.py                # ONE pydantic Settings object for all env vars
  container.py               # composition root: builds adapters + services once
  api/
    routes/chat.py · routes/alpha_sql.py · routes/health.py · routes/debug.py
    schemas.py               # unchanged request/response models
  services/
    chat_service.py          # follow-up resolution + intent routing + general chat
    intent_router.py
    alpha_sql_service.py     # search + approve (lock, deadline, store)
    search_store.py          # SearchStore protocol + InMemorySearchStore
  domain/                    # ← the ONLY place to edit when porting to a new schema
    catalog.py               # tables, columns, column→owner, FK join edges
    vocabulary.py            # aliases, synonyms, display labels
    business_rules.py        # status literals ('Active', 'Delayed'), metric definitions
  ports/
    llm.py · embeddings.py · database.py
  adapters/
    llm/wrench_chat.py · llm/fake.py · llm/response_shapes.py
    embeddings/sentence_transformer.py · embeddings/hashing.py
    database/sqlite.py · database/sql_guard.py · database/schema_reader.py
  alpha_sql/
    state.py · node.py · actions.py            # small, already clean
    context.py               # SearchContext: caches, deadline, rng, tracer for ONE search
    search/
      engine.py              # run_mcts_search: orchestration only
      rounds.py · tree_merge.py · rollout.py · selection.py
      expansion.py · simulation.py · early_stop.py · recovery.py · ranking.py
    actions/                 # one handler per action (Strategy)
      base.py · registry.py
      rephrase.py · schema_selection.py · value_identification.py
      function_identification.py · sql_generation.py · sql_revision.py · termination.py
      support_plan.py · sanitizers.py · sql_repair.py · grounding.py · execution.py
    prompts/                 # prompt sections + builders (text unchanged)
    intent/                  # model.py · normalize.py · pipeline.py · render.py · detectors/*.py
    planning/                # model.py · join_graph.py · recognizers/*.py
    validation/              # validator.py · quality.py · sql_structure.py · rules/*.py
    scoring/                 # fingerprint.py · reward.py
    answer/                  # final_answer formatters + candidate preview
    complexity.py · tracing.py
  value_retrieval/
    index.py · phrases.py · candidates.py · scoring.py · fusion.py · formatting.py · retriever.py
  common/
    sql_text.py · text.py · logging.py
tests/
  unit/ · golden/ · integration/ · live/ (skipped by default)
  fixtures/ (seeded DB builder, recorded LLM responses, question/SQL corpus)
research/                    # paper reward, canonical SQL candidates, CLI HITL (not shipped)
frontend/src/
  components/ · hooks/ · api/ · utils/
```

---

## 5. Design patterns to adopt (with examples)

Each pattern below is named, explained in one line, tied to a concrete problem in this codebase, and shown with a short sketch. The sketches are illustrative; real implementations must keep the existing behaviour.

| Pattern | Plain-English meaning | Fixes | Phase |
|---|---|---|---|
| **Ports & Adapters** (Hexagonal) | Code talks to an *interface*; real and fake implementations plug in. | LLM, embeddings and DB not available or not swappable | 2 |
| **Composition Root / Dependency Injection** | Objects are built in one place and handed to whoever needs them. | Module globals, monkeypatched tests | 2 |
| **Single Source of Truth (Registry)** | One module owns a fact; everyone else reads it. | Schema knowledge in 8 places | 3 |
| **Strategy + Registry** | One small class per variant, looked up in a dict instead of `if/elif`. | 679-line `_execute_action_impl`, plan kinds, answer formats | 4 |
| **Pipeline / Chain of Responsibility** | An ordered list of small steps, each doing one thing. | 1,156-line `build_question_intent` | 4 |
| **Rule Object (Specification)** | Each validation check is a tiny object with `check() → issues`. | 7,352-line validator | 4 |
| **Context Object** | One object carries everything about the current search. | Thread-locals, module caches | 2 |
| **Facade** | A simple front door to a complex subsystem. | Routes reaching into many modules | 2 |
| **Repository** | Storage behind an interface. | In-memory search store with no TTL | 5 |
| **Value Object / TypedDict** | Named, typed fields instead of loose dicts. | `execution_result` dict contract | 5 |
| **Characterization (Golden Master) testing** | Record today's outputs and assert they never change. | Can't validate with a live LLM | 0 |
| **Record/Replay test double** | Record real LLM responses once (at the org), replay them anywhere. | No LLM outside the org network | 0 |

### 5.1 Ports & Adapters: the LLM client

**Today:** about 10 modules import `generate_chat_completion` directly, and tests replace module attributes to fake it.

```python
# app/ports/llm.py
from typing import Protocol

class LLMClient(Protocol):
    def complete(self, messages: list[dict], *, temperature: float | None = None,
                 max_tokens: int | None = None, timeout_seconds: float | None = None,
                 label: str = "") -> str: ...

# app/adapters/llm/wrench_chat.py   — wraps the EXISTING httpx code unchanged
class WrenchChatClient:
    def complete(self, messages, **kw) -> str:
        return generate_chat_completion(messages=messages, **kw)   # same function, now behind a port

# app/adapters/llm/fake.py   — for tests, no network
class FakeLLMClient:
    def __init__(self, responses: dict[str, str]):  # key: label or prompt hash
        self.responses, self.calls = responses, []
    def complete(self, messages, *, label="", **kw) -> str:
        self.calls.append((label, messages))
        return self.responses[label]
```

**Why it helps an entry-level engineer:** "Where does the LLM get called?" now has one answer, and tests read like stories instead of patching internals.

### 5.2 Strategy + Registry: the seven actions

**Today:** `_execute_action_impl` is one 679-line function with a branch per action.

```python
# app/alpha_sql/actions/base.py
class ActionHandler(Protocol):
    action: ActionType
    def run(self, state: ReasoningState, ctx: SearchContext, temperature: float) -> ReasoningState: ...

# app/alpha_sql/actions/registry.py
HANDLERS: dict[ActionType, ActionHandler] = {
    ActionType.QUESTION_REPHRASING: RephraseHandler(),
    ActionType.SQL_GENERATION: SqlGenerationHandler(),
    # ...
}

def execute_action(state, action, temperature, ctx):      # same public signature as today
    if action in state.used_actions:
        raise ValueError(...)
    return HANDLERS[action].run(deepcopy(state), ctx, temperature)
```

Each handler file is about 100–200 lines and answers one question: *"what does A5 do?"*.

### 5.3 Pipeline: building the question intent

**Today:** a 1,156-line function with early returns, where the **order of the steps matters**.

```python
# app/alpha_sql/intent/pipeline.py
DETECTORS: list[Detector] = [          # ORDER IS LOAD-BEARING — do not reorder
    detect_table_listing,              # may return FINAL (early exit)
    detect_project_expense_rows,       # may return FINAL
    detect_project_expense_vendor_bundle,
    detect_schema_wide_lookup,
    detect_topic_tables,
    detect_date_scope,
    # ... same order as today's function
]

def build_question_intent(question: str) -> QuestionIntent:
    intent = QuestionIntent(question=normalize(question))
    for detect in DETECTORS:
        if detect(question, intent) is Final:
            break
    return finalize_column_roles(intent)
```

Each detector is a small pure function with its own unit test. The golden snapshot proves the pipeline produces identical intents.

### 5.4 Rule Object: the semantic validator

```python
# app/alpha_sql/validation/rules/base.py
@dataclass
class Issue:
    severity: Literal["error", "warning"]
    message: str
    penalty: float = 0.0

class Rule(Protocol):
    name: str
    def check(self, ctx: ValidationContext) -> list[Issue]: ...

# app/alpha_sql/validation/validator.py
RULES: list[Rule] = [SelectClauseRule(), RequiredFiltersRule(), ForeignKeyJoinRule(), ...]  # same order

def validate_sql_semantics(sql, question, identified_values, identified_functions=None):
    ctx = ValidationContext.build(sql, question, identified_values)   # parse ONCE, intent ONCE
    issues = [i for rule in RULES for i in rule.check(ctx)]
    return to_result(issues)                                          # same scoring as today
```

Side benefit: `ValidationContext` computes `build_question_intent` **once** instead of about 25 times per validation. That is a large speed-up with identical results.

### 5.5 Single Source of Truth: EPC domain knowledge

```python
# app/domain/catalog.py   — values copied VERBATIM from today's modules
TABLES = ("projects", "vendors", ...)
COLUMN_OWNER = {"approved_budget": "projects", "vendor_name": "vendors", ...}   # from question_intent
JOIN_EDGES = (JoinEdge("projects", "project_id", "purchase_orders", "project_id"), ...)  # from query_planner

# app/domain/vocabulary.py
TABLE_PHRASE_ALIASES = {...}      # from retriever
COLUMN_LABELS = {...}             # from final_answer
COLUMN_ALIASES = {...}            # from semantic_validator
```

Add a **contract test** that loads `schema.sql` into SQLite and asserts that every table and column named in `domain/` exists, and that every `JOIN_EDGES` entry is a real foreign key. When the intern ports to the real schema, this test lists exactly what to update.

### 5.6 Context Object: one search, one context

```python
@dataclass
class SearchContext:
    llm: LLMClient
    embedder: Embedder
    db: Database
    deadline: float | None
    rng: random.Random
    tracer: Tracer
    action_cache: dict = field(default_factory=dict)   # replaces _INTERMEDIATE_ACTION_RESPONSE_CACHE
    reward_cache: dict = field(default_factory=dict)   # replaces _REWARD_CACHE
```

This replaces the module-level caches, the thread-local deadline, and the "clear the caches at the start of each search" calls. A new search gets a fresh context, so nothing leaks between searches by construction.

---

## 6. The phased plan

**Phases are ordered by risk.** Phase 0 builds the safety net that makes every later phase verifiable without an LLM. Never start a later phase before Phase 0's gate is green.

### Phase 0 — Safety net (do this first)

| Step | What | Detail |
|---|---|---|
| 0.1 | **Adopt pytest** | Add `pytest` as a dev dependency. Create `tests/` with `conftest.py`. Markers: `unit`, `golden`, `integration`, `live_llm`, `needs_embeddings`. Skip `live_llm` and `needs_embeddings` by default. |
| 0.2 | **Test database fixture** | A session fixture builds a temporary SQLite DB from `schema.sql` plus `seed_database.py`. Never touch `data/epc_database.db`. |
| 0.3 | **Fake LLM with record/replay** | `FakeLLMClient(mode="replay")` returns responses keyed by request label plus a prompt hash. `mode="record"` wraps the real client; **the intern can run this at the organisation, where the LLM exists**, save responses to `tests/fixtures/llm/*.json`, and replay them anywhere. Until recordings exist, use hand-written scripted responses (several existing scripts already do this). |
| 0.4 | **Deterministic embedder** | `HashingEmbedder`: token-hash vectors, normalised. Used only in tests. Production keeps MiniLM. |
| 0.5 | **Golden snapshots** (the core of this phase) | Build a corpus: every question and SQL string literal in `scripts/test_*.py`, plus the UI examples. Snapshot, as JSON: <br>• `build_question_intent(q).to_prompt()` and key fields <br>• `build_query_plan(q).to_prompt()` and hard constraints <br>• `sanitize_a3_output` / `sanitize_a4_output` for fixed inputs <br>• **every action prompt** (A1–A6) for fixed states, with retrieval stubbed <br>• deterministic SQL (bypasses, aggregate repair, wildcard forcing) <br>• `validate_sql_semantics` result (valid, errors, warnings, score) for each (question, SQL) pair <br>• fingerprints, `normalize_sql`, terminal and provisional rewards for synthetic node sets <br>• `generate_final_answer` / `generate_candidate_preview` over sample result sets <br>• response-parser outputs, intent-router decisions, general-chat instant replies |
| 0.6 | **End-to-end replay test** | Run `run_mcts_search` with `FakeLLMClient`, `MCTS_PARALLEL_WORKERS=1`, a fixed `random_seed` **and** `random.seed()` (selection uses the global `random`). Snapshot the ranked candidates, rewards and paths. Do the same for `/alpha-sql/search` and `/alpha-sql/select` via FastAPI's `TestClient`. |
| 0.7 | **Triage the 72 scripts** | Port the 44 passing scripts into pytest. Move the 28 failing ones to `scripts/legacy/` with a one-line reason each (stale import, wrong path, needs LLM, needs model, pre-existing assertion). Replace the 4 **source-text** tests (`ast.parse` / `read_text` on app code) with behavioural tests; they would break on any file move. |
| 0.8 | **One command** | `make check` runs ruff (lint only, no reformat yet) plus `pytest -m "not live_llm and not needs_embeddings"`. |

**Gate:** the golden suite passes three times in a row with different `PYTHONHASHSEED` values. That proves the snapshots are deterministic. Where Python's set ordering leaks into output (e.g. "Used actions"), sort it in the *snapshot*, not in production code.

### Phase 1 — Hygiene (low risk, high readability gain)

| Step | What | Watch out for |
|---|---|---|
| 1.1 | **Sanitisation:** replace the hard-coded org endpoint in `client.py` with a placeholder. Add `.env.example`. Make a missing `WRENCH_CHAT_URL` log a clear warning. | Do this first. |
| 1.2 | **Delete the 51 `[AlphaSQL patch]` banners.** | None; they're informational. |
| 1.3 | **`print` → `logging`.** One `logger = logging.getLogger(__name__)` per module. Configure the format once in `main.py`. Keep message text and prefixes (`[AlphaSQL performance]` …) so log greps still work. | Some scripts read stdout; update them in the same PR. |
| 1.4 | **Remove import-time side effects.** `action_trace` creates folders on first write, not on import. The httpx client is created lazily. | Startup warm-up stays in `lifespan`; that is correct use. |
| 1.5 | **One `Settings` object** (`pydantic-settings`, since pydantic is already a dependency). Same env var names and defaults. Delete the unused `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `MCTS_ROLLOUTS`, `MCTS_REWARD_SAMPLES` and `MCTS_EXPLORATION_CONSTANT`. Mark the overridden ones (`MCTS_EXPANSION_TEMPERATURE` / `MCTS_SIMULATION_TEMPERATURE`) as deprecated with a log warning. | A settings test asserts every env var name is still honoured. |
| 1.6 | **Rename look-alike helpers by purpose.** E.g. `normalize_text` in the retriever, validator and expansion becomes `normalize_value_text`, `normalize_sql_fragment`, `normalize_state_output`. Only *merge* two helpers if a golden test proves they are byte-identical on the corpus. Move the shared SQL helpers to `common/sql_text.py`. | The two `remove_sql_comments` now behave the same after the bug fix, so they can be merged. |
| 1.7 | **Move script-only code to `research/`:** `calculate_paper_reward` and friends, `build_canonical_sql_candidates`, `choose_rollout_count`, `human_selection.py`, and the controller fallback builders. Keep their tests, but under `research/`. | Confirm with grep that `app/` never imports them. |
| 1.8 | **Packaging:** convert `requirements.txt` to UTF-8. Move to `pyproject.toml` with uv (matches the other team repos). Pin `datasketch`, `rapidfuzz` and `sentence-transformers`. Separate dev dependencies. Require Python ≥ 3.12. | — |
| 1.9 | **Formatting:** run `ruff format` once, in its own PR with no other changes. | Reviewers can then skip that PR. |

**Gate:** golden and replay suites are unchanged; the app starts, and `/health` and `/docs` load.

### Phase 2 — Boundaries: ports, adapters and a context object

| Step | What |
|---|---|
| 2.1 | **`LLMClient` port** plus the `WrenchChatClient` adapter (wraps the existing code) and `FakeLLMClient`. Split `client.py` into transport and `response_shapes.py` (the 150-line response-extraction logic). Keep the deadline semantics. |
| 2.2 | **`Embedder` port** plus the `SentenceTransformerEmbedder` and `HashingEmbedder` adapters. The retriever receives an embedder instead of calling `get_embedding_model()`. |
| 2.3 | **`Database` port** (`SqliteDatabase`) with `execute_read_only`, `schema()` and `foreign_keys()`. Cache the schema read per process (today it opens 1 + 2N connections per call, many times per validation). The cached result is identical. |
| 2.4 | **`SearchContext`** (§5.6). Introduce it first as a holder of the *existing* caches and deadline, passed down explicitly. Then remove the module globals one at a time. Keep `clear_*_cache()` functions as no-ops until callers are gone. |
| 2.5 | **Composition root** `container.py`: build the adapters once from `Settings` and expose them via FastAPI `Depends`. |
| 2.6 | **Facades:** `ChatService` (from `api/chat.py`: resolver + router + general chat) and `AlphaSqlService` (search + select + lock + store). Routes become about 10 lines each. |
| 2.7 | **Migrate the monkeypatching tests** to inject fakes through the context or container. This must happen **before** Phase 4 moves functions; otherwise patching `controller.run_single_rollout` silently patches nothing. |

**Gate:** golden and replay suites are unchanged, and the API tests pass using `FakeLLMClient`.

### Phase 3 — Domain isolation (the biggest win for porting)

| Step | What |
|---|---|
| 3.1 | Create `domain/catalog.py`: tables, columns, column owners (from `_DIRECT_COLUMN_OWNER_TABLES`), join edges (from the planner's 9 `JoinEdge`s), entity-name columns (from the retriever). |
| 3.2 | Create `domain/vocabulary.py`: projection aliases, table phrase aliases and schema synonyms (retriever), `COLUMN_ALIASES` (validator), `COLUMN_LABELS` (final answer). |
| 3.3 | Create `domain/business_rules.py`: status literals (`'Active'`, `'Delayed'`, …) and metric definitions (budget-utilisation % = expenses / approved_budget × 100). |
| 3.4 | **Contract test:** everything in `domain/` must exist in `schema.sql`, and the join edges must equal the live foreign keys. |
| 3.5 | Replace each hard-coded literal with a reference to `domain/`, one module per PR. The values don't change, so the golden suite proves it. |
| 3.6 | Write `docs/PORTING_TO_A_NEW_SCHEMA.md`: edit `schema.sql` → run the contract test → update `domain/` until it passes → re-record golden snapshots *intentionally* → record LLM responses at the organisation. |

> Prompt **text** that mentions EPC tables (e.g. examples inside `prompts.py` and the A5 SQL rules) stays as literal text in Phase 3. Generating prompt text from `domain/` would change the prompt bytes if done carelessly. Do it only with a golden test proving byte-equality, or leave it as a documented porting step.

**Gate:** golden and replay suites are unchanged, and the contract test is green.

### Phase 4 — Decompose the god modules

Apply each split as **pure moves first, improvements second**. Leave a temporary re-export shim at the old import path (`from app.alpha_sql.actions.sql_generation import *`) so `research/` and remaining scripts keep working; delete the shims at the end of the phase.

| Module (lines) | Split into | Pattern |
|---|---|---|
| `action_executor.py` (4,841) | `actions/` handlers A1–A7, plus `support_plan.py`, `sanitizers.py`, `sql_repair.py`, `grounding.py`, `execution.py`, `prompts/` builders | Strategy + Registry (§5.2) |
| `question_intent.py` (4,152) | `intent/model.py`, `normalize.py`, `detectors/*.py` (≈15 detectors in today's order), `pipeline.py`, `render.py` (`to_prompt`) | Pipeline (§5.3) |
| `semantic_validator.py` (7,352) | `validation/sql_structure.py` (CTE/alias/projection parsing), `rules/*.py` grouped (projection, filters, joins, aggregation, scope, temporal, contract), `quality.py` (penalty table), `validator.py` | Rule Object (§5.4) |
| `controller.py` (3,145) | `search/engine.py`, `rounds.py`, `tree_merge.py`, `early_stop.py`, `recovery.py`, `ranking.py`; fingerprints shared with reward in `scoring/fingerprint.py` | Small focused modules |
| `query_planner.py` (2,178) | `planning/model.py`, `join_graph.py`, `recognizers/*.py` (one per plan kind, same order) | Strategy + Registry |
| `final_answer.py` (1,430) | `answer/formatters.py` (empty / single / multi / scoped), `labels.py`, `preview.py` | Strategy |
| `retriever.py` (1,701) | `phrases.py`, `candidates.py`, `scoring.py`, `fusion.py`, `formatting.py`, plus a thin `retriever.py` | Pipeline |
| `client.py` (691) | transport, `response_shapes.py`, deadline handling | Adapter |

**Targets:** no function over ~80 lines, no module over ~800 lines, one docstring per module saying *what it is for and who calls it*.

**Gate:** after **each** module split, the golden and replay suites are unchanged and no new import cycles appear (e.g. checked with `import-linter`).

### Phase 5 — Types and API polish

| Step | What | Behaviour change? |
|---|---|---|
| 5.1 | `TypedDict` for `ExecutionResult`, `CandidatePayload`, retrieval rows. This documents every key, including `semantic_*`, `value_grounding_*` and `hitl_fallback_*`. | None at runtime |
| 5.2 | `mypy` on the new packages (`domain/`, `ports/`, `adapters/`, `actions/`), tightened over time | None |
| 5.3 | A `SearchStore` protocol plus `InMemorySearchStore` (same behaviour). Optional TTL behind a setting, **off by default**. | None by default |
| 5.4 | Optional: map timeouts and "search already running" to 504 / 409 instead of 400. | **Yes**, visible to clients. The frontend only shows `detail`, so it is low risk, but get sign-off first. |

### Phase 6 — Frontend

| Step | What |
|---|---|
| 6.1 | Split `App.jsx` (1,440 lines): `components/` (ChatSidebar, MessageList, MessageCard, CandidateCard, ResultTable, StatusPanel, WorkflowSteps), `hooks/` (`useChats`, `useBackendHealth`, `useAlphaSqlSearch`), `utils/format.js`. These are pure moves. |
| 6.2 | Add Vitest plus React Testing Library. Use Mock Service Worker to fake `/chat`, `/alpha-sql/search` and `/alpha-sql/select`, so the full UI flow is testable with no backend or LLM. |
| 6.3 | Optional: TypeScript types generated from the FastAPI OpenAPI schema, so the frontend and backend contracts can't drift. |

**Gate:** `npm run build` and `npm run lint` pass; MSW-driven UI tests cover ask → candidates → approve, and ask → reject.

### Phase 7 — Documentation and onboarding

- A module README at the top of each package (5–10 lines: purpose, entry point, who calls it).
- Architecture Decision Records (`docs/adr/`) for: ports & adapters, the golden-test policy, the domain catalog, and why the fail-open HITL exists.
- How-to guides:
  - "Add a validation rule"
  - "Add a detector to the intent pipeline"
  - "Add a new action"
  - "Port to a new schema"
- Update [PROCESS_FLOW.md](PROCESS_FLOW.md) file references after Phase 4.

---

## 7. Pull-request sequence and verification gates

Each PR should be small (ideally < 400 changed lines, excluding pure moves) and must pass `make check`. **Golden snapshot files may only change in a PR whose title says so**, with a reviewer confirming that the change is intended.

| # | PR | Phase | Golden may change? |
|---|---|---|---|
| 1 | Remove org endpoint from defaults, add `.env.example` | 1 | No |
| 2 | pytest scaffolding, DB fixture, markers, `make check` | 0 | — |
| 3 | FakeLLMClient (scripted + record/replay), HashingEmbedder | 0 | — |
| 4 | Golden corpus + snapshots (intent, plan, prompts, validator, SQL, scoring, answers) | 0 | Created |
| 5 | End-to-end replay + API tests | 0 | Created |
| 6 | Triage scripts → `tests/` + `scripts/legacy/`; replace source-text tests | 0 | No |
| 7 | Remove banners; `print` → `logging` | 1 | No |
| 8 | `Settings` object; remove unused config | 1 | No |
| 9 | Import-side-effect removal; rename look-alike helpers | 1 | No |
| 10 | Move script-only code to `research/` | 1 | No |
| 11 | `pyproject.toml` + uv + pins | 1 | No |
| 12 | `ruff format` (formatting only) | 1 | No |
| 13–16 | LLM port · Embedder port · Database port · SearchContext | 2 | No |
| 17 | Composition root + facades + migrate monkeypatch tests | 2 | No |
| 18–21 | `domain/` catalog, vocabulary and rules + contract test, one consumer module per PR | 3 | No |
| 22–29 | One god-module split per PR (§6 Phase 4 table) | 4 | No |
| 30 | Remove re-export shims | 4 | No |
| 31–33 | TypedDicts · mypy · SearchStore | 5 | No |
| 34–35 | Frontend split · frontend tests | 6 | — |
| 36 | Docs, ADRs, how-tos | 7 | — |

---

## 8. What must NOT be refactored yet

These change *behaviour*. Each needs a product decision **and** a live evaluation (LLM plus real data, or replayed recordings from the organisation). Leave them as-is, add an ADR describing the current behaviour, and track them as separate work.

| Item (from PROCESS_FLOW §15) | Why it must wait |
|---|---|
| SIMPLE/COMPLEX classification doesn't affect the rollout budget | Wiring it in changes latency *and* answer quality; needs evaluation |
| MCTS temperatures / `max_tokens` not sent unless `WRENCH_CHAT_SEND_OPTIONAL_PARAMS=true` | Depends on what the real endpoint supports |
| Fail-open ranking also runs when recovery converged | Changes which candidates humans see |
| Early-stop ratio counts invalid rollouts (recovery doesn't) | Changes when a search stops |
| Two different SQL normalisers (reward vs controller) | Merging them changes grouping and ranking |
| Expansion counters lost across parallel rounds; selection/expansion "needs samples" mismatch | Changes which branches are explored and how many LLM calls are made |
| Paper reward (`calculate_paper_reward`) unused | Turning it on adds about 5 LLM calls per candidate |
| Any prompt wording change, including the duplicated "QUESTION DECOMPOSITION" in A2 | Prompts are frozen contracts (§2.2) |
| Replacing the hand-written SQL inspection with a parser library (e.g. `sqlglot`) | Attractive long-term, but it changes validator outcomes on edge cases; do it behind the golden suite as a separate project |
| `REPLACE`/`ANALYZE` keyword over-blocking; `;` inside string literals | A safety boundary; change only with a security review |
| Retrieval index sampling (first 500 values per column) | Depends on real data volumes |

---

## 9. Risks and how to handle them

| Risk | Likelihood | Impact | Handling |
|---|---|---|---|
| **Rule order is load-bearing** (intent detectors, plan recognisers, validator rules, A6 ladder) | High | Silent semantic changes | Keep lists in today's order with a `# ORDER IS LOAD-BEARING` comment; golden tests catch reordering. |
| **Monkeypatch-based tests stop testing anything after a move** | High | False confidence | Phase 2.7 migrates them to injection *before* Phase 4. |
| **Nondeterminism** (set ordering, SystemRandom seeds, thread scheduling) makes snapshots flaky | Medium | Noisy gates | Single worker plus fixed seeds in tests; sort sets inside snapshots; run the gate under 3 hash seeds. |
| **Golden snapshots get "updated to make CI green"** | Medium | Behaviour drift slips in | Snapshot changes only in explicitly titled PRs with reviewer sign-off. |
| **Global caches removed while still read somewhere** | Medium | Stale or missing data | SearchContext first wraps the existing caches; remove globals one by one with grep proof. |
| **The real organisation schema differs more than expected** | Medium | Porting effort | The domain catalog plus contract test makes the gap visible and finite. |
| **Snapshot corpus too narrow** | Medium | Untested branches change | Seed the corpus from all 72 scripts and the PROCESS_FLOW examples; add a coverage report and grow the corpus where coverage is low. |
| **Scope creep into "fixing" behaviour** | High (it's tempting) | Unverifiable changes | Any behaviour fix goes to §8's backlog, not into a refactor PR. |

---

## 10. Coding standards for the team

Short, enforceable rules, aimed at entry-level engineers:

1. **One module, one job.** If a file's purpose needs "and" to describe it, split it.
2. **Functions ≤ ~50 lines** where possible; ≤ 80 as a hard review flag.
3. **No `print`.** Use `logger.info/debug/warning`.
4. **No side effects on import.** Importing a module must never create files, open connections or load models.
5. **No environment variable reads outside `settings.py`.**
6. **No table or column string literals outside `domain/`** (and frozen prompt text).
7. **Talk to the outside world only through `ports/`:** LLM, embeddings, database.
8. **Type hints on every public function.** Use `TypedDict`/dataclasses instead of loose dicts.
9. **Docstrings say *why*, not just *what*.** The existing code is good at this; keep it.
10. **Every behaviour has a test.** Every refactor keeps the golden suite byte-identical.
11. **Name things by purpose:** `normalize_value_text`, not a third `normalize_text`.
12. **Order-sensitive lists get a comment** saying so, and a test that would catch reordering.

---

## 11. Effort estimate

These are rough figures for one entry-level engineer with regular review, assuming no LLM access. The golden-test investment in Phase 0 is what makes the later phases fast and safe.

| Phase | Effort |
|---|---|
| 0 — Safety net | 5–8 days |
| 1 — Hygiene | 3–5 days |
| 2 — Boundaries | 5–7 days |
| 3 — Domain isolation | 4–6 days |
| 4 — Decompose god modules | 10–15 days |
| 5 — Types and API | 3–5 days |
| 6 — Frontend | 3–5 days |
| 7 — Docs | 2–3 days |
| **Total** | **~7–10 weeks** |

**If time is short, do Phases 0, 1 and 3 first.** That buys a trustworthy test suite, readable logs, a single config, and one place to change when porting to the real schema, which is most of the onboarding value for about 40% of the effort.

---

## 12. Glossary for new engineers

| Term | Meaning here |
|---|---|
| **Alpha-SQL** | The research approach this project follows: search over many LLM reasoning paths to find the right SQL. |
| **MCTS** | Monte Carlo Tree Search: try paths, score them, and explore the promising ones more. |
| **Rollout** | One full path through the tree, from the root to a finished SQL candidate. |
| **UCT** | The formula that balances "pick the best so far" against "try something less explored". |
| **Action A1–A7** | The reasoning steps: rephrase, select schema, find values, find functions, write SQL, revise SQL, stop. |
| **Grounding** | Making sure SQL uses values that really exist in the database (e.g. the exact vendor name). |
| **Semantic validation** | Checking that SQL answers the *question asked*, not just that it runs. |
| **HITL** | Human-in-the-loop: a person approves the SQL before an answer is given. |
| **Golden / characterization test** | A test that records today's output and fails if it ever changes. |
| **Port / Adapter** | An interface (port) and a concrete implementation of it (adapter), e.g. real vs fake LLM. |
| **Composition root** | The one place where all the real objects are created and connected. |
| **Load-bearing order** | A list whose order changes the result, so it must not be reordered casually. |

---

## Plan adjustments log

Record every deviation from this plan here: date, what changed, why, and who approved it. Keep entries free of sensitive details (no real table names, data, endpoints or credentials). See [CLAUDE.md](../CLAUDE.md).

| Date | Phase / step | Adjustment | Reason | Approved by |
|---|---|---|---|---|
| 2026-10-03 | Baseline | This machine has no `.env` / LLM endpoint configured, so constraint C2 (no LLM) still applies. Recording real LLM responses (step 0.3 record mode) is deferred; the gate uses scripted fakes. | Environment as found | Pending lead |
| 2026-10-03 | Baseline | The MiniLM embedding model is cached locally, so `needs_embeddings` tests can run with `--run-embeddings`. The regression gate still uses `HashingEmbedder`. | Environment as found | n/a (plan already allows) |
| 2026-10-03 | Baseline / 1.8 | Python 3.12 venv built with pip from a UTF-8 copy of `requirements.txt` (uv not installed). Dev tools pinned in `requirements-dev.txt` until step 1.8 moves them into `pyproject.toml`. | uv unavailable on this machine | n/a |
| 2026-10-03 | Baseline | Legacy scripts: 45 pass / 27 fail (plan: 44 / 28). 5 scripts assert on source text (plan: 4); `test_failopen_hitl_v19` is the extra one. | Measured | n/a |
| 2026-10-03 | 1.1 | Done before Phase 0, as plan §7 orders (PR #1). Default `WRENCH_CHAT_URL` is now an unroutable placeholder and a warning is logged when unset. Note: the old URL remains in git history and on the remote; purging it needs a history rewrite. | Sanitisation | Pending lead (history purge) |
| 2026-10-03 | 0.3 | Until the LLM port exists (Phase 2), the fake LLM is installed by replacing every module-level reference to `generate_chat_completion` in loaded `app` modules (conftest imports all `app` modules first). | No port yet | n/a |
| 2026-10-03 | 0.8 | `make` is not available on Windows. `python -m scripts.check [--gate]` is the primary entry point; `Makefile` targets `check`/`gate` wrap it. Ruff rule set pinned in `ruff.toml` to `F` + `E9` (a user-level ruff config enables many more rules), with one temporary ignore for an unused import in `semantic_validator.py` (Phase 1 cleanup). Legacy `scripts/` is excluded from lint. | Platform / avoid code changes in Phase 0 | n/a |
| 2026-10-03 | 1.2–1.6 | Commits grouped as 1.2+1.3 (plan PR 7) and 1.4+1.5+1.6 (these steps edit the same files) instead of PRs 7/8/9. | Overlapping edits in `client.py`, `controller.py`, `action_trace.py` | n/a |
| 2026-10-03 | 1.3 | Logging setup lives in `app/common/logging_config.py` (not `common/logging.py`, to avoid a module named like the stdlib). Output stays on stdout with a message-only format, so log text is unchanged. | Readability; identical output | n/a |
| 2026-10-03 | 1.4 | Trace files are no longer created when tracing is disabled (previously empty files were created at import). | Consequence of lazy creation; diagnostic files only | n/a |
| 2026-10-03 | 1.5 | Used a plain `Settings` class with properties instead of `pydantic-settings`: modules parse values differently (two boolean rules, positive-int checks) and at different times (import vs per request); pydantic parsing would change edge-case behaviour. `app/config.py` kept as a thin module of import-time values (no file deleted). The unused `MCTS_EXPANSION_SAMPLES` constant was also removed. `.env` is now always loaded before `action_trace` reads its settings, whatever the import order. | Frozen contract: parsing and read timing | n/a |
| 2026-10-03 | 1.6 | `quote_identifier` pair not merged: one version calls `str()` on its input, so a merge would change behaviour for non-string input, which the golden suite cannot prove. | Plan rule: merge only when proven identical | n/a |
| 2026-10-03 | 1.7 | Also moved helpers used only by the moved code (`combine_paper_and_semantic_reward`, `get_root_node`, `execution_payload_matches`, `split_top_level_select_items`, `simple_column_name`, `strip_final_semicolon`). Tests for research code stay in `tests/` (importing from `research/`) so the gate keeps covering them. | Call-graph analysis | n/a |
| 2026-10-03 | 1.8 | `[tool.uv] constraint-dependencies` pins transitive packages to the original `requirements.txt` versions, so the locked environment equals the one the golden suite was recorded with. `pandas`/`Faker` kept although unused (backlog). | No environment drift during refactor | n/a |
| 2026-10-04 | 1.1 | The old endpoint URL was purged from every branch (`main`, `refactoring_plan`, `update-alpha-sql-2026-10-03`, this branch) with git-filter-repo and force-pushed. GitHub may still serve old commits through PR refs and caches until GitHub Support removes them; treat the URL as already exposed. | Sanitisation | Lead, 2026-10-04 |
| 2026-10-04 | 2.1 | The HTTP transport stays in `app/llm/client.py` behind `WrenchChatClient` (its full split is step 4.8); only response-shape parsing moved (`adapters/llm/response_shapes.py`). Errors moved to `app/llm/errors.py` (same classes, re-exported). `FakeLLMClient` now lives in `app/adapters/llm/fake.py`. | Keep 2.1 small; Phase 4 owns module splits | n/a |
| 2026-10-04 | 2.3 | Only the full schema read is cached. `get_table_columns()` stays a direct `PRAGMA` because SQLite matches table names case-insensitively there and a dict cache would not. The cache returns a deep copy per call. | Identical results | n/a |
| 2026-10-04 | 2.4 | The search deadline stays thread-local in the HTTP client (general chat can run alongside a search and must not inherit its deadline); `SearchContext` keeps a copy for reference. One process-wide current context is used because only one search runs at a time. `_REWARD_SAMPLE_DETAILS` was also moved in. The pending-search store is not per-search state (step 5.3). | Frozen behaviour; concurrency | n/a |
| 2026-10-04 | 2.5 | Deep code obtains adapters with `get_llm()` / `get_embedder()` / `get_database()` from the container rather than receiving them as parameters: threading a context through the 4–7k-line modules belongs with the Phase 4 splits. | Scope | n/a |
| 2026-10-04 | 2.6 | `app/services/alpha_sql_service.py` still builds the API's pydantic response models (existing coupling); revisit with the Phase 5 TypedDicts. No re-export shims were left at the old `app/api/...` paths, so stale patches fail loudly. | Avoid silent no-op patches | n/a |
| 2026-10-04 | 2.7 | Tests that patch *internal* functions (no port exists) were not migrated; they are listed in the tracker's Phase 4 checklist. | No seam to inject | n/a |
| 2026-10-04 | 3.5 | **Scope change, pending lead approval.** Phase 3 moved every module-level table of schema knowledge (24 constants, ~900 lines) into `app/domain` and added the contract test. Table/column names written inline inside function logic (~550 exact-name literals, mostly in `question_intent.py`, `query_planner.py`, `semantic_validator.py`) were NOT replaced: they sit inside order-sensitive detector/validator rules, and replacing them now is cosmetic churn with risk. Proposal: replace them as part of each Phase 4 split (one detector/rule file at a time, golden-verified). The inventory is in `docs/PORTING_TO_A_NEW_SCHEMA.md`. | Risk vs. value; Phase 4 rewrites these functions anyway | Pending lead |
| 2026-10-04 | 3.1–3.5 | Constants moved as one commit (not one PR per consumer module), because they share the new domain files; consumers import under their old local names. `DERIVED_OUTPUT_NAMES` was added so the contract test can tell computed outputs from schema columns. | Mechanical move; reviewable as one diff | n/a |
| 2026-10-04 | 3.5 | Deferral of the inline literals to Phase 4: the lead replied "run phase 4" to the proposal; recorded as accepted. | — | Lead (implicit), 2026-10-04 |
| 2026-10-04 | 4 | Phase 4 runs in two passes. Pass 1: pure-move module splits (code moved unchanged, old module path kept as a facade, monkeypatch targets retargeted), done in parallel by one subagent per module group in separate git worktrees. Pass 2: decompose the giant functions (Pipeline / Strategy / Rule Object) and point inline names at `app/domain`, one function at a time. `action_executor.py` splits into `app/alpha_sql/action_handlers/` instead of `actions/`, because `app/alpha_sql/actions.py` already exists. | Plan §6 "pure moves first, improvements second"; name clash | n/a |
| 2026-10-04 | 4.1–4.9 | Pass 1 merged by cherry-picking each subagent's commit; the facades were removed in one commit (4.9) after all splits landed, with an AST-driven import rewrite. Logger names now follow the new modules (e.g. `app.alpha_sql.search.engine`); output is unchanged because the format prints only the message. Retriever: candidate gathering that reads the module-level value index and the prompt formatter stayed in `retriever.py` (moving them would need the index passed as a parameter, Pass 2). One existing test patch (`detect_referenced_tables` in a v15 filter-predicate test) was found to be ineffective before the split: the code returns before calling it (test debt, not fixed). | Pure moves; cycle avoidance | n/a |
| 2026-10-04 | 4.10–4.11 | Inline literal replacement is tracked as its own step (4.11), after the decompositions, so each change is reviewable on its own. `pytest-cov` added to dev deps to measure which branches each decomposition is covered by. | Reviewability; plan §9 corpus-coverage risk | n/a |
| 2026-10-04 | 4.10 | Wave 1 decomposed `build_question_intent` (37 ordered steps), `_execute_action_impl` (handler per action + registry), `build_query_plan` (ordered builder registry), `QuestionIntent.to_prompt` (`intent/render.py`, 33 sections), `run_mcts_search` (4 phases), `validate_sql_semantics` and `calculate_semantic_quality` (ordered rule lists). Besides the golden suite, several were checked old-vs-new by differential scripts (intent: 46,988 questions; planner: 1,415; render: 200,000 random intents), and the paths no test reached are pinned by `tests/unit/test_pass2_uncovered_branches.py`, which passes on both the pre- and post-decomposition code. One deliberate difference: an invalid (plain-string) action now raises `KeyError` at the registry lookup, before the LLM call, instead of after it; all callers pass `ActionType`. Handler modules log under the old logger name `app.alpha_sql.action_handlers.executor`. | Plan §5.2–5.4; risk §9 | n/a |
