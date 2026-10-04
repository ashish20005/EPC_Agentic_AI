# Refactoring Tracker

Progress against [REFACTORING_PLAN.md](REFACTORING_PLAN.md). Update this file at the end of every session.

**How to run a phase:** open a session and say *"Continue the refactoring: run Phase N from docs/REFACTORING_TRACKER.md"*. One phase per session (CLAUDE.md rule 6). A phase only starts when the previous phase's gate is ✅ and the lead has signed it off.

**Status legend:** ⬜ not started · 🟡 in progress · ✅ done · ⏸ blocked / needs decision · ⏭ skipped (see Plan adjustments log)

---

## Phase overview

| Phase | Name | Status | Gate | Lead sign-off |
|---|---|---|---|---|
| — | Baseline (CLAUDE.md "First session") | ✅ | Baseline recorded below | |
| 0 | Safety net | ✅ | Golden suite passes 3× under different `PYTHONHASHSEED` | 2026-10-03 ("run phase 1") |
| 1 | Hygiene | ✅ | Golden + replay unchanged; app starts; `/health`, `/docs` load | 2026-10-04 ("run phase 2") |
| 2 | Boundaries: ports, adapters, context | ✅ | Golden + replay unchanged; API tests pass with `FakeLLMClient` | 2026-10-04 ("run phase 3") |
| 3 | Domain isolation | ✅ (module-level data; inline literals deferred to Phase 4 — see 3.5a) | Golden + replay unchanged; contract test green | 2026-10-04 ("run phase 4") |
| 4 | Decompose god modules | 🟡 Pass 1 ✅ (module splits); Pass 2 (function decomposition) in progress | After **each** split: golden + replay unchanged, no new import cycles | |
| 5 | Types and API polish | ⬜ | Golden + replay unchanged; mypy clean on new packages | |
| 6 | Frontend | ⬜ | `npm run build` + `npm run lint`; MSW UI tests (approve + reject flows) | |
| 7 | Documentation and onboarding | ⬜ | Docs reviewed | |

---

## Step checklist

### Baseline

| Step | What | Status | Notes |
|---|---|---|---|
| B.1 | Python 3.12 venv + deps | ✅ | `.venv` (pip; uv not installed). `requirements-dev.txt` for pytest/ruff |
| B.2 | Stand-in DB created and seeded | ✅ | |
| B.3 | Run every `scripts/test_*.py`, record pass/fail | ✅ | 45 pass / 27 fail, see *Baseline results* |
| B.4 | Record differences from plan assumptions in the adjustments log | ✅ | |

### Phase 0 — Safety net

| Step | PR | What | Status | Notes |
|---|---|---|---|---|
| 0.1 | 2 | pytest, `tests/conftest.py`, markers (`unit`, `golden`, `integration`, `live_llm`, `needs_embeddings`) | ✅ | `pytest.ini`, `tests/conftest.py`; live/embedding tests opt-in via `--run-live-llm` / `--run-embeddings` |
| 0.2 | 2 | Session fixture: temp SQLite DB from `schema.sql` + seed | ✅ | Session temp DB; `.env` and app env vars ignored in tests; caches cleared per test |
| 0.3 | 3 | `FakeLLMClient` (scripted + record/replay) | ✅ | `tests/fakes/fake_llm.py` (scripted/replay/record). No recordings yet (no endpoint on this machine) |
| 0.4 | 3 | `HashingEmbedder` (tests only) | ✅ | `tests/fakes/hashing_embedder.py` |
| 0.5 | 4 | Golden corpus + snapshots (intent, plan, sanitizers, prompts, deterministic SQL, validator, scoring, answers, parser, router) | ✅ | 104 snapshots (7.8 MB): intent, planning, validation, action prompts (byte-for-byte), action SQL, scoring, answers, services. Corpus: `tests/fixtures/corpus.json` (114 questions, 137 SQL) |
| 0.6 | 5 | End-to-end replay of `run_mcts_search` + API tests via `TestClient` | ✅ | 5 replayed searches (`e2e__*`) + 9 API snapshots incl. OpenAPI schema |
| 0.7 | 6 | Triage the 72 scripts → `tests/` or `scripts/legacy/`; replace source-text tests | ✅ | 45 scripts ported to `tests/unit/legacy`, `tests/integration/legacy`; 27 moved to `scripts/legacy/` (README); 5 source-text scripts replaced by `tests/unit/test_replaced_source_text_checks.py`. Originals of ported scripts kept pending approval |
| 0.8 | 2 | `make check` (or a cross-platform equivalent) = ruff lint + offline pytest | ✅ | `python -m scripts.check [--gate]`; `Makefile` wraps it; `ruff.toml` |
| 0.G | — | **Gate:** golden suite green 3× with different `PYTHONHASHSEED` | ✅ | 2026-10-03: lint clean; 311 passed / 8 skipped / 4 xfailed under default, 1, 2, 3 |

### Phase 1 — Hygiene

| Step | PR | What | Status | Notes |
|---|---|---|---|---|
| 1.1 | 1 | Remove org endpoint from `client.py`, add `.env.example`, warn if `WRENCH_CHAT_URL` unset | ✅ | Done 2026-10-03, before Phase 0 as plan §7 PR #1 orders |
| 1.2 | 7 | Delete the `[AlphaSQL patch]` banners | ✅ | 51 banners removed (incl. `[Conversation patch]`). Commit `65c8610` |
| 1.3 | 7 | `print` → `logging` (keep message text and prefixes) | ✅ | 68 `print` → `logger.info/warning`, same text; `app/common/logging_config.py` configured from `main.py` (stdout, message-only). Commit `65c8610` |
| 1.4 | 9 | Remove import-time side effects (`action_trace` dirs, httpx client lazy) | ✅ | Trace dir/files created on first write; httpx client created on first use. Commit `3cc6c06` |
| 1.5 | 8 | One `Settings` object; drop unused config; deprecate overridden vars | ✅ | `app/settings.py` is the only env reader; `tests/unit/test_settings.py` freezes names/defaults/parsing; 6 unused vars removed; deprecated temps warn. Commit `3cc6c06` |
| 1.6 | 9 | Rename look-alike helpers by purpose; shared SQL helpers → `common/sql_text.py` | ✅ | `normalize_text` ×3, `normalize_message` ×2, `_normalize` ×2 renamed by purpose; `remove_sql_comments` merged into `app/common/sql_text.py`; `quote_identifier` pair left (not identical). Commit `3cc6c06` |
| 1.7 | 10 | Move script-only code to `research/` | ✅ | ~1,720 lines moved to `research/` (paper reward, canonical SQL, rollout budget, controller fallbacks, human_selection). Commit `f4e22d6` |
| 1.8 | 11 | `requirements.txt` → UTF-8; `pyproject.toml` + uv; pins; dev deps; Python ≥ 3.12 | ✅ | `pyproject.toml` + `uv.lock` (transitive pins constrained to original), `requirements.txt` UTF-8, pytest config in pyproject. Commit `53dcfcf` |
| 1.9 | 12 | `ruff format` alone in its own commit | ✅ | 95 files reformatted, formatting-only commit `e83635f` (listed in `.git-blame-ignore-revs`) |
| 1.G | — | **Gate** | ✅ | 2026-10-04: lint clean; 336 passed / 8 skipped / 4 xfailed under default, 1, 2, 3; real backend starts, `/health` `/docs` `/openapi.json` 200 |

### Phase 2 — Boundaries

| Step | PR | What | Status | Notes |
|---|---|---|---|---|
| 2.1 | 13 | `LLMClient` port, `WrenchChatClient`, `FakeLLMClient`; split `response_shapes.py` | ✅ | `app/ports/llm.py`, `adapters/llm/{wrench_chat,fake,response_shapes}.py`, `app/llm/errors.py`, `app/container.py`; 7 callers use `get_llm().complete`. Commit `8e7b7b6` |
| 2.2 | 14 | `Embedder` port + adapters; retriever receives an embedder | ✅ | `app/ports/embeddings.py`, `adapters/embeddings/{sentence_transformer,hashing}.py`; real adapter verified identical to old `encode`. Commit `3b64fd9` |
| 2.3 | 15 | `Database` port (`SqliteDatabase`), per-process schema cache | ✅ | `app/ports/database.py`, `adapters/database/sqlite.py`; schema read once per DB over one connection, deep-copied per call. Commit `5b801d7` |
| 2.4 | 16 | `SearchContext` wrapping existing caches/deadline; remove globals one by one | ✅ | `app/alpha_sql/context.py`; reward/support caches (+ reward sample details) per search via `begin_search()`. Commit `5598a28` |
| 2.5 | 17 | `container.py` composition root + FastAPI `Depends` | ✅ | `app/container.py`: lazy default, `override()` for tests, `get_*` providers incl. FastAPI dependencies. Commit `cda7af2` |
| 2.6 | 17 | `ChatService` + `AlphaSqlService` facades; thin routes | ✅ | `app/services/chat_service.py` (`ChatService`), `app/services/alpha_sql_service.py` (`AlphaSqlService`), `search_store.py` moved; routes use `Depends`. Commit `cda7af2` |
| 2.7 | 17 | Migrate monkeypatching tests to injection (**before Phase 4**) | ✅ | LLM/embedder/DB/search-service fakes injected via container / `dependency_overrides`; internal-seam patches listed below for Phase 4. Commit `cda7af2` |
| 2.G | — | **Gate** | ✅ | 2026-10-04: lint clean; 343 passed / 8 skipped / 4 xfailed under default, 1, 2, 3 (OpenAPI snapshot unchanged; API tests use `FakeLLMClient`); real backend starts, `/health` `/docs` 200, `/chat` routes via `ChatService` |

### Phase 3 — Domain isolation

| Step | PR | What | Status | Notes |
|---|---|---|---|---|
| 3.1 | 18 | `domain/catalog.py` | ✅ | `app/domain/catalog.py`: `TABLE_COLUMNS`, `JoinEdge` + 9 `JOIN_EDGES`, `COLUMN_OWNER_TABLES`, entity columns. Commit `36ed546` |
| 3.2 | 18 | `domain/vocabulary.py` | ✅ | `app/domain/vocabulary.py`: projection/column/table aliases, synonyms, clause patterns, keywords, answer labels. Commit `36ed546` |
| 3.3 | 18 | `domain/business_rules.py` | ✅ | `app/domain/business_rules.py`: `STATUS_VALUES` (from CHECKs), budget-utilisation metric, `DERIVED_OUTPUT_NAMES`. Commit `36ed546` |
| 3.4 | 18 | Contract test vs `schema.sql` + live FKs | ✅ | `tests/unit/test_domain_contract.py` (8 tests); join edges equal the live FKs exactly. Commit `8ddd264` |
| 3.5a | 19 | Point `question_intent.py` at `domain/` | ✅ | `_DIRECT_COLUMN_OWNER_TABLES`, `_DIRECT_PROJECTION_ALIASES` moved; 325 inline literals remain (see porting guide) — **needs lead decision** |
| 3.5b | 19 | Point `query_planner.py` at `domain/` | ✅ | Join edges + `_CLAUSE_OUTPUT_PATTERNS` moved; 105 inline literals remain |
| 3.5c | 20 | Point `semantic_validator.py` at `domain/` | ✅ | `COLUMN_ALIASES`, `ENTITY_IDENTIFIER_COLUMNS` moved; 76 inline literals remain |
| 3.5d | 20 | Point `retriever.py` at `domain/` | ✅ | `ENTITY_NAME_COLUMNS`, `TABLE_PHRASE_ALIASES`, `SCHEMA_SYNONYMS` moved |
| 3.5e | 21 | Point `final_answer.py` and remaining modules at `domain/` | ✅ | final_answer labels/columns, action_executor word lists and lookup patterns, intent_router keywords moved |
| 3.6 | 21 | `docs/PORTING_TO_A_NEW_SCHEMA.md` | ✅ | `docs/PORTING_TO_A_NEW_SCHEMA.md` (incl. inventory of remaining inline names) |
| 3.G | — | **Gate** | ✅ | 2026-10-04: lint clean; 351 passed / 8 skipped / 4 xfailed under default, 1, 2, 3; contract test green |

### Phase 4 — Decompose god modules (one per PR, golden after each)

| Step | PR | Module | Status | Notes |
|---|---|---|---|---|
| 4.1 | 22 | `action_executor.py` → `actions/` (Strategy + Registry) | ✅ | Pass 1: `action_handlers/` (9 files ≤ 721 lines), 64 defs verbatim; patches retargeted to `grounding`. Commit `71cd5ee` |
| 4.2 | 23 | `question_intent.py` → `intent/` (Pipeline) | ✅ | Pass 1: `intent/` (12 files); `pipeline.py` 1,283 lines = `build_question_intent` alone. Commit `158e39d` |
| 4.3 | 24 | `semantic_validator.py` → `validation/` (Rule Object) | ✅ | Pass 1: `validation/` + `validation/rules/` (22 files ≤ 741 lines), 128 defs verbatim. Commit `06a93ec` |
| 4.4 | 25 | `controller.py` → `search/` | ✅ | Pass 1: `search/` (8 files ≤ 679 lines); 6 patches retargeted to `search.recovery`, each proven effective. Commit `c55f5d6` |
| 4.5 | 26 | `query_planner.py` → `planning/` | ✅ | Pass 1: `planning/` (6 files ≤ 642 lines). Commit `e86755f` |
| 4.6 | 27 | `final_answer.py` → `answer/` | ✅ | Pass 1: `answer/` (5 files ≤ 663 lines). Commit `6c4ae66` |
| 4.7 | 28 | `retriever.py` → `value_retrieval/*` | ✅ | Pass 1: `value_retrieval/{phrases,scoring,candidates,fusion}.py`; `retriever.py` 1,329 → 508 lines (index-reading code stays with the `global`). Commit `aedb50b` |
| 4.8 | 29 | `client.py` → adapter modules | ✅ | Pass 1: `app/llm/{transport,deadline}.py`. Commit `a40eb05` |
| 4.9 | 30 | Remove re-export shims | ✅ | All imports point at defining modules; 7 facades deleted; stale patches now fail loudly. Commit `6b182d2` |
| 4.10 | — | Pass 2: decompose the giant functions (Pipeline / Strategy / Rule Object) | 🟡 | Wave 1 ✅ (7 functions; commits `34d93d8`…`10af7e9`; untested paths pinned and proven equal on old/new code in `2f2a0cb`). Wave 2 (functions > 150 lines, `reward.py` split) next |
| 4.11 | — | Replace inline table/column literals with `app/domain` references (deferred from 3.5) | ⬜ | |
| 4.G | — | **Gate** (+ import-linter, no new cycles) | ⬜ | |

### Phase 5 — Types and API polish

| Step | PR | What | Status | Notes |
|---|---|---|---|---|
| 5.1 | 31 | `TypedDict`s: `ExecutionResult`, `CandidatePayload`, retrieval rows | ⬜ | |
| 5.2 | 32 | mypy on `domain/`, `ports/`, `adapters/`, `actions/` | ⬜ | |
| 5.3 | 33 | `SearchStore` protocol + `InMemorySearchStore` (TTL off by default) | ⬜ | |
| 5.4 | — | *Optional, behaviour change:* 504/409 status codes | ⏸ | Needs lead sign-off |

### Phase 6 — Frontend

| Step | PR | What | Status | Notes |
|---|---|---|---|---|
| 6.1 | 34 | Split `App.jsx` into components/hooks/utils | ⬜ | |
| 6.2 | 35 | Vitest + RTL + MSW tests | ⬜ | |
| 6.3 | — | *Optional:* OpenAPI-generated TS types | ⬜ | |

### Phase 7 — Docs

| Step | PR | What | Status | Notes |
|---|---|---|---|---|
| 7.1 | 36 | Module READMEs | ⬜ | |
| 7.2 | 36 | ADRs (`docs/adr/`) | ⬜ | |
| 7.3 | 36 | How-to guides (rule, detector, action, porting) | ⬜ | |
| 7.4 | 36 | Update PROCESS_FLOW.md file references | ⬜ | |

---

## Baseline results

Run 2026-10-03, Windows 11, Python 3.12, offline (`WRENCH_CHAT_URL` pointed at a dead port, HF offline with the cached MiniLM model), stand-in DB. Each script run as `python -m scripts.<name>`.

**45 pass / 27 fail** (plan measured 44 / 28 on the preparation system).

| Category | Count | Scripts |
|---|---|---|
| Stale import | 2 | `test_a5_output_contract`, `test_mcts_reward` |
| Reads app source text / wrong path | 4 | `test_intent_filter_v15`, `test_intent_owner_v17`, `test_parallel_mcts_v14`, `test_mcts_only_runtime` |
| Needs live LLM | 4 | `test_a6_live_repair`, `test_a6_live_semantic_repair`, `test_action_executor`, `test_query_complexity_live_edges` |
| Pre-existing assertion (code moved on) | 17 | `test_a6_revision_quality`, `test_aggregate_filter_runtime`, `test_complex_canonical_queries`, `test_complex_speed_fastpath`, `test_delivery_confidence_fix`, `test_delivery_problem_semantics`, `test_epc_semantic_benchmark`, `test_equivalent_result_early_stop`, `test_general_latency_policy`, `test_generic_aggregate_ranking`, `test_issue2_value_grounding`, `test_latency_v7`, `test_recovery_after_12`, `test_relational_scope_v2`, `test_runtime_resilience`, `test_temporal_date_grounding`, `test_vendor_id_projection` |

`test_failopen_hitl_v19` passes but also asserts on app source text, so there are **5** source-text scripts, not 4.

---

## Session log

| Date | Phase / steps | Outcome | Golden identical? | Notes |
|---|---|---|---|---|
| 2026-10-03 | 1.1, tracker created | 1.1 done | n/a (no golden suite yet) | |
| 2026-10-03 | Baseline + Phase 0 (0.1–0.8) | Phase 0 gate green | Created (311 tests, 4 seeds) | Signed off; committed on branch `refactor/phase-0-1` |
| 2026-10-03 | Phase 1 (1.2–1.9) | Phase 1 gate green | Yes — no snapshot changed | Signed off 2026-10-04 |
| 2026-10-04 | Follow-ups approved by lead | 45 ported scripts deleted (last commit that still has them: `c0836cd`; regenerate `corpus.json` from there). Old endpoint URL purged from all branches with git-filter-repo; all commit hashes changed (hashes in this file updated) | Yes — tree unchanged | |
| 2026-10-04 | Phase 2 (2.1–2.7) | Phase 2 gate green | Yes — no snapshot changed (incl. OpenAPI) | Signed off 2026-10-04 |
| 2026-10-04 | Phase 3 (3.1–3.6) | Phase 3 gate green | Yes — no snapshot changed | Signed off 2026-10-04; inline-literal deferral accepted by proceeding to Phase 4 |

---

## Phase 4 checklist: tests that still patch internal functions

Phase 2 moved every *outside-world* fake (LLM, embedder, database, Alpha-SQL service) to injection. These tests still `monkeypatch` internal functions, because no port exists for them. pytest's `monkeypatch.setattr` raises if the attribute is missing, so a move fails loudly, **unless** a re-export shim is left at the old path, in which case the patch silently does nothing. When Phase 4 moves one of these functions, update the patch target in the same commit.

| Test file | Patched attribute |
|---|---|
| `tests/unit/test_replaced_source_text_checks.py` | `action_executor.detect_referenced_tables`; `controller.build_recovery_terminal_node`, `.set_search_deadline`, `.clear_search_deadline`, `.should_stop_recovery_search_early` |
| `tests/unit/legacy/test_failopen_hitl_v19.py` | `controller.should_stop_recovery_search_early` |
| `tests/unit/legacy/test_entity_lookup_filter_guard.py` | `action_executor.retrieve_relevant_values` |
| `tests/unit/legacy/test_backend_timeout_policy.py` | `services.alpha_sql_service.get_float_environment_value`, `._run_alpha_sql_search_unlocked` |
| `tests/integration/test_api.py` | `random.SystemRandom` (search seed source) |

---

## Behaviour-change backlog (out of scope for refactoring — plan §8)

Things noticed during refactoring that would change behaviour. Record them here; **do not fix them in a refactoring commit**.

| Date | Found in | Description | Plan §8 item? |
|---|---|---|---|
| 2026-10-03 | reward.py | `calculate_terminal_reward` cache key ignores the peer set: a no-peer call can return a reward cached from an earlier call with peers (0.875 vs 1.0). | No |
| 2026-10-03 | reward.py / controller.py | `calculate_terminal_reward` / `score_terminal_nodes` don't check for SELECT; a non-SELECT node with a cached quality score can rank first (it is filtered later by `rank_valid_distinct_candidates`). | No |
| 2026-10-03 | controller.py | `is_valid_terminal_node` ignores semantic quality, so reward-0.0 candidates can fill the top-3 HITL slots. | Related (fail-open ranking) |
| 2026-10-03 | response_parser.py | `extract_sql_from_response` pulls a broken `SELECT … )` fragment out of an `UPDATE … IN (SELECT …)` statement. | No (safety-adjacent: needs security review) |
| 2026-10-03 | final_answer.py | A row with `result_scope = ""` takes the scoped-answer path (`is not None` check). | No |
| 2026-10-03 | semantic_validator.py | Validator rejects valid aggregate rankings that don't project the aggregated column ("missing a required output"); root cause of several stale legacy scripts. | No |
| 2026-10-03 | semantic_validator.py | `detect_required_topic_tables`: "PO item" maps only to materials, "purchase order item" to purchase_orders. | No |
| 2026-10-03 | semantic_validator.py | Grounded text filters keep trailing punctuation from the question (e.g. `'electrotech systems".'`), so correct `SELECT *` SQL for quoted names is rejected. | No |
| 2026-10-03 | semantic_validator.py | A text filter can be extracted from junk wording (e.g. `contractor_name = '2 are the same from the database'`), invalidating correct SQL. | No |
| 2026-10-03 | controller.py | When two correct SQLs tie on reward, which one ranks first depends on occurrence counts, which vary with `MCTS_PARALLEL_WORKERS` (1 in tests, 3 in production). | Related (parallel rounds) |
| 2026-10-03 | controller.py | `run_mcts_search` skips recovery mode when `deadline_monotonic` is None, so direct calls behave differently from the API path. | No |
| 2026-10-03 | controller.py | After the full 12+3 budget, fail-open ranking can fill HITL slots with duplicate SQL and marks every payload `hitl_fallback_*` even for valid candidates. | Yes (fail-open ranking) |
| 2026-10-03 | question_intent.py | "What is the total approved budget of all projects?" is treated as a selective projection requiring project_name + approved_budget, so every `SUM(...)` candidate is rejected. | No |
| 2026-10-03 | value_retrieval/index.py | Value-index construction consumes the global `random` state, so MCTS selection differs between a cold and a warm process. | No |
| 2026-10-03 | api/alpha_sql_service.py | With the LLM offline, `/alpha-sql/search` returns 500 ("MCTS expansion could not create any child nodes"); `/health/llm` returns HTTP 200 with `status: "error"`. | Related (5.4 status codes) |
| 2026-10-03 | value_retrieval (datasketch) | `MinHashLSH.query` returns ids from a set, so equally scored retrieval candidates change order with `PYTHONHASHSEED`, which changes the A3/A5/A6 prompt text between processes. Tests sort ids; production does not. | No |
| 2026-10-03 | action_executor.py | `_detect_explicit_named_entity_lookup` treats "its/their approved budget" as a project name, so budget-percentage questions always fail validation and A6 is skipped. | No |
| 2026-10-03 | action_executor.py | `extract_sql_text_filters` reads `STRFTIME('%Y', order_date) = '2026'` as a text literal, so a correct year filter fails value grounding. | No |
| 2026-10-03 | action_executor.py | `normalize_generated_aggregate_filter_shape` inserts `GROUP BY projects.project_id, …` even when `projects` is aliased, producing SQL that fails in SQLite. | No |
| 2026-10-03 | action_executor.py | A3 sanitizer keeps duplicate qualified/bare filters, lowercases intent-added vendor filters, keeps `order_date >= 2026` and `!=` filters; A4 sanitizer accepts any `COUNT`. | No |
| 2026-10-03 | action_executor.py | `extract_retrieved_value_map` regex `['"]([^'"]+)['"]` can never ground values containing apostrophes (e.g. O'Brien). | No |
| 2026-10-03 | action_executor.py | The "explicit entity not grounded" A6 skip only fires when that error comes first; otherwise A6 makes LLM calls anyway. | No |
| 2026-10-03 | prompts / action_executor.py | A2 prompt contains the "QUESTION DECOMPOSITION:" section twice. | Yes (prompt wording) |
| 2026-10-03 | pyproject.toml | `pandas` and `Faker` are dependencies but nothing imports them. | n/a (dependency hygiene) |
| 2026-10-04 | intent pipeline | `detect_direct_projection_columns(question)` runs up to 4 times per `build_question_intent` call; some detectors get the raw question, others the normalised one (raw-text detectors skip the UI-artifact strip and typo repair). | No (performance / consistency) |
| 2026-10-04 | intent pipeline | Aggregate ranking adds `project_status = Active` for "active"/"ongoing" even without a project topic; a project+expense+vendor match with no full-row/output request sets `bundle_*` values but no bundle flag. | No |
| 2026-10-04 | validation/quality.py | The ORDER-BY-by-filter penalty is documented as "every returned row has the same value" but only checks whether the filter column name is a substring of the ORDER BY clause, stopping at the first match. | No |
| 2026-10-04 | validation | `build_question_intent` is recomputed ~22 times per validation (plan §5.4 "compute once" not applied: would change rule signatures). | No (performance) |
| 2026-10-04 | action_handlers (A6) | The A6 retry path skips the full-row wildcard step that A5 and the first A6 repair apply; the clean-SQL skip clears `execution_error` but keeps the old `execution_result` message. | No |
| 2026-10-04 | search/engine.py | Log lines hard-code `max_recovery_attempts=3`, "R1-R6=0.25 | R7-R12=0.55" and "all 12 normal rollouts" instead of reading the constants; `confidence_stop_reason` is set before the pre-recovery deadline check. | No |
| 2026-10-04 | intent/render.py | Aggregate-ranking text prefixes "Count rows from …" whenever the metric is `*`, whatever the function; order-by text defaults to ASC while aggregate ranking defaults to DESC. | Yes (prompt wording) |
| 2026-10-04 | tests | `test_v15_filter_predicates_are_not_entity_lookups` patches `detect_referenced_tables`, but the code returns before calling it, so the patch has no effect (test debt). | n/a |
| 2026-10-03 | scripts/ | Baseline overstated coverage: about 9 scripts never ran their checks (no `main()`/`__main__`) and ~13 only printed results. Ports now assert the baseline values; 4 genuine failures in `test_all_details_projection` are `xfail(strict=True)`. | n/a (test debt) |
