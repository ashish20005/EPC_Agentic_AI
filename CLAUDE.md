# CLAUDE.md

Guidance for Claude Code (and the engineer driving it) when working in this repository.

## What this project is

EPC Agentic AI is a FastAPI + React assistant that turns natural-language questions about EPC (Engineering, Procurement & Construction) projects into SQL. It uses an Alpha-SQL style Monte Carlo Tree Search, and a human approves the SQL before an answer is shown.

Read these before making changes:
- [README.md](README.md): setup and overview
- [docs/PROCESS_FLOW.md](docs/PROCESS_FLOW.md): how a request flows through the code
- [docs/REFACTORING_PLAN.md](docs/REFACTORING_PLAN.md): the refactoring work to be carried out

## ⚠ This repository is a representative copy. Expect to adapt the plan.

This copy, its docs and the refactoring plan were **prepared on a different system that had no access to the organisation's LLM endpoints, databases or embedding model**. In this copy:
- the schema (`app/database/schema.sql`), seed data and every hard-coded table/column/value are **sanitised stand-ins** for the organisation's internal tables;
- the LLM endpoint defaults and response-shape handling were written against a sample API contract;
- all test results and numbers in the docs (test pass counts, line counts, timings) were measured on the stand-in setup.

The refactoring will be carried out on a machine that **does** have the real LLM endpoints and databases. Treat the plan as a **guide, not a script**. It will probably need tweaking once the real environment is visible. In particular:

| Area | What may differ in the real environment | What to do |
|---|---|---|
| Database | Real table and column names, sizes, values, maybe not SQLite at all | Compare the real schema with `schema.sql` before Phase 0; adjust Phase 3 (domain catalog) and the DB port (Phase 2) |
| LLM endpoint | Payload format, auth, whether `temperature`/`max_tokens` are supported, rate limits, cost, latency | Verify the contract first; record responses for replay instead of calling live in tests |
| Embedding model | May be downloadable or pre-installed | Real tests can use it, but the regression gate should still use a deterministic stand-in |
| Plan constraints C2/C3 ("no LLM", "no embeddings") | They described the preparation system, not this one | Live access lets Phase 0 **record** real responses; live calls are still not used as the regression gate (see below) |

**Any deviation from the plan must be written down** in `docs/REFACTORING_PLAN.md` under a section called `## Plan adjustments log`, with the date, what changed, and why. Keep entries free of sensitive details. Significant deviations (skipping a phase, changing a frozen contract, scope changes) must be confirmed with the project lead before acting.

## First session: establish a baseline before changing anything

1. **Environment.**
   - Python **3.12+** is required (`numpy 2.5.x`); `uv venv --python 3.13` works.
   - `requirements.txt` is **UTF-16**. Convert a copy for uv: `iconv -f UTF-16 -t UTF-8 requirements.txt | tr -d '\r' > req.txt`.
   - Then: frontend `npm install`.
2. **Configuration.**
   - Create `.env` with the real endpoint (`WRENCH_CHAT_URL`, `WRENCH_CHAT_MODEL`, `WRENCH_CHAT_API_KEY`, `WRENCH_CHAT_SEND_OPTIONAL_PARAMS`). Never commit it.
   - The database path is hard-coded to `data/epc_database.db` in `app/config.py` and `app/database/connection.py`. Confirm how the real database will be connected.
3. **Run the system as-is:**
   - backend `uvicorn app.main:app --port 8000`, then `GET /health/llm`, then frontend `npm run dev`;
   - ask a few real questions end to end.
4. **Baseline the existing tests.** Run every `scripts/test_*.py` as a module from the repo root (`python -m scripts.test_x`), recording pass/fail per script.
   - On the stand-in setup, 44 of 72 passed. The 28 failures were stale imports, wrong source paths, LLM/model unavailability, or pre-existing assertions.
   - Expect different numbers here, and record the real baseline.
5. **Write down what differs** from the assumptions above in the Plan adjustments log, then agree the scope with the project lead before starting Phase 0.

## Non-negotiable rules for the refactoring

A refactoring change may alter **where** code lives and **how** it is organised. It must not alter **what** the system does.

1. **Frozen contracts** (plan §2.2) must stay unchanged:
   - database schema;
   - prompt text sent to the LLM (byte-for-byte);
   - SQL that is built deterministically;
   - intent / plan / validation outcomes;
   - reward and ranking;
   - HTTP request/response JSON;
   - environment variable names.
2. **Golden (snapshot) tests are the regression gate.** They must be byte-identical before and after every change. A snapshot may only be updated in a change that is explicitly about that, with the lead's approval. Never update snapshots "to make tests pass".
3. **The regression gate runs offline.** It uses the fake/replay LLM client and a deterministic embedder, `MCTS_PARALLEL_WORKERS=1` and fixed seeds. Live LLM output varies between calls, so it can't prove equivalence.
4. **Behaviour changes are out of scope.** Everything in plan §8 and the "Behaviour differs" items in PROCESS_FLOW §15 goes to a backlog, not into a refactoring commit.
5. **Order matters.** Intent detectors, plan recognisers, validator rules and the A6 repair ladder are order-sensitive. Preserve order and mark such lists `# ORDER IS LOAD-BEARING`.
6. **One phase per session, small commits.** Follow plan §7. Run the full gate after each commit. Do not start the next phase without the lead's go-ahead.
7. **Before deleting files, rewriting existing logic, or anything irreversible:** stop, list what is affected, and ask. Never push, deploy or open PRs without explicit approval in the current session.

## Using the real LLM

Live access is available on this machine. Use it deliberately:

- **Record, then replay.** Use live calls to *record* responses into fixtures (plan step 0.3), then run tests from the recordings.
- **Keep live tests out of the default run.** Mark them `live_llm` and run them only on demand, e.g. one final smoke test per phase comparing real answers before and after.
- **Be mindful of cost and rate limits.** A single search can make 15–40 LLM calls.
- **No live calls inside loops or during snapshot generation.**

## Sensitive data: what must never be committed

The repository is shared outside the organisation's internal systems. **Never commit or push:**

- `.env`, API keys, tokens, or internal endpoint URLs.
  > `app/llm/client.py` currently contains a hard-coded endpoint default. Replacing it with a neutral placeholder is plan step 1.1; do it first.
- the real schema, real table/column names that differ from the stand-in, or any real data;
- recorded LLM responses, golden snapshots, or test fixtures produced from **real** data or prompts;
- `logs/` (the action traces in `logs/alpha_sql/` contain full prompts and query results) and any database files.

Keep organisation-specific artefacts in a git-ignored folder (e.g. `tests/fixtures/private/`, `local/`); add it to `.gitignore` *before* creating files there. The shared repository should keep only sanitised fixtures built from the stand-in schema. If in doubt, ask before committing. Run `git status` and review the diff before every commit.

## Commands

```bash
# setup
uv venv --python 3.13 .venv && source .venv/bin/activate
iconv -f UTF-16 -t UTF-8 requirements.txt | tr -d '\r' > /tmp/req.txt && uv pip install -r /tmp/req.txt

# stand-in database (for sanitised tests only)
python -m scripts.create_database && python -m scripts.seed_database

# run
uvicorn app.main:app --reload --port 8000
cd frontend && npm run dev

# existing tests (until Phase 0 introduces pytest)
python -m scripts.test_sql_validator

# offline mode for the regression gate: no network calls, no model download
export WRENCH_CHAT_URL=http://127.0.0.1:9/chat HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

After Phase 0 the single entry point should be `make check` (lint + offline test suite).

## Known gotchas

- **Monkeypatching tests.** Many scripts patch module attributes (e.g. `controller.run_single_rollout = …`). Moving a function makes those patches silently do nothing. Migrate them to dependency injection (plan step 2.7) **before** splitting modules (Phase 4).
- **Source-text tests.** 4 scripts assert on the source text of app files. They break on any move; replace them with behavioural tests (step 0.7).
- **Nondeterminism.** MCTS uses `random.SystemRandom` seeds, the global `random` for tie-breaks, three worker threads, and set ordering that varies per process. Pin all of these in tests.
- **Import-time side effects.** `app/alpha_sql/action_trace.py` creates `logs/alpha_sql/` on import, and many modules print banners on import.
- **Startup cost.** Startup builds the value index from the database and loads the embedding model (`main.py` lifespan).
- **Single search at a time.** Only one Alpha-SQL search runs at once (global lock). Searches awaiting approval live in memory and are lost on restart.

## Reporting at the end of each session

Finish with:
- **Files changed:** every file touched.
- **What was modified:** one line per file.
- **Test and gate results:** golden suite identical (yes/no), pass/fail counts versus the baseline.
- **Plan adjustments made**, if any.
- **Files intentionally not touched.**
- **Follow-up needed.**
