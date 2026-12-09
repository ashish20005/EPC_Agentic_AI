# EPC Agentic AI

A chat assistant for **EPC (Engineering, Procurement & Construction) project monitoring**. Users ask questions in plain English, such as *"Which project has spent the highest percentage of its approved budget?"*, and the system:

1. works out whether the message is small talk or a database question,
2. searches for the right SQL with an **Alpha-SQL style Monte Carlo Tree Search (MCTS)**: many LLM-driven reasoning paths, each executed and checked against the real database,
3. shows the **top 3 SQL candidates** with their actual results,
4. waits for a **human to approve one** (or reject all), and only then writes the final natural-language answer.

The tool never auto-approves SQL. Every database answer passes through a human-in-the-loop (HITL) review step.

> For a step-by-step walkthrough of what happens, where, and how, see **[docs/PROCESS_FLOW.md](docs/PROCESS_FLOW.md)**.

---

## Features

- **Intent routing.** Each message is sent to general chat, the SQL search, or a classification placeholder.
- **Follow-up resolution.** Messages like *"what about its unit price?"* are rewritten into standalone questions using the recent chat history.
- **Alpha-SQL MCTS.** Seven reasoning actions (rephrase → schema selection → value identification → function identification → SQL generation → revision → termination). The search runs up to 12 rollouts in parallel rounds of 3, with an early stop when the answers agree and 3 recovery attempts when they don't.
- **Value grounding.** User wording (including typos) is matched to the exact values stored in the database. This uses MinHash/LSH lookup, edit distance and sentence-embedding similarity, fused with reciprocal-rank fusion.
- **Rule-based checks.** A question-intent contract, a query planner and a semantic validator reject SQL that runs but answers the wrong question.
- **Read-only safety.** Single `SELECT`/`WITH` statements only, a forbidden-keyword list, and `PRAGMA query_only = ON` on the connection.
- **React UI.** Multiple chats, candidate cards showing SQL, a reasoning path, a result preview and Approve/Reject buttons, plus a result table for the approved answer.

## Tech stack

| Layer | Technology |
|---|---|
| Backend API | Python, FastAPI, Uvicorn, Pydantic |
| Database | SQLite (`data/epc_database.db`) |
| LLM | Remote chat API, configured via `WRENCH_CHAT_*` env vars (default model `gpt-5.2-chat`) |
| Value retrieval | `datasketch` (MinHash/LSH), `rapidfuzz`, `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Frontend | React 19, Vite, Axios |

## Repository layout

```
app/
  main.py                 FastAPI app, startup warm-up, /health, /execute-sql, /baseline-query
  config.py               Paths and MCTS early-stop settings (.env is loaded here)
  api/
    chat.py               POST /chat: follow-up resolution and intent routing
    alpha_sql_routes.py   POST /alpha-sql/search and /alpha-sql/select
    alpha_sql_service.py  Search orchestration: lock, deadline, complexity, MCTS, HITL selection
    alpha_sql_store.py    In-memory store of searches awaiting approval
    alpha_sql_schemas.py  Request/response models
  services/
    intent_router.py      Keyword-based intent classifier
    general_chat.py       Small-talk replies (instant answers + LLM)
  alpha_sql/              The MCTS engine
    controller.py         Parallel rounds, early stop, recovery, candidate ranking
    rollout.py            One rollout: select → expand → simulate → reward → backpropagate
    selection.py          UCT selection
    expansion.py          Child creation and de-duplication
    simulation.py         Playing a path out to termination
    node.py / state.py    Tree node and reasoning state
    actions.py            A1–A7 action definitions and allowed transitions
    action_executor.py    What each action does (prompts, grounding, execution, repair)
    prompts.py            Per-action prompt text
    reward.py             Rollout and terminal reward scoring
    question_intent.py    Rule-based "what the question requires" contract
    query_planner.py      Join edges, plan kinds, column bindings
    semantic_validator.py Checks that executed SQL actually answers the question
    query_complexity.py   SIMPLE / COMPLEX classifier
    final_answer.py       Natural-language answer and candidate previews
    action_trace.py       Per-action trace logs (logs/alpha_sql/)
    human_selection.py    CLI version of HITL selection (used by scripts only)
  value_retrieval/        MinHash/LSH index and the hybrid value retriever
  database/               schema.sql, connection, schema reader, SQL validator, executor
  llm/                    LLM HTTP client, baseline Text-to-SQL, SQL extraction from LLM output
frontend/                 React + Vite chat UI
scripts/                  Database setup scripts and ~78 standalone test/regression scripts
data/                     schema_description.txt (and the generated SQLite database)
```

## The EPC database

There are ten tables, defined in [app/database/schema.sql](app/database/schema.sql) and summarised in [data/schema_description.txt](data/schema_description.txt):

| Area | Tables |
|---|---|
| Projects | `projects`, `project_milestones`, `project_expenses` |
| Procurement | `vendors`, `materials`, `purchase_orders`, `purchase_order_items`, `material_deliveries` |
| Construction | `contractors`, `construction_activities` |

[scripts/seed_database.py](scripts/seed_database.py) loads a small hand-written synthetic dataset: 5 projects, 8 vendors, 12 materials, 5 contractors, 8 purchase orders with 14 line items, 14 deliveries, 10 activities, 12 expenses and 10 milestones.

---

## Getting started

### Prerequisites

- Python 3.12+ (the pinned `numpy 2.5.x` requires it)
- A current Node.js LTS release and npm, for the frontend
- Network access to the configured LLM endpoint
- Internet access on first start, to download the `all-MiniLM-L6-v2` embedding model

### 1. Backend setup

Run from the repository root:

```bash
uv sync                            # creates .venv from pyproject.toml + uv.lock (Python >= 3.12)
# or, without uv:
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest ruff
```

### 2. Configure the LLM

Create a `.env` file in the repository root. It is gitignored.

```dotenv
WRENCH_CHAT_URL=https://<your-chat-endpoint>/chat
WRENCH_CHAT_MODEL=gpt-5.2-chat
WRENCH_CHAT_API_KEY=                     # optional; sent as a Bearer token if set
WRENCH_CHAT_SEND_OPTIONAL_PARAMS=false   # true = also send temperature / max_tokens
```

The client sends `{"model", "messages"}` and accepts several response shapes: OpenAI `choices[0].message.content`, `message.content`, `content`, `response`, `reply`, `text`, `answer`, or a plain-text body.

#### Free alternative: a local model with llama.cpp

Any OpenAI-compatible server works, so you can run the project with a free local model and no API key. This setup has been tested with Qwen2.5-3B Instruct on an RTX 4050 laptop GPU (6 GB): about 20–35 seconds per question, using about 4 GB of GPU memory.

1. Download a llama.cpp Windows build with CUDA from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) (the `bin-win-cuda` zip, plus the matching `cudart` zip), and unzip both into one folder, e.g. `C:\models\llama.cpp`.
2. Download `qwen2.5-3b-instruct-q4_k_m.gguf` (about 2 GB) from [Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF), e.g. into `C:\models\Qwen2.5-3B`.
3. Start the server, and leave it running while you use the app:

   ```bash
   C:\models\llama.cpp\llama-server.exe -m C:\models\Qwen2.5-3B\qwen2.5-3b-instruct-q4_k_m.gguf -ngl 99 -c 49152 --parallel 3 --host 127.0.0.1 --port 8080
   ```

   `-ngl 99` puts the whole model on the GPU. `-c 49152 --parallel 3` gives three parallel slots of 16k tokens each, which matches `MCTS_PARALLEL_WORKERS=3`. Prompts are around 4–5k tokens, so do not go below 8k per slot.
4. Use these values in `.env`:

   ```dotenv
   WRENCH_CHAT_URL=http://127.0.0.1:8080/v1/chat/completions
   WRENCH_CHAT_MODEL=qwen2.5-3b-instruct
   WRENCH_CHAT_API_KEY=
   WRENCH_CHAT_SEND_OPTIONAL_PARAMS=true
   ```

A 3B model is weaker than a hosted model. In testing, a correct candidate was always among the three shown for approval, but it was not always ranked first, so check the candidates before approving one. A larger model such as Qwen2.5-Coder 7B gives better SQL. On a 6 GB GPU, run it with `-c 8192 --parallel 1` and set `MCTS_PARALLEL_WORKERS=1`.

### 3. Create and seed the database

```bash
python -m scripts.create_database   # builds data/epc_database.db from schema.sql
python -m scripts.seed_database     # clears and inserts the synthetic EPC data
python -m scripts.check_database    # optional: lists the tables
```

Run these **before** starting the backend. The value-retrieval index is built from the database contents at startup.

### 4. Run the backend

```bash
uvicorn app.main:app --reload --port 8000
```

On startup the app warms the value index and embedding model, and logs `[AlphaSQL startup] value retrieval ready`. Interactive API docs are at http://127.0.0.1:8000/docs.

### 5. Run the frontend

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
```

The UI calls the backend at `http://<current-host>:8000` by default. Set `VITE_API_BASE_URL` to override it. CORS on the backend allows `localhost:5173` and `127.0.0.1:5173`.

---

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/chat` | Resolve the follow-up and route the message. Returns `intent`, `reply`, `should_run_mcts`, `resolved_message`. |
| `POST` | `/alpha-sql/search` | Run the MCTS search for `{question}`. Returns `search_id` and up to 3 candidates (SQL, reward, reasoning path, result, preview). |
| `POST` | `/alpha-sql/select` | `{search_id, candidate_rank}`: `1–3` approves that candidate and returns the final answer; `0` rejects all. |
| `POST` | `/baseline-query` | One-shot Text-to-SQL (single LLM call, no MCTS), for comparison. |
| `POST` | `/execute-sql` | Run a read-only SQL query directly (max 100 rows). |
| `GET` | `/health` | Static status payload. It does not probe the database or the LLM. |
| `GET` | `/health/llm` | Sends a tiny prompt to the LLM to check connectivity. |

## Configuration

All settings are optional environment variables, read from `.env` or the shell.

| Variable | Default | Effect |
|---|---|---|
| `WRENCH_CHAT_URL` | (project endpoint) | LLM chat endpoint |
| `WRENCH_CHAT_MODEL` | `gpt-5.2-chat` | Model name sent in the payload |
| `WRENCH_CHAT_API_KEY` | empty | Bearer token, if required |
| `WRENCH_CHAT_SEND_OPTIONAL_PARAMS` | `false` | Send `temperature` / `max_tokens` to the API |
| `LLM_TIMEOUT_SECONDS` | `120` | Per-request LLM timeout cap |
| `ALPHA_SQL_BACKEND_TIMEOUT_SECONDS` | `290` | Whole-search deadline (kept under the UI's 300 s timeout) |
| `MCTS_PARALLEL_WORKERS` | `3` | Rollouts run in parallel per round (1–3) |
| `MCTS_RECOVERY_PARALLEL_WORKERS` | `3` | Recovery attempts run in parallel (1–3) |
| `MCTS_RUNTIME_EXPANSION_SAMPLES` | `1` | SQL-generation samples per expansion at runtime |
| `MCTS_COMPLEX_EARLY_STOP_*` | see `config.py` | Early-stop thresholds (min rollouts, matches, ratio, quality) |
| `FINAL_ANSWER_USE_LLM` | `false` | Use the LLM to summarise large result sets after approval |
| `ALPHASQL_ACTION_TRACE` | `true` | Write per-action traces to `logs/alpha_sql/` |
| `ALPHASQL_ACTION_TRACE_DIR` | `logs/alpha_sql` | Trace output folder |

Copy `.env.example` to `.env` and set `WRENCH_CHAT_URL` (and the other `WRENCH_CHAT_*` values if needed). Every environment variable is read in `app/settings.py`; the full list is in [docs/PROCESS_FLOW.md](docs/PROCESS_FLOW.md#14-configuration-reference).

## Tests

The test suite is pytest and runs fully offline (fake LLM, deterministic embedder, private seeded database):

```bash
python -m scripts.check            # ruff lint + offline tests  (or: make check)
python -m scripts.check --gate     # also repeats tests under 3 PYTHONHASHSEED values
```

`tests/golden/` holds characterization snapshots that must stay byte-identical during the refactoring (see [docs/REFACTORING_PLAN.md](docs/REFACTORING_PLAN.md)). Tests that need the real LLM or embedding model are skipped unless you pass `--run-live-llm` / `--run-embeddings`. The old standalone scripts are in `scripts/` and `scripts/legacy/`.

## Observability

- **Console logs** use prefixes such as `[AlphaSQL performance]`, `[AlphaSQL parallel]`, `[AlphaSQL complexity]` and `[Conversation context]`, so a search can be followed round by round.
- **Action traces** go to `logs/alpha_sql/`. `latest_query.log` is reset for each question; `all_queries.log` is append-only.

## Known limitations

- **Single user.** Only one Alpha-SQL search can run at a time (a global lock). Searches waiting for approval are kept in memory and lost on restart.
- **Domain-specific rules.** Much of the intent, planner and validator logic is hard-coded to the EPC schema. Changing the schema means updating those rules too.
- **Placeholder classification.** "Classification" intents (e.g. risk level) are recognised but return a placeholder message; no workflow is implemented.
- **Inconsistencies found during review** are listed in [docs/PROCESS_FLOW.md § 15](docs/PROCESS_FLOW.md#15-review-notes-known-issues-and-inconsistencies).
