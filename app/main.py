from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.api.alpha_sql_routes import (
    router as alpha_sql_router,
)
from app.api.chat import (
    router as chat_router,
)
from app.database.query_executor import (
    execute_safe_query,
)
from app.llm.text_to_sql import (
    generate_baseline_sql,
)
from app.llm.client import (
    generate_chat_completion,
    LLMConnectionError,
)
from app.value_retrieval.retriever import (
    get_embedding_model,
    get_value_index,
    sync_value_embeddings,
)


print("[AlphaSQL patch] retrieval-startup-warm-v1 main loaded")


def _warm_value_retrieval() -> None:
    """
    Preload the value-retrieval runtime before FastAPI accepts requests.

    This moves the one-time MinHash/LSH index construction and
    SentenceTransformer model loading out of the first Alpha-SQL request.
    A tiny encode call also initializes the model's inference path so the
    first real retrieval does not pay that cold-start cost.
    """

    started_at = perf_counter()

    index_started_at = perf_counter()
    get_value_index()
    index_elapsed = perf_counter() - index_started_at

    model_started_at = perf_counter()
    model = get_embedding_model()

    # Run one minimal inference to initialize the tokenizer / Torch path.
    # This does not touch the retrieval-result cache and is not user data.
    model.encode(
        ["value retrieval warmup"],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    model_elapsed = perf_counter() - model_started_at

    # Store a ChromaDB vector for every database value (only new values are
    # embedded), so queries only look up the LSH candidates' vectors.
    vectors_started_at = perf_counter()
    stored, added, removed = sync_value_embeddings()
    vectors_elapsed = perf_counter() - vectors_started_at
    total_elapsed = perf_counter() - started_at

    print(
        "[AlphaSQL startup] value retrieval ready | "
        f"lsh_index={index_elapsed:.2f}s | "
        f"embedding_model={model_elapsed:.2f}s | "
        f"chroma_vectors={stored} (added={added}, removed={removed}, "
        f"{vectors_elapsed:.2f}s) | "
        f"total={total_elapsed:.2f}s"
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm expensive retrieval resources once per backend process."""

    print("[AlphaSQL startup] warming value retrieval runtime...")
    _warm_value_retrieval()
    yield


app = FastAPI(
    title="EPC Agentic AI",
    description=(
        "Agentic AI Chat Interface for EPC Project "
        "Monitoring and Decision Support"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# Allow the React frontend to communicate
# with the FastAPI backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register the general chat and intent-routing endpoint.
app.include_router(chat_router)

# Register Alpha-SQL routes.
app.include_router(alpha_sql_router)


class SQLQueryRequest(BaseModel):
    """
    Request body for directly executing
    a read-only SQL query.
    """

    sql: str = Field(
        min_length=1,
        description="Read-only SQL query to execute",
    )


class EPCQuestionRequest(BaseModel):
    """
    Request body for baseline Text-to-SQL.
    """

    question: str = Field(
        min_length=1,
        description=(
            "Natural-language EPC database question"
        ),
    )


@app.get("/")
def home() -> dict[str, str]:
    """
    Confirm that the backend is running.
    """

    return {
        "message": (
            "EPC Agentic AI backend is running"
        ),
        "status": "success",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """
    Return the current backend status.
    """

    return {
        "database": "connected",
        "llm": "configured",
        "mcts": "implemented",
        "human_in_the_loop": "implemented",
        "frontend": "configured",
        "intent_router": "implemented",
        "general_chat": "implemented",
        "status": "backend running",
    }


@app.get("/health/llm")
def llm_health_check() -> dict[str, str]:
    """
    Quick health check for the configured LLM endpoint.
    """

    try:
        # A very small, fast request to verify connectivity.
        response = generate_chat_completion(
            messages=[
                {"role": "system", "content": "You are a tiny health-check assistant."},
                {"role": "user", "content": "Reply: ok"},
            ],
            temperature=0.0,
            max_tokens=5,
            retries=0,
            timeout_seconds=5,
        )

    except LLMConnectionError as error:
        return {
            "status": "error",
            "detail": str(error),
        }

    return {
        "status": "ok",
        "sample": response,
    }


@app.post("/execute-sql")
def execute_sql(
    request: SQLQueryRequest,
) -> dict[str, Any]:
    """
    Execute a validated read-only SQL query.
    """

    return execute_safe_query(
        sql=request.sql,
        row_limit=100,
    )


@app.post("/baseline-query")
def baseline_query(
    request: EPCQuestionRequest,
) -> dict[str, Any]:
    """
    Convert a natural-language question to SQL
    and execute it without Alpha-SQL MCTS.
    """

    return generate_baseline_sql(
        question=request.question,
    )

@app.middleware('http')
async def request_timing(request, call_next):
    from uuid import UUID
    from app.alpha_sql.performance import request_context, event, current_request_id
    try:
        request_id = str(UUID(request.headers.get('X-Request-ID', '')))
    except ValueError:
        request_id = None
    with request_context(request_id):
        # Record the real HTTP outcome: route errors come back as 4xx/5xx
        # responses, not exceptions, and were previously logged as "ok".
        started = perf_counter()
        status, status_code = 'error', 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            status = 'ok' if status_code < 500 else 'error'
        finally:
            event('http_' + request.url.path, (perf_counter() - started) * 1000,
                  status=status, status_code=status_code)
        response.headers['X-Request-ID'] = current_request_id()
        return response
