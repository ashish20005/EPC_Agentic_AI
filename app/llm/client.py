"""Facade kept during refactoring Phase 4; removed in step 4.9. Import from app.llm.transport, app.llm.deadline, app.llm.errors or app.adapters.llm.response_shapes instead."""

from app.adapters.llm.response_shapes import (  # noqa: F401  (re-exported)
    _clean_content,
    extract_response_content,
)
from app.llm.deadline import (  # noqa: F401  (re-exported)
    _effective_llm_timeout_seconds,
    clear_search_deadline,
    set_search_deadline,
)
from app.llm.errors import LLMConnectionError, LLMDeadlineExceeded  # noqa: F401
from app.llm.transport import (  # noqa: F401  (re-exported)
    generate_chat_completion,
)
